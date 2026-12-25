# Memory profiling: JAX

Tested with JAX 0.12.2 on CPU. GPU behavior below comes from the JAX documentation.

First decide which memory grows. Device memory holds JAX array buffers; host memory holds Python objects, NumPy copies
and compiled programs. On the CPU backend both are process RSS.

## What preallocation hides

On GPU, JAX reserves 75% of device memory at the first operation, so `nvidia-smi` shows that figure whether the program
uses 10 MB or 10 GB. Since 0.12.1 the pool may also grow past 75% up to the whole device (before, 75% was the cap).
Set these before JAX initializes:

| Variable | Effect |
|----------|--------|
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | allocate on demand; `nvidia-smi` follows use more closely, fragmentation is likelier |
| `XLA_CLIENT_MEM_FRACTION=0.75` | fixed cap, no growth; `XLA_PYTHON_CLIENT_MEM_FRACTION` is the deprecated name |
| `XLA_PYTHON_CLIENT_ALLOCATOR=platform` | allocate and free exactly; very slow, diagnosis only |

Better than watching `nvidia-smi`: `jax.devices()[0].memory_stats()` gives `bytes_in_use` and `peak_bytes_in_use` of
the pool. It returns `None` on CPU. `peak_bytes_in_use` never goes down within a process.

## Predict before running: compiled memory analysis

```python
# compiled_memory.py
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def layer(h, _):
    return jnp.tanh(h) * 1.01, None


def segment(h, _):
    h, _ = jax.lax.scan(layer, h, None, length=10)
    return h, None


def loss(x, remat):
    body = jax.checkpoint(segment) if remat else segment
    h, _ = jax.lax.scan(body, x, None, length=5)  # 50 layers
    return jnp.sum(h**2)


# A shape without data: nothing this large is allocated.
x = jax.ShapeDtypeStruct((100_000, 100), jnp.float64)

for remat in (False, True):
    compiled = jax.jit(jax.grad(loss), static_argnums=1).lower(x, remat).compile()
    m = compiled.memory_analysis()
    total = m.argument_size_in_bytes + m.output_size_in_bytes + m.temp_size_in_bytes - m.alias_size_in_bytes
    print(f"remat={remat} temp={m.temp_size_in_bytes/1e6:.0f}MB total={total/1e6:.0f}MB")
```

`temp` is the scratch XLA allocates for one call, which is where reverse-mode residuals live. On CPU the script prints
temp 4880 MB without `jax.checkpoint` and 1360 MB with it. Checkpoint a segment, not each layer: `jax.checkpoint(layer)`
inside one 50-step scan left temp at 4080 MB here, because the scan then stores one carry per step instead of one
residual per step. The numbers are per device and per backend. Add the parts as above: `peak_memory_in_bytes` reported
160 MB for the unchecked version on CPU, far below its temp.

## Leaks across iterations

Count live buffers at the same point of each iteration. Growth that follows the step number is a leak; a one-time rise
on step 0 is compilation and caches.

```python
# leak_hunt.py
import collections

import jax
import jax.numpy as jnp
import jax.profiler

jax.config.update("jax_enable_x64", True)


def live_summary():
    groups = collections.Counter()
    for a in jax.live_arrays():
        groups[(a.shape, str(a.dtype))] += a.nbytes
    return sum(groups.values()), groups


@jax.jit
def step(w):
    grad = jax.grad(lambda w: jnp.sum((w - 1.0) ** 2))(w)
    return w - 0.1 * grad, grad


w = jnp.zeros(100_000)
history = []
for i in range(6):
    w, grad = step(w)
    history.append(grad)  # leak: every gradient stays alive on the device
    jax.block_until_ready(w)
    total, groups = live_summary()
    print(f"step {i}: {total/1e6:.1f} MB live")
    if i in (1, 5):
        jax.profiler.save_device_memory_profile(f"step{i}.prof")

print("largest groups:", groups.most_common(2))
history.clear()
del grad
print(f"after release: {live_summary()[0]/1e6:.1f} MB live")
```

It prints a rise of 0.8 MB per step, and the largest group names the shape to search for. Where each buffer was
allocated is in the profiles; `pprof` (`go install github.com/google/pprof@latest`) reads them:

```bash
pprof -top step5.prof                        # what is alive, by allocating function
pprof -top -diff_base step1.prof step5.prof  # only what grew between the two
pprof -http=localhost:8080 step5.prof        # graph and flame view
```

With the JIT on, buffers returned by compiled calls can show only as `<unknown>`. Rerun a short reproduction with
`JAX_DISABLE_JIT=1` to get the Python call path.

A large fixed allocation hides a small leak in a single profile; the diff does not. The profile lists live arrays only,
so XLA temporaries are absent (use `memory_analysis`).

| Cause | Fix |
|-------|-----|
| Appending losses, metrics or states to a list | keep `float(loss)`, or `jax.device_get(x)` for arrays (waits for the result, so log every N steps) |
| `jax.jit` applied inside the loop, or to a new lambda or `partial` each time | define it once: each one recompiles, and RSS grows if they are kept |
| New shapes or `static_argnums` values each step (300 shapes added 235 MB RSS in a CPU test) | pad to fixed shapes; confirm with `jax.config.update("jax_log_compiles", True)` |
| Arrays held by a traceback, a notebook `Out[...]` cache or a global | drop the reference; `jax.live_arrays()` shows that they survive |

`jax.clear_caches()` drops compiled programs but did not lower RSS in that test (the allocator keeps the pages), so
judge by whether growth stops. If RSS grows and live arrays do not, the leak is on the host: use `memray run --native -o out.bin script.py`, then
`memray flamegraph out.bin`. `tracemalloc` does not see XLA buffers.

## Donated buffers

`jax.jit(step, donate_argnums=0)` lets XLA reuse the input buffer for the output, halving the peak for an in-place
style update. The caller must not touch the argument again:

```python
# donation.py
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

step = jax.jit(lambda w: w - 0.1, donate_argnums=0)
w = jnp.zeros(1000)
new_w = step(w)
print(w.is_deleted())  # True
try:
    w.sum()
except RuntimeError as err:
    print(err)  # Array has been deleted
```

Rebind the name (`w = step(w)`) so the old handle cannot be used. Donate nothing you still need (the best checkpoint,
a second consumer of the same state). If XLA cannot reuse a donated buffer it warns "Some donated buffers were not
usable" and saves nothing; on CPU with 0.12.2 such an input stayed readable, although the changelog announces deletion,
so never rely on either behavior.

## Host and device copies

`jax.device_get(x)` and `np.asarray(x)` copy a GPU array into host RAM; `jnp.asarray` on a large NumPy array copies it
to the device. Converting inside the training loop both synchronizes and doubles the footprint for as long as both
references live. `JAX_TRANSFER_GUARD=log` reports implicit transfers on accelerators.
