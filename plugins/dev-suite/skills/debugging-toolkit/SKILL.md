---
name: debugging-toolkit
disable-model-invocation: true
description: Scientific computing debugging patterns — JAX TracerBoolConversionError/ConcretizationTypeError, Julia @code_warntype type-stability, NaN/inf hunting, numerical reproducibility isolation, and memory profiling for JAX/Julia. For the structured pre-fix debugging workflow, use superpowers:systematic-debugging. Provides domain knowledge for /smart-debug.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Debugging Toolkit

> **SEE ALSO:** For a structured pre-fix debugging workflow (hypothesize before changing anything), use `superpowers:systematic-debugging`. For interactive scientific debugging sessions, use `dev-suite:smart-debug`.

## Expert Agents

| Failure Type | Agent |
|---|---|
| NaN/inf, JAX JIT errors, Julia dispatch, MCMC divergence | `dev-suite:quality-specialist` (entry point: `/smart-debug` command) |
| Distributed system, microservice, K8s, production incident | `mattpocock-skills:diagnosing-bugs` (a skill, not an agent) |

---

## JAX Debugging

### Common JIT Errors

| Error | Cause | Fix |
|-------|-------|-----|
| `TracerBoolConversionError` | Python bool inside `jit` | `jax.lax.cond` / `jnp.where` |
| `ConcretizationTypeError` | `int()`/`float()` on a traced value | Keep it in `jnp`, or static_argnums |
| `IndexError` (static start/stop/step) | Traced slice bounds inside `jit` | `jax.lax.dynamic_slice_in_dim` |
| `UnexpectedTracerError` | Tracer leaked out of `jit` | Return the value instead of storing it outside; locate with `jax.checking_leaks()` |
| Silent NaN gradient | Exploding activations | Add `jax.debug.print` checkpoints |
| JIT recompilation | New shapes or new `static_argnums` values per call | Pad to fixed shapes; keep varying values traced |

```python
# Instrument forward pass for NaN detection
import jax
import jax.numpy as jnp
from jax import debug

jax.config.update("jax_enable_x64", True)

def model(x):
    debug.print("x: min={a} max={b} has_nan={c}",
                a=x.min(), b=x.max(), c=jnp.isnan(x).any())
    return ...

# Disable JIT to get Python-level stack traces
jax.config.update("jax_disable_jit", True)   # or: with jax.disable_jit(): ...

# Gradient check: analytical vs finite difference
from jax.test_util import check_grads
check_grads(f, (x,), order=2, rtol=1e-3)
```

---

## Julia Debugging

```julia
# Type stability — look for Any / Union in return type
@code_warntype f(x)

# Allocation profiling
@allocated f(x)       # bytes per call; 0 = allocation-free
@btime f($x)          # time + allocs via BenchmarkTools

# Interactive debugger
using Debugger; @enter f(x)

# Catch type instability in test suite
@inferred f(x)        # fails if return type is not inferred
using JET; @test_opt f(x)   # fails on runtime dispatch
```

---

## Memory Profiling

Out-of-memory errors, growth over iterations or high GC time:

- [memory-profiling-jax.md](references/memory-profiling-jax.md): read when JAX runs out of memory, grows per step, or `nvidia-smi` figures look wrong (preallocation, `pprof` profiles, compiled memory analysis, donated buffers).
- [memory-profiling-julia.md](references/memory-profiling-julia.md): read when Julia allocates too much or retains memory (allocation profiler, `--track-allocation`, heap snapshots, CUDA pool).

---

## NaN / Inf Hunting

| Strategy | How |
|----------|-----|
| Binary search | Disable ops one by one; print intermediate tensors |
| Log barrier | First check which inputs violate the domain (`x <= 0` before `log`); clip (`jnp.clip(x, 1e-7, None)`) only if the model defines that behavior, since clipping changes the function and hides invalid values |
| Large LR | Reduce LR first — NaN usually appears in step 1-3 |
| Float overflow | `jnp.finfo(jnp.float32).max ≈ 3.4e38`; use float64 to confirm |
| Gradient explosion | Clip gradients: `optax.clip_by_global_norm(1.0)` |

---

## Numerical Reproducibility

```python
# JAX: explicit seeds, always split
jax.config.update("jax_enable_x64", True)  # before any array is created
key = jax.random.key(42)
key, subkey = jax.random.split(key)   # never reuse a key

# Verify reproducibility
import numpy as np
result_a = run_experiment(seed=0)
result_b = run_experiment(seed=0)
np.testing.assert_array_equal(result_a, result_b)  # same seed and hardware; across hardware use rtol=1e-12
```

---

## Universal Strategies

### Systematic Process

| Phase | Action |
|-------|--------|
| Reproduce | Minimal repro, fixed seed, exact environment |
| Isolate | Binary search — remove components until bug disappears |
| Hypothesize | What changed? Where does output first diverge? |
| Fix | Root cause, not symptoms |

### Python Profiling

```python
breakpoint()                                          # drop into pdb
import cProfile; cProfile.run('fn()', 'stats')
import pstats; pstats.Stats('stats').sort_stats('cumulative').print_stats(10)
```

### Git Bisect

```bash
git bisect start && git bisect bad && git bisect good v1.0.0
# test, then: git bisect good|bad  — repeat until done
git bisect reset
```

### Parallelism Checklist

- [ ] Fix all random seeds before comparing runs
- [ ] Reproduce with single-thread mode to isolate concurrency bugs
- [ ] Check for race conditions with `pytest-repeat` + `pytest-xdist`
- [ ] In JAX: call `jax.block_until_ready(result)` (works on tuples/dicts too) before stopping the timer (dispatch is asynchronous)
- [ ] In Julia: `SequentialMonteCarlo` below 0.7 uses `RNGPool`, which can abort under threads; use 0.7 or later

### Quick Checklist

- [ ] Reproduce with minimal example and fixed seed
- [ ] Print intermediate tensor values / shapes
- [ ] Verify input dtypes (float32 vs float64)
- [ ] Test in float64 mode if float32 suspected (`jax.config.update("jax_enable_x64", True)`)
- [ ] Check recent changes (git bisect)
- [ ] Profile before optimizing
