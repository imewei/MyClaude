# Orbax Checkpointing

The blocks run in order (tested with `orbax-checkpoint` 0.12.13, Flax 0.12 and JAX 0.8). Two entry points cover almost everything:

| Need | Use |
|---|---|
| One checkpoint, no history | `ocp.StandardCheckpointer` |
| A training run: numbered steps, cleanup, best-metric tracking, several items | `ocp.CheckpointManager` with `ocp.args` |

Paths must be absolute. Both save asynchronously: call `wait_until_finished()` before reading the files or exiting.

---

## 1. Save and Restore One Checkpoint

```python
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
from flax import nnx

jax.config.update("jax_enable_x64", True)

root = Path(tempfile.mkdtemp())  # use a persistent absolute path in a real run

params = {"w": jnp.ones((10, 5)), "b": jnp.zeros(10)}
with ocp.StandardCheckpointer() as checkpointer:
    checkpointer.save(root / "single", params)
    checkpointer.wait_until_finished()
    target = jax.tree.map(ocp.utils.to_shape_dtype_struct, params)  # shapes, dtypes and shardings
    restored = checkpointer.restore(root / "single", target)

assert restored["w"].dtype == jnp.float64
```

Pass a target when restoring. It fixes the tree structure, the dtypes and the device placement; without it, custom containers such as
Optax states come back as plain dictionaries and lists.

---

## 2. Training Runs with CheckpointManager

`StandardSave` holds arrays, `JsonSave` holds configuration and other metadata, and `Composite` groups them under names.

```python
options = ocp.CheckpointManagerOptions(
    save_interval_steps=100,  # save() skips other steps
    max_to_keep=3,  # keep the newest 3
    keep_period=500,  # and also every 500th step
)

with ocp.CheckpointManager(root / "run", options=options) as manager:
    for step in range(1001):
        # params, loss = train_step(params, batch)
        manager.save(
            step,
            args=ocp.args.Composite(
                params=ocp.args.StandardSave(params),
                meta=ocp.args.JsonSave({"step": step, "loss": 0.123}),
            ),
        )
    manager.wait_until_finished()
    assert manager.all_steps() == [0, 500, 800, 900, 1000]

    out = manager.restore(
        manager.latest_step(),
        args=ocp.args.Composite(params=ocp.args.StandardRestore(target), meta=ocp.args.JsonRestore()),
    )
assert out.meta["step"] == 1000
```

`keep_time_interval`, if used, takes a `datetime.timedelta`, not a number of seconds.

### Keep the Best Checkpoints

```python
best = ocp.CheckpointManagerOptions(max_to_keep=2, best_fn=lambda metrics: metrics["accuracy"], best_mode="max")
with ocp.CheckpointManager(root / "best", options=best) as manager:
    for step, accuracy in enumerate([0.70, 0.95, 0.80, 0.90]):
        manager.save(step, args=ocp.args.StandardSave(params), metrics={"accuracy": accuracy})
    manager.wait_until_finished()
    assert manager.best_step() == 1
    assert sorted(manager.all_steps()) == [1, 3]
```

---

## 3. Flax NNX: Save and Resume Model and Optimizer

Save `nnx.state(...)` of both objects and load it back with `nnx.update`. (`nnx.merge` needs a graph definition from `nnx.split`; it does
not accept a model.)

```python
def build():
    model = nnx.Linear(784, 10, param_dtype=jnp.float64, rngs=nnx.Rngs(0))
    return model, nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)


def loss_fn(model, x, y):
    return jnp.mean((model(x) - y) ** 2)


@nnx.jit
def train_step(model, optimizer, x, y):
    loss, grads = nnx.value_and_grad(loss_fn)(model, x, y)
    optimizer.update(model, grads)
    return loss


def save(manager, step, model, optimizer):
    manager.save(
        step,
        args=ocp.args.Composite(
            model=ocp.args.StandardSave(nnx.state(model)),
            optimizer=ocp.args.StandardSave(nnx.state(optimizer)),
        ),
    )


def resume(manager, model, optimizer):
    """Load the latest checkpoint into model and optimizer; return the next step to run."""
    step = manager.latest_step()
    if step is None:
        return 0
    abstract = lambda module: jax.tree.map(ocp.utils.to_shape_dtype_struct, nnx.state(module))
    out = manager.restore(
        step,
        args=ocp.args.Composite(
            model=ocp.args.StandardRestore(abstract(model)),
            optimizer=ocp.args.StandardRestore(abstract(optimizer)),
        ),
    )
    nnx.update(model, out.model)
    nnx.update(optimizer, out.optimizer)
    return step + 1


x, y = jnp.ones((8, 784)), jnp.zeros((8, 10))
model, optimizer = build()
with ocp.CheckpointManager(root / "nnx") as manager:
    for step in range(resume(manager, model, optimizer), 3):
        train_step(model, optimizer, x, y)
        save(manager, step, model, optimizer)
expected = train_step(model, optimizer, x, y)

# a new process: same code, resumes with the optimizer moments intact
model, optimizer = build()
with ocp.CheckpointManager(root / "nnx") as manager:
    assert resume(manager, model, optimizer) == 3
assert train_step(model, optimizer, x, y) == expected
```

---

## 4. Restore Part of a Checkpoint

Each item of a `Composite` is stored separately, so ask only for the ones needed. This is the reason to save model and optimizer as two items.

```python
abstract_model = jax.tree.map(ocp.utils.to_shape_dtype_struct, nnx.state(model))
with ocp.CheckpointManager(root / "nnx") as manager:
    out = manager.restore(2, args=ocp.args.Composite(model=ocp.args.StandardRestore(abstract_model)))
nnx.update(model, out.model)
```

---

## 5. Sharded and Multi-Host Checkpoints

The same calls work on sharded arrays: every host writes its own shards, and all hosts must call `save` and `restore`. Call
`jax.distributed.initialize()` first, and use a path that every host can reach. The sharding of the target decides the placement, so a
checkpoint can be restored onto a different mesh.

```python
from jax.sharding import NamedSharding, PartitionSpec as P

n = jax.device_count()
mesh = jax.make_mesh((n,), ("model",))
sharding = NamedSharding(mesh, P(None, "model"))
sharded = {"w": jax.device_put(jnp.arange(8.0 * n).reshape(8, n), sharding)}

with ocp.StandardCheckpointer() as checkpointer:
    checkpointer.save(root / "sharded", sharded)
    checkpointer.wait_until_finished()
    replicated = {"w": jax.ShapeDtypeStruct((8, n), jnp.float64, sharding=NamedSharding(mesh, P()))}
    restored = checkpointer.restore(root / "sharded", replicated)
assert restored["w"].is_fully_replicated and (restored["w"] == sharded["w"]).all()
```

---

## 6. Failures and Recovery

- An interrupted save leaves a temporary directory that `latest_step()` ignores, so a crash during a save cannot corrupt the older steps.
- An error in a background save is raised by the next `save`, by `wait_until_finished()` or by `check_for_errors()`. Do not catch and drop it.
- Retry only errors that can pass, such as a network file system time-out. A full disk will fail again.
- To write a copy elsewhere, use a second `CheckpointManager` with its own directory; `save` takes a step number, not a path.
- Test the resume path before a long run: train 3 steps, resume, and compare the next loss as section 3 does.

---

## 7. Size and Speed

- Checkpoints are compressed already; `StandardCheckpointer` has no argument to change that.
- Raise `save_interval_steps` before anything else. The training loop still waits for the copy from the device to the host.
- Save only what a restart needs: parameters, optimizer state, step, random key and the data position.
- To serve a model from TensorFlow, see the separate package `orbax-export` (it needs TensorFlow).
