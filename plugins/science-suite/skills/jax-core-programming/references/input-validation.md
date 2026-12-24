# Input Validation at Scientific I/O Boundaries

Reject bad input where it enters. Check on the host when data is loaded, and inside `jit` only for values that exist only there.

| Check | Reject |
|-------|--------|
| Type | anything but the expected array type (masked arrays lose their mask in `np.asarray`) |
| Shape | wrong rank, empty, mismatched lengths |
| Dtype | anything but float64 / complex128 / int64, including silent float32 |
| Values | NaN, Inf |
| Axes | not strictly increasing |

## Host-side checks, before jit

Check the dtype of the object that arrived, **before** any conversion. `astype(np.float64)` on float32 data changes the label, not the lost digits, so fix the loader instead.

```python
import jax

jax.config.update("jax_enable_x64", True)  # before any array is created

import numpy as np


def require(name, a, dtype=np.float64, ndim=1):
    if type(a) is not np.ndarray and not isinstance(a, jax.Array):
        raise TypeError(f"{name}: expected ndarray or jax.Array, got {type(a).__name__}")
    if a.dtype != dtype:
        raise TypeError(f"{name}: dtype {a.dtype}, need {np.dtype(dtype)}")
    if a.ndim != ndim or a.size == 0:
        raise ValueError(f"{name}: shape {a.shape}, need non-empty {ndim}-D")
    a = np.asarray(a)
    if not np.isfinite(a).all():
        raise ValueError(f"{name}: {np.count_nonzero(~np.isfinite(a))} non-finite values")
    return a


def validate_series(t, y):
    t, y = require("t", t), require("y", y)
    if t.shape != y.shape:
        raise ValueError(f"shape mismatch: t {t.shape}, y {y.shape}")
    if not np.all(np.diff(t) > 0):
        raise ValueError("t must be strictly increasing")
    return t, y


def rejects(t, y):
    try:
        validate_series(t, y)
    except (TypeError, ValueError) as err:
        return str(err)
    raise AssertionError("bad input was accepted")


t = np.linspace(0.0, 1.0, 5)
y = t**2
assert validate_series(t, y)[0].dtype == np.float64
assert require("n", np.arange(3), np.int64).dtype == np.int64
assert require("z", np.ones(3, np.complex128), np.complex128).dtype == np.complex128

for bad_t, bad_y in [
    (t.astype(np.float32), y),
    (t, y.astype(np.complex64)),
    (t, np.where(t > 0.5, np.nan, y)),
    (t, np.where(t > 0.5, np.inf, y)),
    (t[::-1], y),
    (np.array([0.0, 0.5, 0.5, 0.8, 1.0]), y),
    (t, y[:-1]),
    (t, y[:, None]),
    (t, np.ma.masked_greater(y, 0.5)),
    (list(t), y),
]:
    print(rejects(bad_t, bad_y))
```

Do not drop or repair rows silently. If filtering is intended, make it an explicit step that logs how many rows it removed.

## Checks inside jit

A Python `if` on a traced value fails under `jit`. Use one of:

| Tool | Use when | Catch |
|------|----------|-------|
| `eqx.error_if` | guard a value inline, raise at run time | **use the returned value**, or the check is removed |
| `checkify` | collect errors as a value, also NaN checks | call `err.throw()` outside `jit`; only user checks are on by default |

```python
import jax

jax.config.update("jax_enable_x64", True)

import equinox as eqx
import jax.numpy as jnp
from jax.experimental import checkify


@eqx.filter_jit
def log_rate(k):
    k = eqx.error_if(k, k <= 0, "rate constant must be positive")  # rebind
    return jnp.log(k)


@eqx.filter_jit
def dropped(k):
    eqx.error_if(k, k <= 0, "never raised")  # result unused: check is eliminated
    return k


assert log_rate(jnp.array(2.0)).dtype == jnp.float64
try:
    log_rate(jnp.array(-1.0))
except RuntimeError as err:
    print("error_if raised:", "rate constant must be positive" in str(err))
else:
    raise AssertionError("not raised")
assert dropped(jnp.array(-1.0)) == -1.0


def log_increments(t):
    dt = jnp.diff(t)
    checkify.check(jnp.all(dt > 0), "t must be strictly increasing")
    return jnp.log(dt)


checked = jax.jit(checkify.checkify(log_increments, errors=checkify.user_checks | checkify.float_checks))

err, out = checked(jnp.array([0.0, 1.0, 3.0]))
err.throw()  # no-op on success
assert out.dtype == jnp.float64

err, _ = checked(jnp.array([1.0, 0.0]))
print(err.get())
try:
    err.throw()
except checkify.JaxRuntimeError as exc:  # a ValueError, unlike error_if's RuntimeError
    print("checkify raised:", type(exc).__name__)
else:
    raise AssertionError("not raised")

err, _ = checked(jnp.array([0.0, jnp.inf, jnp.inf]))  # inf - inf: caught by float_checks
assert err.get() is not None
print(err.get().splitlines()[0])
```

`checkify` adds run-time overhead. Keep it in the boundary wrapper or in debug runs, not inside an inner solver loop without measuring.

## Interpolation outside the data range

Every interpolator does something outside `[x[0], x[-1]]`. Choose it, and do not rely on the default.

| Call | Outside the range |
|------|-------------------|
| `jnp.interp(xq, x, f)` | holds the end value (override with `left=`, `right=`) |
| `interpax.interp1d(..., extrap=False)` (default) | NaN |
| `interpax.interp1d(..., extrap=True)` | extrapolates the end polynomial |
| `interpax.interp1d(..., extrap=(lo, hi))` | the given constants, zero gradient |

Neither function checks that the knots are sorted: unsorted `x` returns wrong numbers or NaN with no error. Validate the axis first. The default below is to raise on out-of-range queries.

```python
import jax

jax.config.update("jax_enable_x64", True)

import equinox as eqx
import interpax
import jax.numpy as jnp

x = jnp.array([0.0, 1.0, 2.0, 3.0])
f = x**2
xq = jnp.array([-1.0, 0.0, 3.0, 4.0])

nan_outside = interpax.interp1d(xq, x, f, method="monotonic", extrap=False)
assert jnp.isnan(nan_outside[jnp.array([0, 3])]).all()
assert jnp.allclose(nan_outside[1:3], jnp.array([0.0, 9.0]))
assert jnp.allclose(jnp.interp(xq, x, f), jnp.array([0.0, 0.0, 9.0, 9.0]))
extrapolated = interpax.interp1d(xq, x, f, method="linear", extrap=True)
assert jnp.allclose(extrapolated, jnp.array([-1.0, 0.0, 9.0, 14.0]))
assert nan_outside.dtype == extrapolated.dtype == jnp.float64

# Unsorted knots: no error, wrong numbers.
bad = jnp.interp(jnp.array(1.5), x[jnp.array([0, 2, 1, 3])], f[jnp.array([0, 1, 2, 3])])
assert not jnp.isclose(bad, 2.5)


@eqx.filter_jit
def interp_strict(xq, x, f):
    x = eqx.error_if(x, ~jnp.all(jnp.diff(x) > 0), "knots not strictly increasing")  # rejects NaN too
    # ~(inside) also rejects NaN queries
    xq = eqx.error_if(xq, ~jnp.all((xq >= x[0]) & (xq <= x[-1])), "query outside data range")
    return interpax.interp1d(xq, x, f, method="monotonic", extrap=False)


assert jnp.allclose(interp_strict(xq[1:3], x, f), jnp.array([0.0, 9.0]))
nan_knot = x.at[1].set(jnp.nan)
for bad_args in [(xq, x, f), (jnp.array([jnp.nan]), x, f), (xq[1:3], x[::-1], f), (xq[1:3], nan_knot, f)]:
    try:
        interp_strict(*bad_args)
    except RuntimeError:
        print("rejected")
    else:
        raise AssertionError("not rejected")
```

Never call `scipy.interpolate` inside `jit`; see the interpax section of the parent skill.
