"""JAX regression probes: each test pins a JAX behavior that a JX rule depends on.

Needs only JAX. Imports are unconditional on purpose: a missing dependency must fail
collection (incomplete verification), not skip tests and report success.
If a test fails after a JAX upgrade, the behavior changed: re-read the rule, not just the test.
"""
import os
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import pytest
from jax import lax
from jax.experimental import checkify
from jax.test_util import check_grads


# --- JX-09 precision: run in a fresh process so this session's config cannot leak in --------
def _fresh(code: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("JAX_ENABLE_X64")}
    out = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env,
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_JX09_default_precision_is_float32_and_float64_request_is_truncated():
    out = _fresh("""
        import warnings, jax.numpy as jnp
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            x = jnp.arange(3, dtype="float64")
        print(jnp.ones(2).dtype, x.dtype, bool(w))
    """)
    assert out == "float32 float32 True", out


def test_JX09_scoped_x64_context_manager():
    out = _fresh("""
        import jax, jax.numpy as jnp
        with jax.enable_x64(True):
            inside = jnp.ones(1, dtype=jnp.float64).dtype
        print(inside, jnp.ones(1).dtype)
    """)
    assert out == "float64 float32", out


def test_JX09_python_scalars_are_weakly_typed():
    x = jnp.ones(2, dtype=jnp.float16)
    assert (x * 2.0).dtype == jnp.float16, "a Python float does not promote the array"
    assert (x * jnp.float32(2.0)).dtype == jnp.float32, "a typed scalar does"


# --- JX-08 randomness --------------------------------------------------------------
def test_JX08_key_reuse_reproduces_and_split_keys_differ():
    k = jax.random.key(0)
    assert bool(jnp.all(jax.random.normal(k, (4,)) == jax.random.normal(k, (4,))))
    k1, k2 = jax.random.split(k)
    assert not bool(jnp.all(jax.random.normal(k1, (4,)) == jax.random.normal(k2, (4,))))


# --- JX-05 control flow -------------------------------------------------------------
def _power_while(t):
    return lax.while_loop(lambda c: c[0] < 5, lambda c: (c[0] + 1, c[1] * t), (0, 1.0))[1]


def test_JX05_while_loop_is_forward_only():
    assert float(jax.jvp(_power_while, (2.0,), (1.0,))[1]) == 80.0
    with pytest.raises(ValueError, match="[Rr]everse-mode"):
        jax.grad(_power_while)(2.0)


def test_JX05_fori_loop_static_bounds_is_reverse_differentiable():
    assert float(jax.grad(lambda t: lax.fori_loop(0, 5, lambda i, c: c * t, 1.0))(2.0)) == 80.0


def test_JX05_fori_loop_traced_bounds_is_forward_only():
    dyn = jax.jit(lambda t, n: lax.fori_loop(0, n, lambda i, c: c * t, 1.0))
    assert float(jax.jvp(lambda t: dyn(t, jnp.int32(5)), (2.0,), (1.0,))[1]) == 80.0
    with pytest.raises(ValueError, match="[Rr]everse-mode"):
        jax.grad(dyn)(2.0, jnp.int32(5))


# --- JX-06 indexing ------------------------------------------------------------------
def test_JX06_default_out_of_bounds_is_silent():
    a = jnp.arange(10)
    assert int(a[11]) == 9, "read clamps"
    assert bool(jnp.all(a.at[20].set(-1) == a)), "write is dropped"


def test_JX06_explicit_modes_do_not_raise_and_clip_corrupts():
    a = jnp.arange(10)
    assert int(a.at[11].set(-1, mode="clip")[9]) == -1, "clip overwrites the boundary element"
    assert bool(jnp.all(a.at[11].set(-1, mode="drop") == a)), "drop discards silently"
    assert int(a.at[11].get(mode="fill", fill_value=-7)) == -7, "fill returns a sentinel..."
    assert bool(jnp.isnan(jnp.arange(10.0).at[11].get(mode="fill"))), "...NaN by default for floats"


def test_JX06_checkify_index_checks_catch_it():
    f = checkify.checkify(lambda a, i: a[i], errors=checkify.index_checks)
    err, _ = jax.jit(f)(jnp.arange(10), 11)
    assert err.get() is not None and "out-of-bounds" in err.get()


# --- JX-12 branches and gradients ---------------------------------------------------
def test_JX12_where_and_select_unselected_branch_poisons_gradient():
    assert bool(jnp.isnan(jax.grad(lambda x: jnp.where(x > 0, jnp.sqrt(x), 0.0))(0.0)))
    assert bool(jnp.isnan(jax.grad(lambda x: lax.select(x > 0, jnp.sqrt(x), 0.0))(0.0)))
    guarded = jax.grad(lambda x: jnp.where(x > 0, jnp.sqrt(jnp.where(x > 0, x, 1.0)), 0.0))(0.0)
    assert float(guarded) == 0.0


def _cond_sqrt(x):
    return lax.cond(x > 0, jnp.sqrt, lambda x: 0.0, x)


def test_JX12_lax_cond_gradient_is_finite_scalar_and_vmapped():
    xs = jnp.array([0.0, 1.0])
    assert float(jax.grad(_cond_sqrt)(0.0)) == 0.0
    for g in (jax.grad(lambda v: jnp.sum(jax.vmap(_cond_sqrt)(v)))(xs),
              jax.vmap(jax.grad(_cond_sqrt))(xs),
              jnp.diag(jax.jacrev(jax.vmap(_cond_sqrt))(xs))):
        assert bool(jnp.all(jnp.isfinite(g))), g


def test_JX12_vmapped_cond_evaluates_both_branches():
    jaxpr = str(jax.make_jaxpr(jax.vmap(_cond_sqrt))(jnp.array([0.0, 1.0])))
    assert "select_n" in jaxpr and "sqrt" in jaxpr


# --- JX-13 custom derivatives ---------------------------------------------------------
@jax.custom_jvp
def softplus(x):
    return jnp.logaddexp(x, 0.0)  # stable for large |x|


@softplus.defjvp
def _softplus_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    return softplus(x), jax.nn.sigmoid(x) * dx


@jax.custom_vjp
def scaled_square(x):
    return 3.0 * x**2


scaled_square.defvjp(lambda x: (scaled_square(x), x), lambda x, g: (6.0 * x * g,))


@jax.custom_vjp
def wrong_vjp(x):
    return jnp.sin(x)


wrong_vjp.defvjp(lambda x: (jnp.sin(x), x), lambda x, g: (jnp.sin(x) * g,))  # should be cos


# Finite-difference checks need float64 here: in float32 the reference itself is off by ~0.5%,
# which is VF-06's point about choosing step and precision for the conditioning.
@pytest.mark.parametrize("x", [-30.0, 0.3, 30.0])
def test_JX13_check_grads_accepts_correct_custom_rules(x):
    with jax.enable_x64(True):
        x = jnp.float64(x)
        check_grads(softplus, (x,), order=1, modes=("fwd", "rev"))
        check_grads(scaled_square, (x,), order=1, modes=("rev",))


def test_JX13_check_grads_rejects_a_wrong_custom_vjp():
    with jax.enable_x64(True), pytest.raises(AssertionError):
        check_grads(wrong_vjp, (jnp.float64(0.3),), order=1, modes=("rev",))


# --- JX-14 benchmarking --------------------------------------------------------------
def test_JX14_compilation_is_separable_and_pytrees_block():
    f = jax.jit(lambda m: jnp.linalg.solve(m @ m.T + 10 * jnp.eye(m.shape[0]), m.sum(1)))
    m = jax.random.normal(jax.random.key(1), (50, 50))
    compiled = f.lower(m).compile()  # compile step measurable on its own
    out = jax.block_until_ready({"a": compiled(m), "b": (compiled(m),)})
    assert isinstance(out, dict) and out["a"].shape == (50,)


def test_JX07_lax_map_batch_size():
    assert bool(jnp.all(lax.map(lambda v: v * 2, jnp.arange(8.0), batch_size=4) == jnp.arange(8.0) * 2))
