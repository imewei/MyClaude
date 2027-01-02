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
import numpy as np
import pytest
from jax import lax
from jax.experimental import checkify
from jax.test_util import check_grads


# --- JX-09 precision: run in a fresh process so this session's config cannot leak in --------
def _fresh(code: str, **extra_env: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("JAX_ENABLE_X64")}
    env.update(extra_env)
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


def test_JX17_python_scalars_are_weakly_typed():
    x = jnp.ones(2, dtype=jnp.float16)
    assert (x * 2.0).dtype == jnp.float16, "a Python float does not promote the array"
    assert (x * jnp.float32(2.0)).dtype == jnp.float32, "a typed scalar does"


# --- JX-09 / JX-17 / SC-13..15: float64, complex128 and int64 are mandatory -------------------
def test_JX09_x64_off_truncates_complex_and_int_requests():
    out = _fresh("""
        import warnings, jax.numpy as jnp
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            c = jnp.zeros(2, dtype="complex128")
            i = jnp.arange(3, dtype="int64")
        print(c.dtype, i.dtype, jnp.arange(3).dtype, bool(w))
    """)
    assert out == "complex64 int32 int32 True", out


def test_JX09_x64_off_narrows_silently_without_an_explicit_dtype():
    out = _fresh("""
        import warnings, numpy as np, jax, jax.numpy as jnp
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            f = jnp.asarray(np.ones(2))
            i = jnp.asarray(np.array([5_000_000_000]))
            j = jax.jit(lambda x: x)(np.ones(2))
        try:
            jnp.asarray(5_000_000_000)
            python_int = "wrapped"
        except OverflowError:
            python_int = "raised"
        print(f.dtype, i.dtype, int(i[0]), j.dtype, len(w), python_int)
    """)
    assert out == "float32 int32 705032704 float32 0 raised", out


def test_JX09_x64_on_gives_64_bit_defaults_by_env_var_and_by_config():
    probe = ('print(jnp.zeros(()).dtype, jnp.arange(3).dtype, jnp.array(1j).dtype, '
             'jnp.array([1, 2]).dtype, jax.config.jax_enable_x64)')
    expected = "float64 int64 complex128 int64 True"
    assert _fresh(f"import jax, jax.numpy as jnp\n{probe}", JAX_ENABLE_X64="1") == expected
    assert _fresh(f"import jax\njax.config.update('jax_enable_x64', True)\n"
                  f"import jax.numpy as jnp\n{probe}") == expected


def test_JX09_x64_flag_is_readable_so_a_library_can_refuse_to_run_without_it():
    read = "import jax; print(jax.config.jax_enable_x64)"
    assert _fresh(read) == "False"
    assert _fresh(read, JAX_ENABLE_X64="1") == "True"


def test_JX17_32_bit_operand_survives_x64_scalar_arithmetic():
    out = _fresh("""
        import jax.numpy as jnp, numpy as np
        a = jnp.ones(2, dtype=jnp.float32)
        n = np.ones(2, dtype=np.float32)
        print((a * 2.0).dtype, (a + jnp.ones(2)).dtype, jnp.asarray(n).dtype,
              jnp.asarray(n, dtype=jnp.float64).dtype)
    """, JAX_ENABLE_X64="1")
    assert out == "float32 float64 float32 float64", out


def test_JX17_default_device_executes_float64_complex128_and_int64():
    # Runs on whatever device JAX selects: CPU in the locked environment, a GPU where a CUDA plugin is installed.
    out = _fresh("""
        import jax.numpy as jnp
        z = jnp.arange(3, dtype=jnp.complex128) * (1 + 2j)
        i = jnp.arange(3, dtype=jnp.int64) * 2**40
        x = jnp.full((1_000_000,), 0.1, dtype=jnp.float64)
        # a float32 sum of 1e6 * 0.1 is off by about 1e-2; a float64 sum is not
        tiny = jnp.asarray(1e-12 + 1e-12j, dtype=jnp.complex128)   # lost if the device computes in complex64
        assert abs(complex((1 + 1j + tiny) - (1 + 1j)) / (1e-12 + 1e-12j) - 1) < 1e-3
        print(z.dtype, i.dtype, x.dtype, abs(float(x.sum()) - 1e5) < 1e-6, int(i[2]) == 2 * 2**40)
    """, JAX_ENABLE_X64="1")
    assert out == "complex128 int64 float64 True True", out


def test_SC16_text_needs_17_digits_and_binary_formats_keep_the_dtype(tmp_path):
    x = 0.1 + 0.2                                     # 0.30000000000000004
    assert float(repr(x)) == x and float(format(x, ".17g")) == x
    assert float(format(x, ".15g")) != x and float(format(x, ".6g")) != x
    assert float(np.float32(x)) != x                  # a float32 write loses digits
    z = np.array([x + 2j * x, 1 - 3j], dtype=np.complex128)
    i = np.array([2**40 + 1], dtype=np.int64)
    np.savez(tmp_path / "a.npz", z=z, i=i)
    back = np.load(tmp_path / "a.npz")
    assert back["z"].dtype == np.complex128 and np.array_equal(back["z"], z)
    assert back["i"].dtype == np.int64 and np.array_equal(back["i"], i)
    np.savetxt(tmp_path / "a.txt", [x])               # numpy's default format is %.18e
    assert np.loadtxt(tmp_path / "a.txt") == x


def test_SC15_int64_arithmetic_wraps_silently():
    out = _fresh("""
        import jax.numpy as jnp
        x = jnp.asarray(2**62, dtype=jnp.int64)
        top = jnp.asarray(2**63 - 1, dtype=jnp.int64)
        print(int(x * 4), bool(top + 1 == jnp.asarray(-2**63, dtype=jnp.int64)))
    """, JAX_ENABLE_X64="1")
    assert out == "0 True", out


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


def test_JX12_epsilon_floor_still_gives_a_nan_gradient():
    def grad_at_zero(inner):
        return jax.grad(lambda x: jnp.where(x > 0, inner(x) ** -2, 0.0))(jnp.float64(0.0))
    with jax.enable_x64(True):
        assert bool(jnp.isnan(grad_at_zero(lambda x: jnp.maximum(x, 1e-120))))
        assert float(grad_at_zero(lambda x: jnp.where(x > 0, x, 1.0))) == 0.0


def _cond_sqrt(x):
    return lax.cond(x > 0, jnp.sqrt, lambda x: 0.0, x)


def test_JX12_lax_cond_gradient_is_finite_scalar_and_vmapped():
    xs = jnp.array([0.0, 1.0])
    assert float(jax.grad(_cond_sqrt)(0.0)) == 0.0
    for g in (jax.grad(lambda v: jnp.sum(jax.vmap(_cond_sqrt)(v)))(xs),
              jax.vmap(jax.grad(_cond_sqrt))(xs),
              jnp.diag(jax.jacrev(jax.vmap(_cond_sqrt))(xs))):
        assert bool(jnp.allclose(g, jnp.array([0.0, 0.5]))), g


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
    f = jax.jit(lambda m: jnp.linalg.matrix_power(m @ m.T / m.shape[0], 16))   # slow enough to still be running
    m = jax.random.normal(jax.random.key(1), (1500, 1500)).block_until_ready()
    compiled = f.lower(m).compile()  # compile step measurable on its own
    out = jax.block_until_ready({"a": compiled(m), "b": (compiled(m),)})
    assert [x.is_ready() for x in jax.tree.leaves(out)] == [True, True], "every leaf was waited for"


def test_JX07_lax_map_batch_size():
    assert bool(jnp.all(lax.map(lambda v: v * 2, jnp.arange(8.0), batch_size=4) == jnp.arange(8.0) * 2))


def test_JX09_scoped_result_loses_64_bit_outside_and_in_a_new_thread():
    out = _fresh("""
        import threading
        import jax, jax.numpy as jnp, numpy as np
        seen = []
        with jax.enable_x64(True):
            x = jnp.arange(3.0)
            thread = threading.Thread(target=lambda: seen.append(jnp.arange(3.0).dtype))
            thread.start()
            thread.join()
        print(x.dtype, seen[0], (x + 1).dtype, (np.asarray(x) + 1).dtype)
    """)
    assert out == "float64 float32 float32 float64", out


def test_JX06_padding_with_the_axis_length_is_dropped_but_minus_one_is_not():
    ones, zeros = jnp.ones(3), jnp.zeros(4)
    padded, negative = jnp.array([0, 4, 4]), jnp.array([0, -1, -1])
    assert zeros.at[padded].add(ones, mode="drop").tolist() == [1, 0, 0, 0]
    assert zeros.at[negative].add(ones, mode="drop").tolist() == [1, 0, 0, 2]
    data = jnp.arange(1.0, 5.0)
    assert data.at[padded].get(mode="fill", fill_value=0.0).tolist() == [1, 0, 0]
    assert zeros.at[padded].add(data[padded], mode="drop").tolist() == [1, 0, 0, 0], "a clamped read feeding a dropped write"


def test_SC13_library_bookkeeping_and_boolean_mean_are_32_bit_under_x64():
    out = _fresh("""
        import jax, jax.numpy as jnp
        from jax.experimental import sparse
        mask = jnp.array([True, False])
        print(sparse.BCOO.fromdense(jnp.eye(2)).indices.dtype, mask.mean().dtype, mask.mean(dtype=jnp.float64).dtype)
    """, JAX_ENABLE_X64="1")
    assert out == "int32 float32 float64", out
