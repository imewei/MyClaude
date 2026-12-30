"""Diffrax probes for JX-11 / NI-04 and the shared cross-language fixture (MX-03, MX-04).

Diffrax is a required dependency of the pinned test environment; if it is missing,
collection fails rather than skipping (incomplete verification is not success).
"""
import tomllib
from pathlib import Path

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

FIXTURE = tomllib.loads((Path(__file__).parents[1] / "fixtures/decay.toml").read_text())


def _solve(rate, throw, max_steps=500, rtol=1e-6, atol=1e-8, event=None):
    term = diffrax.ODETerm(lambda t, y, a: -a * y)
    return diffrax.diffeqsolve(term, diffrax.Tsit5(), 0.0, FIXTURE["t_end"], None,
                               jnp.array([FIXTURE["u0"]]), args=rate,
                               stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
                               max_steps=max_steps, throw=throw, event=event)


RATES = (0.5, 1.0, 5e4)  # the stiff third member cannot finish in 500 explicit steps


@pytest.fixture(autouse=True)
def x64():
    """Numerical probes run in float64 (SC-13); scoped, so the JX-09 probes still see the default."""
    with jax.enable_x64(True):
        yield


def test_JX11_throw_true_fails_the_whole_vmapped_batch():
    with pytest.raises(eqx.EquinoxRuntimeError, match="max_steps|maximum number"):
        jax.vmap(lambda r: _solve(r, True))(jnp.array(RATES))


def test_JX11_failed_member_can_look_plausible_unless_status_is_checked():
    sol = jax.vmap(lambda r: _solve(r, False))(jnp.array(RATES))
    ok = sol.result == diffrax.RESULTS.successful
    assert [bool(b) for b in ok] == [True, True, False]
    assert bool(jnp.all(jnp.isfinite(sol.ys[2]))), "no NaN to warn you"


def test_JX11_intended_event_stop_has_its_own_status():
    event = diffrax.Event(lambda t, y, args, **kwargs: y[0] - FIXTURE["event_threshold"])
    sol = _solve(FIXTURE["rate"], True, event=event)             # throw=True: an event is not an error
    assert bool(sol.result == diffrax.RESULTS.event_occurred)
    assert not bool(sol.result == diffrax.RESULTS.successful)


def test_NI04_unchecked_aggregate_silently_includes_the_failure():
    sol = jax.vmap(lambda r: _solve(r, False))(jnp.array(RATES))
    ok = sol.result == diffrax.RESULTS.successful
    finals = sol.ys[:, -1, 0]
    unchecked = jnp.mean(finals)                       # what a careless loss computes
    checked = jnp.sum(jnp.where(ok, finals, 0.0)) / jnp.sum(ok)
    assert bool(jnp.isfinite(unchecked)), "the bad aggregate raises no signal"
    assert int(jnp.sum(~ok)) == 1, "the policy must count and report the failure"
    assert not bool(jnp.isclose(unchecked, checked)), "and the failure changes the answer"


def test_MX03_shared_fixture_analytic_end_state():
    sol = _solve(FIXTURE["rate"], True, max_steps=10_000, rtol=1e-10, atol=1e-12)
    assert bool(sol.result == diffrax.RESULTS.successful)
    assert abs(float(sol.ys[-1, 0]) - FIXTURE["analytic_u_end"]) < 1e-8
