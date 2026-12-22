#!/usr/bin/env python3
"""Force-activated rate, LCE spontaneous stretch, and Oregonator self-oscillation.

Run directly for the self-check (numpy + scipy, float64).
"""

import numpy as np
from scipy.integrate import solve_ivp

KB = 1.380649e-23  # J/K


def bell_factor(force_pN: float, dx_nm: float, T: float = 300.0) -> float:
    """Bell-Evans rate enhancement k(F)/k(0) = exp(F dx / kT)."""
    return float(np.exp(force_pN * 1e-12 * dx_nm * 1e-9 / (KB * T)))


def lce_stretch(Q: float) -> float:
    """Spontaneous stretch along the director for freely jointed rods, r^(1/3), r = (1+2Q)/(1-Q)."""
    return float(((1 + 2 * Q) / (1 - Q)) ** (1 / 3))


def oregonator(
    f: float, eps: float = 0.04, q: float = 0.002, t_end: float = 60.0
) -> np.ndarray:
    """Two-variable Tyson-Fife Oregonator; returns u(t) on the second half of the run."""

    def rhs(_: float, y: np.ndarray) -> list[float]:
        u, v = y
        return [(u - u * u - f * v * (u - q) / (u + q)) / eps, u - v]

    t = np.linspace(t_end / 2, t_end, 3000)
    sol = solve_ivp(
        rhs, (0.0, t_end), [0.3, 0.1], method="LSODA", t_eval=t, rtol=1e-9, atol=1e-11
    )
    assert sol.success, sol.message
    return np.asarray(sol.y[0], np.float64)


if __name__ == "__main__":
    assert np.isclose(bell_factor(4.1419, 1.0), np.e, rtol=1e-4)
    assert np.isclose(lce_stretch(0.0), 1.0) and np.isclose(
        lce_stretch(0.5), 4 ** (1 / 3)
    )
    osc, quiet = oregonator(f=1.0), oregonator(f=3.0)
    assert np.ptp(osc) > 0.3  # sustained oscillation
    assert np.ptp(quiet) < 1e-3  # steady state
    print(
        f"oscillation amplitude {np.ptp(osc):.3f}; steady-state ripple {np.ptp(quiet):.1e}"
    )
