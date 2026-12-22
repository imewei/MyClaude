#!/usr/bin/env python3
"""Havriliak-Negami loss, its peak frequency, and the conduction-free derivative.

Run directly for the self-check (numpy only, float64).
"""

import numpy as np

EPS0 = 8.8541878128e-12  # F/m


def havriliak_negami(
    w: np.ndarray, d_eps: float, tau: float, alpha: float, beta: float
) -> np.ndarray:
    """eps* - eps_inf = d_eps / (1 + (i w tau)^alpha)^beta, with eps* = eps' - i eps''."""
    return d_eps / (1 + (1j * np.asarray(w, np.float64) * tau) ** alpha) ** beta


def peak_frequency(tau: float, alpha: float, beta: float) -> float:
    """Angular frequency of the loss maximum (differs from 1/tau unless beta = 1)."""
    a = np.sin(alpha * np.pi / (2 + 2 * beta))
    b = np.sin(alpha * beta * np.pi / (2 + 2 * beta))
    return float((a / b) ** (1 / alpha) / tau)


def derivative_loss(w: np.ndarray, eps_real: np.ndarray) -> np.ndarray:
    """-(pi/2) d eps' / d ln w: removes ohmic conduction (Wubbenhorst and van Turnhout 2002)."""
    return -0.5 * np.pi * np.gradient(eps_real, np.log(w))


if __name__ == "__main__":
    w = np.logspace(-4, 4, 160001)
    for alpha, beta in [(1.0, 1.0), (0.7, 1.0), (0.8, 0.5)]:
        loss = -np.imag(havriliak_negami(w, 3.0, 1.0, alpha, beta))
        assert np.isclose(
            w[np.argmax(loss)], peak_frequency(1.0, alpha, beta), rtol=1e-3
        )
    debye = havriliak_negami(w, 3.0, 1.0, 1.0, 1.0)
    eps = debye + 2.5 - 1j * 1e-11 / (EPS0 * w)  # add DC conduction, sigma = 1e-11 S/m
    assert np.all(
        np.diff(-np.imag(eps)) < 0
    )  # conduction hides the peak in eps'': no local maximum left
    der = derivative_loss(w, np.real(eps))
    assert np.isclose(w[np.argmax(der)], 1.0, rtol=1e-3)
    assert np.isclose(der.max(), np.pi * 3.0 / 4, rtol=1e-3)
    print("HN peak formula and derivative loss verified")
