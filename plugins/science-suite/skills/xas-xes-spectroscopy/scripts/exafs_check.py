#!/usr/bin/env python3
"""EXAFS bookkeeping: E -> k, independent points, and the N / sigma^2 correlation.

Run directly for the self-check (numpy only, float64, seeded).
"""

import numpy as np

K2_PER_EV = 0.26246843  # 2 m_e / hbar^2 in 1/(Angstrom^2 eV)


def wavenumber(E: np.ndarray, E0: float) -> np.ndarray:
    """Photoelectron k (1/Angstrom) above the edge energy E0 (eV)."""
    return np.sqrt(K2_PER_EV * np.clip(np.asarray(E, np.float64) - E0, 0.0, None))


def independent_points(dk: float, dR: float) -> float:
    """Nyquist estimate 2 dk dR / pi; the number of fitted parameters must stay below it."""
    return 2.0 * dk * dR / np.pi


def fit_amplitude(
    k: np.ndarray, amp: np.ndarray, sigma_ln: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted fit ln(amp/amp_ref) = ln(N ratio) - 2 k^2 (delta sigma^2); returns parameters and covariance."""
    X = np.stack([np.ones_like(k), -2.0 * k**2], axis=1) / sigma_ln[:, None]
    cov = np.linalg.inv(X.T @ X)
    return cov @ (X.T @ (np.log(amp) / sigma_ln)), cov


if __name__ == "__main__":
    assert np.isclose(
        wavenumber(np.array([7112.0 + 100.0]), 7112.0)[0], 5.1231, atol=1e-3
    )
    assert np.isclose(independent_points(10.0, 2.0), 12.732, atol=1e-3)
    rng = np.random.default_rng(0)
    k = np.linspace(3.0, 12.0, 120)
    s = np.full_like(k, 0.03)
    amp = 0.8 * np.exp(-2 * k**2 * 0.002) * np.exp(rng.normal(0.0, s))
    p, cov = fit_amplitude(k, amp, s)
    corr = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    assert abs(np.exp(p[0]) - 0.8) < 0.03 and abs(p[1] - 0.002) < 3e-4
    assert corr > 0.8  # coordination number and disorder are strongly correlated
    print(f"N ratio={np.exp(p[0]):.3f} dsigma2={p[1]:.5f} corr={corr:.3f}")
