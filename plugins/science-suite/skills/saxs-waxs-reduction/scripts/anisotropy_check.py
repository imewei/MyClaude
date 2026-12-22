#!/usr/bin/env python3
"""Azimuthal anisotropy of I(chi) at fixed |q| with detector gaps.

Run directly for the self-check (numpy only, float64, seeded).
"""

import numpy as np


def fit_anisotropy(
    chi: np.ndarray, I: np.ndarray, sigma: np.ndarray
) -> tuple[float, float, float]:
    """Weighted fit of harmonics 0, 2, 4 over the unmasked bins (NaN or sigma <= 0 = masked).

    Returns (A2, chi0, A_f): A2 = second-harmonic amplitude / mean, chi0 = direction of
    maximum second harmonic (radians, mod pi), A_f = alignment factor = A2 / 2.
    """
    chi, I, sigma = (np.asarray(a, np.float64) for a in (chi, I, sigma))
    good = np.isfinite(I) & np.isfinite(sigma) & (sigma > 0)
    c = chi[good]
    X = np.stack(
        [np.ones_like(c), np.cos(2 * c), np.sin(2 * c), np.cos(4 * c), np.sin(4 * c)],
        axis=1,
    )
    coef = np.linalg.lstsq(X / sigma[good, None], I[good] / sigma[good], rcond=None)[0]
    a0, a2, b2 = coef[:3]
    A2 = float(np.hypot(a2, b2) / a0)
    return A2, float(0.5 * np.arctan2(b2, a2) % np.pi), A2 / 2


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    chi = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    A2_true, chi0_true = 0.30, np.deg2rad(35.0)
    mean = 400.0 * (1 + A2_true * np.cos(2 * (chi - chi0_true)))
    I = rng.poisson(mean).astype(np.float64)
    sigma = np.sqrt(np.maximum(I, 1.0))
    I[(chi > 0.4) & (chi < 1.3)] = np.nan  # module gap / beamstop arm
    A2, chi0, A_f = fit_anisotropy(chi, I, sigma)
    assert abs(A2 - A2_true) < 0.02 and abs(np.rad2deg(chi0 - chi0_true)) < 3.0
    # The unfitted Fourier sum over the surviving bins is biased by the gap.
    good = np.isfinite(I)
    naive = 2 * abs(np.sum(I[good] * np.exp(2j * chi[good]))) / np.sum(I[good])
    assert abs(naive - A2_true) > 3 * abs(A2 - A2_true)
    print(
        f"A2={A2:.3f} (true {A2_true}), chi0={np.rad2deg(chi0):.1f} deg, A_f={A_f:.3f}, naive sum={naive:.3f}"
    )
