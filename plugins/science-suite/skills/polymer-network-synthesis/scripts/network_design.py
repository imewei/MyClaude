#!/usr/bin/env python3
"""Design numbers for dynamic polymer networks: gel point, gel temperature, graft density.

Run directly for the self-check (numpy only, float64).
"""

import numpy as np

R = 8.314462618  # J/(mol K)
N_A = 6.02214076e23


def weight_average_functionality(counts: np.ndarray, f: np.ndarray) -> float:
    """f_w = sum(N f^2) / sum(N f) over the molecules carrying one kind of group."""
    counts, f = np.asarray(counts, np.float64), np.asarray(f, np.float64)
    return float(np.sum(counts * f**2) / np.sum(counts * f))


def gel_conversion(f_w: float, g_w: float, r: float = 1.0) -> float:
    """Flory-Stockmayer critical conversion of the minority group (r = minority/majority <= 1).

    Assumes equal reactivity, no substitution effect and no intramolecular loops.
    A value above 1 means the formulation cannot gel.
    """
    if not 0.0 < r <= 1.0:
        raise ValueError("r must be in (0, 1]; put the minority group first")
    return float(1.0 / np.sqrt(r * (f_w - 1.0) * (g_w - 1.0)))


def equilibrium_conversion(K: np.ndarray | float, c0: float) -> np.ndarray:
    """A + B <=> AB with equal initial group concentration c0 (mol/L), K in L/mol."""
    b = 1.0 + 0.5 / (np.asarray(K, np.float64) * c0)
    return 1.0 / (
        b + np.sqrt(b**2 - 1.0)
    )  # not b - sqrt(...): that cancels to 0 at small K


def gel_temperature(dH: float, dS: float, c0: float, p_c: float) -> float:
    """Temperature (K) at which a dissociative network crosses p_c. dH J/mol, dS J/(mol K), 1 M standard state."""
    K_gel = p_c / (c0 * (1.0 - p_c) ** 2)
    return float(dH / (dS - R * np.log(K_gel)))


def graft_density(
    f_polymer: float, rho_core: float, radius_nm: float, Mn: float
) -> float:
    """Chains/nm^2 on spheres from the polymer mass fraction of the grafted particle (TGA).

    rho_core in g/cm^3, Mn in g/mol. Correct f_polymer for bare-core mass loss first.
    """
    sigma_cm2 = (
        f_polymer * rho_core * (radius_nm * 1e-7) * N_A / (3.0 * (1.0 - f_polymer) * Mn)
    )
    return float(sigma_cm2 * 1e-14)


if __name__ == "__main__":
    # A3 + B2 stoichiometric (triol + diacid): Flory gives 1/sqrt(2).
    assert np.isclose(gel_conversion(3, 2), 1 / np.sqrt(2))
    # Mixed triol/diol (1:1 molecules): f_w = (9 + 4) / 5.
    assert np.isclose(
        weight_average_functionality(np.array([1, 1]), np.array([3, 2])), 2.6
    )
    p_c = gel_conversion(4, 2)
    T = gel_temperature(dH=-80e3, dS=-150.0, c0=1.0, p_c=p_c)
    K_T = np.exp(80e3 / (R * T) - 150.0 / R)
    assert np.isclose(equilibrium_conversion(K_T, 1.0), p_c)
    assert equilibrium_conversion(2 * K_T, 1.0) > p_c  # stronger binding: gel
    assert np.isclose(
        equilibrium_conversion(np.array(1e-9), 1.0), 1e-9, rtol=1e-6, atol=0.0
    )  # weak-binding limit p = K c0
    sigma = graft_density(0.30, 2.2, 8.0, 30000.0)
    core_mass = 2.2 * 4 / 3 * np.pi * (8e-7) ** 3
    chains = core_mass * 0.3 / 0.7 * N_A / 30000.0
    assert np.isclose(sigma, chains / (4 * np.pi * 8.0**2))
    print(f"p_c(A4+B2)={p_c:.4f}  T_gel={T:.1f} K  sigma={sigma:.4f} chains/nm^2")
