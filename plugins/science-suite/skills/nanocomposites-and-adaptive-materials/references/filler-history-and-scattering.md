# Filler history and scattering: tested examples

Companion to `../SKILL.md`. numpy/scipy only; run with the seeds shown.

## 1. Bound layer and the hydrodynamic baseline

`φ_eff = φ(1 + Δ/R)³` treats the bound layer as a uniform shell of thickness Δ on spheres of radius R. It holds before neighbouring shells overlap and for a single particle size. The Guth-Gold form `G/G_m = 1 + 2.5φ + 14.1φ²` is the baseline for rigid spheres with perfect adhesion below percolation.

## 2. Kraus fit of an amplitude sweep with uncertainty

Synthetic `G'(γ)`: G'₀ = 3.0 MPa, G'_∞ = 1.0 MPa, γ_c = 0.05, m = 0.6, 2 % multiplicative noise, 25 log-spaced amplitudes. Fit with bounds, report parameter errors from the covariance, check the reduced χ². Run the fit on the up-sweep and the down-sweep separately; a difference is the history effect and a single fit to both would hide it.

## 3. SAXS invariant check for dilute spheres

For a dilute two-phase system the orientation-averaged invariant is `Q = ∫₀^∞ q² I(q) dq = 2π² Δρ² φ(1−φ)`. For dilute spheres `I(q) = Δρ² φ V_p P(q)`, so `V_p ∫ q² P(q) dq` must equal `2π²`. The numerical integral below confirms the normalisation. In real data the integral needs extrapolation to q → 0 (Guinier) and q → ∞ (Porod `q⁻⁴`), absolute intensity, and a subtraction of the flat background.

```python
import numpy as np
from scipy.optimize import curve_fit
from scipy.integrate import quad

# (a) bound layer and Guth-Gold
phi, R, dl = 0.10, 10.0, 2.0                         # filler fraction, particle radius, layer thickness (nm)
phi_eff = phi * (1 + dl / R) ** 3
gg = lambda p: 1 + 2.5 * p + 14.1 * p ** 2
print(f"phi_eff = {phi_eff:.4f}; G/Gm bare = {gg(phi):.3f}, with bound layer = {gg(phi_eff):.3f}")
assert abs(phi_eff - 0.1728) < 1e-4

# (b) Kraus fit of an amplitude sweep
rng = np.random.default_rng(6)
kraus = lambda g, G0, Ginf, gc, m: Ginf + (G0 - Ginf) / (1 + (g / gc) ** (2 * m))
g = np.logspace(-3, 0, 25)
true = (3.0, 1.0, 0.05, 0.6)                          # MPa, MPa, strain, exponent
y = kraus(g, *true) * (1 + 0.02 * rng.standard_normal(g.size))
p, C = curve_fit(kraus, g, y, p0=[2.0, 0.5, 0.1, 0.5], sigma=0.02 * y, absolute_sigma=True,
                 bounds=([0.1, 0.0, 1e-3, 0.1], [10, 5, 1.0, 2.0]))
for name, v, e, tv in zip(("G0", "Ginf", "gamma_c", "m"), p, np.sqrt(np.diag(C)), true):
    print(f"{name:8s} = {v:.3f} +/- {e:.3f} (true {tv})")
    assert abs(v - tv) < 4 * e
chi2 = np.sum(((y - kraus(g, *p)) / (0.02 * y)) ** 2) / (g.size - 4)
print(f"chi2_red = {chi2:.2f}")

# (c) scattering invariant for dilute spheres: Q = int q^2 I(q) dq = 2 pi^2 drho^2 phi
Rs = 5.0                                              # nm
P = lambda q: (3 * (np.sin(q * Rs) - q * Rs * np.cos(q * Rs)) / (q * Rs) ** 3) ** 2
Vp = 4 / 3 * np.pi * Rs ** 3
Q = sum(quad(lambda q: q ** 2 * P(q) * Vp, a, a + 1.0, limit=200)[0] for a in np.arange(0, 400, 1.0))
print(f"int q^2 P(q) Vp dq = {Q:.3f} vs 2 pi^2 = {2*np.pi**2:.3f}")
assert abs(Q / (2 * np.pi ** 2) - 1) < 0.01
```

Observed: φ_eff = 0.1728 and `G/G_m` 1.391 → 1.853; Kraus parameters recovered within 2σ (m = 0.552 ± 0.027 against 0.6; G'_∞ = 0.957 ± 0.024 against 1.0), reduced χ² 1.22; invariant 19.730 against 2π² = 19.739. The Kraus parameters are correlated (m with γ_c, G'_∞ with both), so report the covariance, not only the marginal errors.

## 4. In situ SAXS and XPCS: measurement notes

- Match loading and reloading at equal stretch and equal elapsed time; relaxation between steps otherwise mimics a structural difference.
- Affine test: overlay measured peak or shoulder positions on `q∥/λ` and `q⊥ λ^(1/2)`. Treat departures as evidence of rearrangement only after checking sample compressibility and slip at the grips.
- Absolute-intensity normalisation (glassy carbon or water) is required for invariants. Without it, use the shape of `I(q)` and ratios only.
- Pre-shear then rest is the standard way to set the zero of age before an XPCS age series; for age extraction see `science-suite:glass-and-collective-dynamics` and `science-suite:correlation-experimental-data`.
- Run a dose series: polymer matrices crosslink or scission under intense beams, which changes modulus and dynamics.
