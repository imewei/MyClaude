# Intensity correlations: Siegert relation, speckle statistics, two-time functions

Theory behind g₂ analysis. Working formulas, notation (β, Γ, α) and fit practice live in [correlation-experimental-data](../../correlation-experimental-data/references/xpcs-analysis.md); estimator code in [correlation-computational-methods](../../correlation-computational-methods/references/xpcs-correlators.md).

Labels: **established**, **heuristic**, **[verify]**. The code block ran (numpy, seeded).

## Contents
- Field of N scatterers
- Siegert relation and contrast
- Static and reference fields
- Speckle and photon-count statistics
- Finite exposure time
- Two-time functions and non-stationarity
- Numerical check

## Field of N scatterers

The scattered field at wavevector q is E_q(t) = Σ_j b_j exp[i q·r_j(t)]. The intermediate scattering function is F(q,τ) = ⟨ρ_q(τ) ρ_q*(0)⟩/N with ρ_q = Σ_j exp(i q·r_j) (equal scatterers), F(q,0) = S(q), and the normalized field correlation is g₁(q,τ) = ⟨E_q*(0) E_q(τ)⟩/⟨|E_q|²⟩ = F(q,τ)/S(q). For N ≫ 1 independent phasors the central limit theorem makes E_q a zero-mean circular complex Gaussian variable (established): ⟨E E⟩ = 0, ⟨E*E⟩ = ⟨I⟩.

## Siegert relation and contrast

For a circular complex Gaussian field the fourth moment factorizes (Isserlis, or Wick, theorem):

    ⟨E*(0) E(0) E*(τ) E(τ)⟩ = ⟨E*(0)E(0)⟩⟨E*(τ)E(τ)⟩ + ⟨E*(0)E(τ)⟩⟨E(0)E*(τ)⟩ = ⟨I⟩² + |⟨E*(0)E(τ)⟩|²

so g₂(τ) = ⟨I(0)I(τ)⟩/⟨I⟩² = 1 + |g₁(τ)|² for full coherence. Partial coherence and finite detector pixels average over M independent speckle modes and reduce the fluctuation part: g₂ = 1 + β|g₁|² with β ≈ 1/M (established for the idealization of M equal, independent modes). Limits:

- Requires many scatterers per coherence volume (Gaussian field), stationarity, and averages over the ensemble (pixels or many speckles) equal to time averages.
- Fails for few scatterers, for non-Gaussian phase statistics, and when a deterministic or frozen field is present (next section).
- g₁ itself, including its sign and phase, is not accessible from g₂; only |g₁|² is.
- For Gaussian displacements, g₁ = exp[−q²⟨Δr_∥²(τ)⟩/2] with Δr_∥ the displacement along q. Non-Gaussian displacements (heterogeneous or intermittent motion) break the simple link between the exponent α of g₁ and the exponent of the mean-squared displacement.

## Static and reference fields

Let E = E_s + E_d with E_s static and E_d dynamic, ⟨|E_d|²⟩ = fI, ⟨|E_s|²⟩ = (1−f)I (I = total mean intensity).

- E_s a fixed random Gaussian speckle (non-ergodic solid-like sample), averaging over pixels (pixel-ensemble): the total field is still circular Gaussian with g₁,tot = (1−f) + f g₁,d, so g₂ − 1 = β|(1−f) + f g₁,d(τ)|², which equals β[(1−f) + f g₁,d(τ)]² only for real g₁,d (no flow or drift) (derived from the Isserlis result above; checked numerically).
- E_s a deterministic constant (local oscillator, heterodyne): the cross term is linear in g₁, g₂ − 1 = β[2f(1−f) Re g₁,d + f²|g₁,d|²] with f the dynamic fraction (derived; the (1−f)² constant is absent because the static field does not vary across the ensemble).
- Per-pixel time-average normalization removes the static speckle's contribution to the fluctuation: the plateau disappears and the contrast at short τ falls (simulation below). Therefore the time-averaged g₂ of a non-ergodic sample is not the ensemble g₂; a sample that never explores its configurations gives each pixel a different mean.

## Speckle and photon-count statistics

- Fully developed speckle, single pixel: P(I) = exp(−I/⟨I⟩)/⟨I⟩, contrast var/mean² = 1 (established).
- Averaging M independent speckles per pixel: gamma distribution, P(I) = (M/⟨I⟩)^M I^(M−1) exp(−MI/⟨I⟩)/Γ_E(M) with Γ_E the Euler gamma function, contrast 1/M = β (established).
- Poisson photon counts k on a gamma-distributed intensity: negative binomial, with mean k̄ and var(k) = k̄ + β k̄² (established; checked numerically). The excess (var − mean)/mean² estimates β from a static scatterer without any correlation analysis.
- Shot noise in the correlation: E[k(t)k(t)] = k̄ + ⟨I⟩²(1+β), so g₂(0) − 1 = β + 1/k̄; at τ ≥ one frame the counts are conditionally independent and E[k(t)k(t+τ)] = E[I(t)I(t+τ)], so the estimator is unbiased (only noisier). Exclude the τ = 0 point.
- Estimator noise: the scatter of g₂(τ) across independent realizations falls as 1/√N_pix at fixed N_t in simulation. Closed-form variances depend on β, k̄, the lag and the number of independent samples; validate by simulation or use empirical errors (pixel groups, block bootstrap) [verify before using any closed form]. Neighboring lags share data, so their errors are correlated.

## Finite exposure time

A frame integrates intensity over T. The measured contrast is β_T = β (2/T²) ∫₀^T (T − s)|g₁(s)|² ds (established). For g₁ = exp(−Γs): β_T/β = 2(e^(−x) − 1 + x)/x² with x = 2ΓT (the Debye function form; derived and checked numerically). It tends to 1 for ΓT ≪ 1 and to 2/x = 1/(ΓT) for ΓT ≫ 1, so fast relaxation reduces the apparent β and makes β_eff depend on q through Γ(q). For other g₁ integrate the formula numerically.

## Two-time functions and non-stationarity

Define C(q, t₁, t₂) = ⟨I(p,t₁) I(p,t₂)⟩_p / (⟨I(p,t₁)⟩_p ⟨I(p,t₂)⟩_p), averaged over the pixels p of a q-bin. The multi-tau g₂(τ) is the band average ⟨C(t, t+τ)⟩_t, which equals the stationary g₂ only when C depends on t₂ − t₁ alone (established). Aging: C depends on the age t_w = (t₁+t₂)/2 as well as τ; a common description has relaxation time τ_c ∝ t_w^μ (μ = 1 simple aging; definitions established, values empirical). Averaging a locally exponential decay over an aging window yields an apparent exponent α < 1 (simulation with g₂ − 1 = exp[−2|Δt|/τ_c(t̄)], τ_c ∝ t̄, stretched-exponential fit over lags 0.01 to 100 times τ_c at the start of the window: window 100 to 1000 in age gives α ≈ 0.86 for uniform weighting in age and 0.82 for log-uniform weighting; 100 to 400 gives 0.93 and 0.92; 100 to 110 gives 1.00; the fitted α also depends on the lag range and grid, so quote the weighting and lag range).

Dynamic heterogeneity from XPCS: a χ₄-like quantity is N(⟨C²⟩ − ⟨C⟩²), the variance over time origins of the pixel-averaged C(t, t+τ) at fixed τ, with N the number of independent speckles averaged (same normalization as the four-point definition above). It measures the temporal heterogeneity of a volume average, not a spatial ξ₄. The variance contains a noise term that falls as 1/N_pix: compute it for ROIs with different numbers of pixels and extrapolate to 1/N_pix → 0 to remove it, and expect the remainder to depend on ROI size [heuristic].

Out-of-equilibrium fluctuation-dissipation relations (effective temperature) need a response function measured on the same sample; XPCS gives correlations only, so it constrains but does not test them.

## Numerical check

```python
import numpy as np

rng = np.random.default_rng(1)

def ar1_field(n_pix, n_t, a, var=1.0):
    """Zero-mean circular complex Gaussian AR(1) field per pixel with <E*(t)E(t+k)>/var = a**k."""
    s = np.sqrt(var / 2)
    E = np.empty((n_t, n_pix), complex)
    E[0] = s * (rng.standard_normal(n_pix) + 1j * rng.standard_normal(n_pix))
    for t in range(1, n_t):
        xi = s * (rng.standard_normal(n_pix) + 1j * rng.standard_normal(n_pix))
        E[t] = a * E[t - 1] + np.sqrt(1 - a**2) * xi
    return E

def g2_sym(I, lags):
    """Pixel-ensemble g2 with symmetric normalization; I has shape (n_t, n_pix)."""
    out = []
    for k in lags:
        a, b = I[: len(I) - k], I[k:]
        out.append((a * b).mean() / (a.mean() * b.mean()))
    return np.array(out)

G_dt = 0.05
a = np.exp(-G_dt)                                     # g1(k) = exp(-Gamma k dt), Gamma dt = 0.05
lags = np.array([1, 5, 10, 20])

# Siegert: fully developed speckle, g2 - 1 = exp(-2 Gamma tau)
I = np.abs(ar1_field(2000, 400, a)) ** 2
print("Siegert :", np.round(g2_sym(I, lags) - 1, 3), "theory", np.round(np.exp(-2 * G_dt * lags), 3))
assert np.allclose(g2_sym(I, lags) - 1, np.exp(-2 * G_dt * lags), atol=0.03)

# static fraction: E = E_s + E_d, f = dynamic intensity fraction; g2 - 1 = [(1-f) + f g1_d]^2
f = 0.6
Es = ar1_field(2000, 1, 1.0, var=1 - f)[0]
I2 = np.abs(Es[None, :] + ar1_field(2000, 400, a, var=f)) ** 2
theory = ((1 - f) + f * a**lags) ** 2
print("static  :", np.round(g2_sym(I2, lags) - 1, 3), "theory", np.round(theory, 3))
assert np.allclose(g2_sym(I2, lags) - 1, theory, atol=0.04)

# photon counts: var(k) = kbar + beta kbar^2 ; g2(0) - 1 = beta + 1/kbar (shot noise), unbiased for lag >= 1
kbar = 0.2
k = rng.poisson(kbar * np.abs(ar1_field(4000, 300, a)) ** 2).astype(float)
print("var(k) %.3f vs %.3f ; g2(0)-1 = %.2f vs %.2f" % (k.var(), kbar + kbar**2, g2_sym(k, [0])[0] - 1, 1 + 1 / kbar))
assert abs(k.var() - (kbar + kbar**2)) < 0.01 and abs(g2_sym(k, [0])[0] - 1 - (1 + 1 / kbar)) < 0.3
```

Result: g₂ − 1 at lags 1, 5, 10, 20 was 0.910, 0.612, 0.373, 0.137 against 0.905, 0.607, 0.368, 0.135 (Siegert); 0.953, 0.762, 0.594, 0.395 against 0.942, 0.752, 0.584, 0.385 (static fraction f = 0.6); var(k) = 0.239 against 0.240; g₂(0) − 1 = 6.02 against 6.00. Residual differences are sampling noise of 2000 pixels.
