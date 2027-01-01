---
name: correlation-experimental-data
disable-model-invocation: true
description: Interpret experimental correlation and scattering data - DLS g₂(τ) and Siegert relation, SAXS/WAXS/GISAXS reduction (calibration, azimuthal integration, background, absolute scale) to models (Guinier, Porod, form vs structure factor, gels, filled networks), in situ time-resolved series (SVD, kinetics, peak and invariant tracking), XPCS (g₂ contrast β, stretched or compressed exponents, two-time maps, aging, non-ergodic samples, counting statistics), FCS, Green-Kubo. Use for in situ SAXS or XPCS analysis; estimator code goes to correlation-computational-methods, theory to correlation-math-foundations, generic fitting to jax-optimization-pro.
---

# Experimental Data Interpretation

Correlation measurements from scattering, microscopy, and spectroscopy experiments. Snippets assume `import numpy as np`, `from scipy.optimize import curve_fit`, `from scipy.stats import linregress`.

## Expert Agent

For interpreting experimental data and connecting it to theoretical models, delegate to the expert agent:

- **`statistical-physicist`**: Unified specialist for experimental data analysis and soft matter physics.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`
  - *Capabilities*: DLS/SAXS analysis, rheology interpretation, and error propagation.

## Technique Overview

| Technique | Measured | Timescale | Key Parameters |
|-----------|----------|-----------|----------------|
| DLS | g₂(τ) intensity correlation | μs - s | D, R_h, α (shape exponent) |
| SAXS/SANS | I(q), S(q) | Static, or a series of frames | R_g, S(q→0), fractal d, q*, invariant Q |
| WAXS | Bragg peaks, amorphous halo | Static or frames | d-spacing, crystallinity, orientation |
| GISAXS | I(q_y, q_z), films at grazing incidence | Static or frames | lateral and vertical structure, α_c |
| XPCS | g₂(q,τ), C(q,t₁,t₂) | sub-μs (fast pixel-array detectors) - hours | Γ(q), α, β, aging exponent μ |
| FCS | G(τ) fluorescence | μs - s | τ_D, N, binding |
| Rheology | G*(ω), σ(t) | ms - s | η, G', G'' |

## Workflow: in situ synchrotron X-ray scattering

| Question | Method |
|----------|--------|
| Detector pixels to I(q) with error bars | geometry calibration, mask, per-pixel corrections, Poisson-error azimuthal integration, transmission-weighted background, absolute scale: [saxs-waxs-reduction](../saxs-waxs-reduction/SKILL.md) |
| What structure gives this curve | slope map, Guinier, Porod, invariant, P(q) vs S(q), gel and filled-network models, limits of the q-range |
| What changes during the stimulus | frame-distance map, SVD rank vs noise edge, kinetics, peak and invariant tracking, hysteresis and return-point tests |
| How fast and how stationary are the dynamics | g₂, β, multi-tau vs two-time, aging checks, α and Γ(q), non-ergodic plateaus, counting statistics |

Decision rules: reduce every frame of a series with one calibration and mask; carry Poisson variance through every subtraction; keep transmission, thickness and scale-factor errors as separate overall-scale terms; check stationarity before reading α < 1 as a broad relaxation spectrum; keep the dose per spot constant across a stimulus protocol.

## DLS Analysis

### Core Equations
```text
g₂(τ) = 1 + β|g₁(τ)|²         # Siegert relation, β = speckle contrast (not the stretching exponent)
g₁(τ) = exp(-Γτ)              # Brownian: Γ = Dq²
D = kT/(6πηR)                 # Stokes-Einstein
q = (4πn/λ₀)sin(θ_s/2)        # θ_s scattering angle, n refractive index (X-ray: q = (4π/λ)sin θ, 2θ = scattering angle)
```

### Extraction Code
```python
def analyze_dls(tau, g2, T=298, viscosity=0.001, wavelength=632.8e-9, angle=90, n=1.33):
    q = 4*np.pi*n/wavelength * np.sin(np.radians(angle)/2)

    def g2_model(tau, beta, Gamma):
        return 1 + beta * np.exp(-2*Gamma*tau)

    popt, pcov = curve_fit(g2_model, tau, g2, p0=[0.8, 1000])
    beta, Gamma = popt

    D = Gamma / q**2
    kT = 1.38e-23 * T
    R = kT / (6*np.pi*viscosity*D)

    return {'radius': R, 'diffusion': D, 'beta': beta}
```

### Stretched and Compressed Exponentials (KWW)
```python
def fit_kww(tau, g2, sigma=None):
    """g2 = 1 + beta*exp(-2*(tau/tau_c)**alpha); alpha < 1 stretched, alpha > 1 compressed; tau > 0 only."""
    def model(t, beta, tau_c, alpha):
        return 1 + beta * np.exp(-2 * (t / tau_c) ** alpha)
    popt, pcov = curve_fit(model, tau, g2, p0=[0.8, tau[len(tau) // 2], 0.9], sigma=sigma,
                           absolute_sigma=sigma is not None,
                           bounds=([0, 0.1 * tau[0], 0.1], [1, 10 * tau[-1], 3.0]))
    return {'beta': popt[0], 'tau_c': popt[1], 'alpha': popt[2], 'pcov': pcov}
```
β (contrast) and α (shape) are different parameters and are correlated in the fit: report the correlation matrix from `pcov`. Conventions and mean relaxation time ⟨τ⟩ = τ_c·gamma(1/α)/α: `references/xpcs-analysis.md`.

| α | Meaning |
|---|---------|
| 1.0 | Single exponential (Brownian) |
| 0.5-0.7 | Supercooled liquids, glasses; or averaging over an aging window (check stationarity) |
| < 0.5 | Broad distribution |
| 1.0-2 (often near 1.5) | Compressed: hyperdiffusive, ballistic-like motion; with Γ ∝ q it is reported for gels, glasses and jammed networks (empirical; mechanism model-dependent) |

## SAXS/SANS Analysis

### Structure Factor
```python
def extract_structure_factor(q, I_conc, I_dilute, phi_conc, phi_dilute):
    """S_eff(q) = [I_conc/phi_conc] / [I_dilute/phi_dilute]; same optics, same q-grid, particle form unchanged."""
    return (I_conc / phi_conc) / (I_dilute / phi_dilute)

def pair_distribution(q, S_q, rho):
    """g(r) via Fourier transform; needs S -> 1 at q_max (apply a damping window to limit truncation ripples)"""
    from scipy.integrate import simpson
    r = np.linspace(0.1, 50, 500)
    g_r = np.zeros_like(r)
    for i, r_val in enumerate(r):
        integrand = q * (S_q - 1) * np.sin(q * r_val)
        g_r[i] = 1 + (1/(2*np.pi**2*rho*r_val)) * simpson(integrand, x=q)
    return r, g_r
```
The ratio is valid for monodisperse spheres or under the decoupling approximation; networks and filled composites have no dilute reference (see `references/scattering-models-diagnostics.md`).

### Guinier Analysis
```python
def guinier_analysis(q, I, qrg_max=1.3, n_min=6):
    """Rg from ln I vs q^2 (unweighted); window refined until q*Rg <= qrg_max. Weighted version: references."""
    mask = np.arange(q.size) < n_min + 4
    for _ in range(20):
        fit = linregress(q[mask]**2, np.log(I[mask]))
        if fit.slope >= 0:
            return None
        R_g = np.sqrt(-3 * fit.slope)
        new = q * R_g <= qrg_max
        if new.sum() < n_min or np.array_equal(new, mask):
            break
        mask = new
    return {'R_g': R_g, 'I_0': np.exp(fit.intercept), 'n_points': int(mask.sum()), 'q_Rg_max': q[mask].max() * R_g}
```

### Porod Analysis

| Exponent of I(q) ~ q^(-p) | Structure |
|---------------------------|-----------|
| 4 | Sharp smooth interface (Porod law), I q⁴ → 2πΔρ²S/V |
| 3 to 4 | Surface fractal, p = 6 - D_s |
| 1 to 3 | Mass fractal, p = D_m (aggregates, networks) |
| > 4 | Diffuse interface, or a background subtraction error |

## XPCS Analysis

### Two-Time Correlation
```python
def two_time_correlation(frames):
    """C(t1,t2) for one q-bin; frames shape (n_t, n_pix). The diagonal carries shot noise: exclude it."""
    m = frames.mean(axis=1)
    return (frames @ frames.T / frames.shape[1]) / np.outer(m, m)
```
Contours of C parallel to the diagonal mean stationary dynamics; contours that fan out mean aging or a changing condition. Multi-tau and error estimates: `correlation-computational-methods`.

## FCS Analysis

### 3D Diffusion Model
```text
G(τ) = (1/N) × (1/(1+τ/τ_D)) × (1/√(1+τ/(ω²τ_D)))
D = r₀²/(4τ_D)
```

```python
def fcs_analysis(tau, G, r0=0.2e-6, omega=5):
    def G_3d(tau, N, tau_D):
        return (1/N) * (1/(1+tau/tau_D)) * (1/np.sqrt(1+tau/(omega**2*tau_D)))

    popt, _ = curve_fit(G_3d, tau, G, p0=[10, 1e-3])
    N, tau_D = popt
    D = r0**2 / (4*tau_D)
    return {'N': N, 'tau_D': tau_D, 'D': D}
```

## Green-Kubo Relations

| Transport Coefficient | Formula |
|----------------------|---------|
| Diffusion | D = (1/d)∫₀^∞⟨v(t)·v(0)⟩dt (d = spatial dimension; or ∫⟨vₓ(t)vₓ(0)⟩dt for one Cartesian component) |
| Viscosity | η = (V/kT)∫⟨σxy(t)σxy(0)⟩dt |
| Thermal conductivity | κ = (V/kT²)∫⟨J_x(t)J_x(0)⟩dt for one component of the heat-flux density; (V/3kT²)∫⟨J_q·J_q⟩dt for the dot product |

## Sum Rule Validation

| Sum Rule | Expression | Check |
|----------|------------|-------|
| Compressibility | S(0) = ρkTκ_T | Compare to measured S(q→0) |
| Short-distance limit | ∫₀^∞ q²[S(q)-1]dq = 2π²ρ[g(0)-1], so -2π²ρ for hard cores | Needs S→1 at large q; for hard cores q²[S−1] ≈ 4πρ d g(d⁺) cos(qd) (d the contact distance) does not decay, so the integral needs a convergence factor (Lorch window or exp(−εq²), ε→0) |
| Kramers-Kronig | χ''/χ' relation | Response functions |

## Best Practices

| Practice | Implementation |
|----------|----------------|
| Background subtraction | Required for scattering; transmission-weighted, variances added |
| Calibration | Known standards (latex spheres for DLS; silver behenate or a certified powder for q; glassy carbon for absolute scale) |
| Model selection | Start simple, add complexity if justified |
| Error analysis | Poisson propagation for counts; pixel-group or block bootstrap for g₂; covariance and correlation matrix for fits |
| Physical constraints | D > 0, 0 < β ≤ 1 (contrast), α in a stated range (0.1-3) |

## Checklist

- [ ] Background/baseline corrected
- [ ] Calibration with known standards; q and absolute scale checked after any geometry change
- [ ] Appropriate model selected (F-test, AIC)
- [ ] Physical constraints enforced
- [ ] Errors propagated through derived quantities; counting errors separate from overall-scale errors
- [ ] Stationarity and radiation-damage controls done before interpreting time dependence
- [ ] Results validated against sum rules
- [ ] Confidence intervals reported

## Further reading in this skill

- `references/saxs-waxs-gisaxs-reduction.md`: frames to I(q) (geometry, calibrants, polarization, integration code, background formula, absolute scale, GISAXS, WAXS).
- `references/scattering-models-diagnostics.md`: choosing a model, R_g, Q, specific surface, P(q) vs S(q), what the q-range resolves.
- `references/insitu-series.md`: kinetics, SVD rank, peak and invariant tracking, hysteresis and memory read-outs (runnable example).
- `references/xpcs-analysis.md`: any g₂ or two-time analysis; shared notation (β, Γ, α), stationarity, Γ(q) table, non-ergodic and counting-statistics rules.

See also: [gisaxs-dwba-fitting](../gisaxs-dwba-fitting/SKILL.md) (GISAXS Born versus DWBA modelling and fitting); [rheo-xpcs](../rheo-xpcs/SKILL.md) (XPCS under shear or flow: advective envelope and protocols).
