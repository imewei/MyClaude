# Standard scattering models and diagnostics

What each q-regime tells you, which model to try, and what the measured q-range can and cannot resolve. Reduction and static form/structure-factor fits: [saxs-waxs-reduction](../../saxs-waxs-reduction/SKILL.md). Time series: [insitu-series.md](insitu-series.md). Dynamics: [xpcs-analysis.md](xpcs-analysis.md).

Labels: **established**, **heuristic**, **[verify]**.

## Contents
- Read the log-log slope first
- Guinier
- Porod and invariants
- Form factor versus structure factor
- Polymer solutions, gels and networks
- Nanoparticle-filled networks
- Associative and dynamic-bond networks (static signatures)
- What a q-range can and cannot resolve
- Diagnostics

## Read the log-log slope first

| Slope of I(q) | Structure | Note |
|---------------|-----------|------|
| 0 at low q | finite objects, q R_g < 1 | Guinier plateau, I(0) ∝ n V² Δρ² |
| −1 | thin rigid rods, 1/L < q < 1/R_c | |
| −2 | Gaussian chain (θ conditions), thin sheets | |
| −5/3 ≈ −1.67 (or −1/ν with ν ≈ 0.588, −1.70) | swollen chain in good solvent | Flory and renormalization-group exponents |
| −D_m, 1 < D_m < 3 | mass fractal (aggregate) | benchmark values D_m ≈ 1.8 (diffusion-limited) and ≈ 2.1 (reaction-limited cluster aggregation) |
| −(6 − D_s), 2 < D_s < 3 | surface fractal | slope between −3 and −4 |
| −4 | smooth sharp interface (Porod) | steeper than −4 at high q means a diffuse interface (factor exp(−σ²q²) for a boundary layer of width σ) [heuristic] |
| peak at q* | correlation length ~ 2π/q* | liquid-like order or lamellae; the prefactor depends on geometry |

A single slope over less than about one decade is not a power law; say "apparent exponent over [q₁, q₂]".

## Guinier

I(q) ≈ I(0) exp(−q²R_g²/3) for q R_g ≲ 1.3 (globular objects; use ≲ 1 when unsure). Sphere: R_g² = 3R²/5. Cylinder: R_g² = R²/2 + L²/12.
Anisotropic objects: rods, I(q) q ≈ const · exp(−q²R_c²/2) with R_c² = R²/2 for a solid cylinder; sheets, I(q) q² ≈ const · exp(−q²R_t²) with R_t² = T²/12 for thickness T.

The window must satisfy q R_g ≤ 1.3 for the R_g it returns. Choose it self-consistently, never by a fixed q_max.

```python
import numpy as np

def guinier_fit(q, I, sI, qrg_max=1.3, n_min=6, n_iter=20):
    """Weighted fit of ln I = ln I0 - Rg^2 q^2 / 3 with the window q*Rg <= qrg_max found self-consistently.
    sigma(ln I) = sI/I, valid when I >> sI. Returns Rg, sigma_Rg, I0, window mask."""
    ok = np.flatnonzero((I > 0) & (sI > 0) & (I > 5 * sI))
    mask = np.zeros(q.size, bool)
    mask[ok[:n_min + 4]] = True                       # start from the lowest-q points
    Rg = np.nan
    for _ in range(n_iter):
        if mask.sum() < n_min:
            return np.nan, np.nan, np.nan, mask
        x, y, w = q[mask] ** 2, np.log(I[mask]), (I[mask] / sI[mask]) ** 2
        A = np.column_stack([x, np.ones_like(x)])
        cov = np.linalg.inv(A.T @ (w[:, None] * A))
        slope, icpt = cov @ (A.T @ (w * y))
        if slope >= 0:
            return np.nan, np.nan, np.nan, mask
        Rg_new = np.sqrt(-3 * slope)
        new = np.zeros(q.size, bool)
        new[ok] = q[ok] * Rg_new <= qrg_max
        if np.array_equal(new, mask) or abs(Rg_new - Rg) < 1e-6 * Rg_new:
            Rg = Rg_new
            break
        mask, Rg = new, Rg_new
    sRg = 3 * np.sqrt(cov[0, 0]) / (2 * Rg)
    return Rg, sRg, np.exp(icpt), mask

rng = np.random.default_rng(2)
R = 40.0
q = np.linspace(0.004, 0.2, 200)
x = q * R
P = (3 * (np.sin(x) - x * np.cos(x)) / x**3) ** 2     # sphere form factor
N = rng.poisson(4000 * P + 0.5).astype(float)
Rg, sRg, I0, m = guinier_fit(q, N, np.sqrt(np.maximum(N, 1)))
print(f"Rg = {Rg:.2f} +- {sRg:.2f} (true {np.sqrt(0.6) * R:.2f}), q*Rg max {q[m].max() * Rg:.2f}")
assert abs(Rg - np.sqrt(0.6) * R) < 4 * sRg
```

Checks: a curved Guinier plot at the lowest q means aggregates or interparticle interference (attractive: upturn; repulsive: downturn); report I(0) only if the plateau is reached. The weighting ln I with σ = σ_I/I is accurate only when I ≫ σ_I.

## Porod and invariants

- Sharp two-phase interface: I(q) → K_P q⁻⁴ + B with K_P = 2π Δρ² S/V (established). Subtract the flat background B first; plot I q⁴ versus q and look for a plateau.
- Invariant (isotropic, any structure; established): Q = ∫₀^∞ q² I(q) dq = 2π² ⟨(δρ)²⟩, the mean-square scattering-length-density fluctuation. For two phases with sharp interfaces ⟨(δρ)²⟩ = Δρ² φ(1−φ). Compute with consistent units, extrapolate to q → 0 (Guinier or constant) and to q → ∞ (K_P/q_max for the Porod tail), and report the fraction of Q inside the measured range.
- Specific surface without the contrast: S/V = π φ(1−φ) K_P/Q (follows from the two relations above; needs φ).
- Tracking Q over a series (absolute scale, same illuminated volume) follows phase fraction or contrast changes; tracking K_P follows interface area.

## Form factor versus structure factor

For particles with number density n, volume V_p and contrast Δρ: I(q) = n V_p² Δρ² P(q) S(q) + B, with P(0) = 1 and S → 1 at large q (established for monodisperse spheres; for polydisperse or anisotropic particles the decoupling approximation replaces S by an effective S_eff and is approximate [heuristic]).

- Sphere: P(q) = [3(sin x − x cos x)/x³]², x = qR, first minimum at x ≈ 4.49. A size polydispersity of roughly 10–15% (σ_R/R) smears the minima [heuristic].
- Gaussian chain (Debye): P(q) = 2(e^(−u) − 1 + u)/u², u = q²R_g². Large u gives q⁻², the Kratky plateau.
- Hard-sphere interactions: Percus-Yevick S(q) with volume fraction as the fit parameter; S(q → 0) = n k_B T κ_T.
- Separate P and S by measuring a dilute reference at the same conditions and forming S_eff = [I_conc/φ_conc]/[I_dil/φ_dil], concentration-normalized. Without a dilute reference (networks, filled composites), fit a model for both with P constrained by an independent size measurement, and expect degeneracy between S(q) and polydispersity.
- Peak position q* of S(q): characteristic spacing ≈ 2π/q*; absolute scale and peak height tell packing and order. Report the spacing definition you use.

## Polymer solutions, gels and networks

- Ornstein-Zernike: I(q) = I(0)/(1 + q²ξ²) for thermal concentration fluctuations in semi-dilute solutions and gels (established); ξ is a correlation length of the order of the mesh or blob.
- Gels usually show extra low-q scattering from frozen (static) inhomogeneities. Common decompositions: Lorentzian plus squared-Lorentzian or a power law; Debye-Bueche I(q) = I(0)/(1 + q²a²)² for a random two-phase medium with exponential correlation exp(−r/a) (established), with a Porod q⁻⁴ tail. The split into thermal and static parts is model-dependent; temperature or swelling series help to separate them (the thermal part changes, the frozen part does not) [heuristic].
- Beaucage unified form for hierarchical structure: I(q) = G exp(−q²R_g²/3) + B {[erf(q R_g/√6)]³/q}^p, one term per level; p ≈ 4 sharp surface, 5/3 swollen coil, D_m for a mass fractal (empirical, not mechanistic; established as a descriptive fit).
- Affine test under uniaxial stretch λ for an incompressible network: lengths along the stretch scale by λ and across it by λ^(−1/2), so characteristic q shifts as q_∥ → q_∥/λ and q_⊥ → q_⊥ λ^(1/2). Measured shifts that deviate from this indicate non-affine rearrangement. Low-q intensity enhancement along the stretch (butterfly patterns) is reported for inhomogeneous networks; interpretation is model-dependent [heuristic].
- Chain-scale information (R_g, chain extension) in a network requires contrast variation (isotopic labelling with neutrons) or a labelled probe; with X-rays on a uniform network the mesh signal is weak.

## Nanoparticle-filled networks

- Hierarchy: primary particle (radius R_p: Guinier knee, form-factor oscillations if narrow, Porod −4 beyond), aggregate (mass fractal between 1/R_agg and 1/R_p, slope −D_m), agglomerates beyond the window (appear as a rising low-q slope near −4).
- Filler dominates the signal when its electron density differs strongly from the matrix; the matrix mesh scale hides below it. Subtract a filler-only or matrix-only reference scaled by volume fraction only if that reference is measured under the same conditions [heuristic].
- A bound-polymer shell appears as a core-shell form factor; it is degenerate with polydispersity and contrast, so fit it only with independent constraints.
- Dispersed filler at high φ: S(q) peak near q* ≈ 2π/d_nn, d_nn the center-to-center spacing; a low-q upturn means clustering.
- Under strain or shear: track q* and peak width (spacing and order), low-q slope (clustering), anisotropy ratio (azimuthal sectors), and Q (to separate rearrangement from changes in contrast or illuminated volume).
- Debye scattering from computed particle positions, I(q) = Σ_ij f_i f_j sin(q r_ij)/(q r_ij), links a simulated filler configuration to a measured curve (established; O(N²) cost).

## Associative and dynamic-bond networks (static signatures)

- Aggregates of stickers (ionic, metal-ligand, hydrogen-bonded domains) give a broad correlation peak or shoulder at intermediate q. Its position, intensity and width follow the association equilibrium (temperature, strain, stimulus history). Model fits (hard-sphere-like S(q), core-shell) are common and model-dependent [heuristic].
- Crystalline sticker or chain domains give WAXS peaks; strain-induced crystallization appears as new arcs growing with stretch.
- Exchange chemistry that keeps the structure fixed leaves I(q) unchanged while the dynamics change: use XPCS ([xpcs-analysis.md](xpcs-analysis.md)) and rheology, not SAXS alone.
- Early-stage spinodal decomposition: I(q,t) ∝ exp[2R(q)t] at fixed q_max (Cahn-Hilliard linear regime, established for early times only); later q_max shifts to lower q.

## What a q-range can and cannot resolve

- Real-space window ≈ 2π/q_max to π/q_min (heuristic). Size, spacing or domain larger than π/q_min does not produce a Guinier knee; it shows as a q⁻⁴-like or rising low-q tail, and fitting a knee reports a spurious size.
- Guinier needs several points with q R_g ≤ 1 (here: n ≥ 6 in the window). With q_min R_g > 1 only a power-law is available.
- Shape needs q up to several times 1/R (multiple form-factor oscillations); with q_max R < 3 shape and polydispersity are not separable [heuristic].
- Size distribution from one curve is ill-posed (many distributions fit); regularized indirect transforms need priors; prefer a few-parameter physical model and a residual check.
- Few large objects and many small ones can give the same shape: absolute scale (I(0) ∝ n V²) is what breaks the tie.
- Atomic correlations are WAXS (q ≳ 0.5 Å⁻¹); the intermediate range 0.3–0.8 Å⁻¹ needs overlapping SAXS and WAXS.
- Zero contrast hides a component; weak contrast needs long exposures, which limits time resolution and raises dose.
- Time resolution is set by flux: the exposure for a given σ/I is fixed by counts, so fast kinetics trade away q-resolution (binning) or precision.

## Diagnostics

- Residuals normalized by σ: look for runs of one sign (systematic misfit) and compare reduced χ² with 1; a run test is more sensitive than χ² when the misfit is smooth.
- Kratky plot q²I versus q: plateau for Gaussian chains, bell shape for compact objects, rising for extended or partially unfolded objects.
- Porod plot I q⁴ versus q: plateau means a sharp interface.
- Invariant consistency: Q from the same sample before and after a reversible step.
- Duplicate curves at the same stimulus state: χ² between them near 1 per q-bin means the difference you attribute to history is not noise ([insitu-series.md](insitu-series.md)).
- Conversion: 1 Å⁻¹ = 10 nm⁻¹; label axes with units; state whether q-ranges quoted are in Å⁻¹ or nm⁻¹.
