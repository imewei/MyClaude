---
name: gisaxs-dwba-fitting
disable-model-invocation: true
description: "Models and fits grazing-incidence small-angle X-ray scattering (GISAXS) from nanoparticle, block-copolymer and nanocomposite films with the distorted-wave Born approximation (DWBA): Born versus DWBA by incidence angle against the critical angle, geometry and q components, Yoneda band, penetration depth, the four DWBA terms, form factor times structure factor, roughness and layers, footprint and resolution, Poisson-weighted fits, BornAgain. Use for \"fit my GISAXS\", \"DWBA\", \"Yoneda peak\", \"critical angle of the film\", \"BornAgain model\". Reduction and generic I(q) models go to correlation-experimental-data; identifiability checks to parameter-identifiability."
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# GISAXS and DWBA Fitting

Workflow for modelling and fitting grazing-incidence scattering from thin films: decide whether Born is enough, fix geometry and optical constants, choose the form-factor and structure-factor treatment, fit with the right noise model, and check what the fit determines. Detector-to-I(q) reduction and generic scattering models are not repeated here.

## Expert Agent

- **`statistical-physicist`** — scattering cross sections, structure factors, correlation analysis.
- **`jax-pro`** — differentiable model code and fit drivers in JAX.

## Scope Boundary

Covered: GISAXS from supported or embedded nanoparticles, ordered films and rough films, in the DWBA. Not covered: calibration, masks, azimuthal integration, absolute scale, WAXS ([saxs-waxs-gisaxs-reduction](../correlation-experimental-data/references/saxs-waxs-gisaxs-reduction.md)); Guinier, Porod and generic form and structure factors ([scattering-models-diagnostics](../correlation-experimental-data/references/scattering-models-diagnostics.md)); frame series ([insitu-series](../correlation-experimental-data/references/insitu-series.md)); weighted-fit mechanics ([relaxation-fits](../jax-optimization-pro/references/relaxation-fits.md)); XPCS dynamics. Whether the parameters are determined: [parameter-identifiability](../parameter-identifiability/SKILL.md).

## Born or DWBA

Computed for one vacuum/polystyrene interface at 12 keV, no absorption, α = f·α_c (|r|, R = |r|²: amplitude and weight of a reflected term; |t|²: transmission factor of the direct term for scatterers inside the medium):

| f = α/α_c | 2 | 3 | 5 | 10 |
|---|---|---|---|---|
| \|r\| | 0.072 | 0.029 | 0.010 | 0.0025 |
| R | 5.2e-3 | 8.7e-4 | 1.0e-4 | 6.3e-6 |
| \|t\|² per angle | 1.15 | 1.06 | 1.02 | 1.005 |

Islands in vacuum: the direct term has weight 1 and the corrections are the reflected terms (relative amplitude |r_i|, |r_f|; unbounded relative error near zeros of the direct form factor). Scatterers inside a medium: the direct term also carries t_i t_f (|t_i t_f|² = 1.12 at α_i = α_f = 3 α_c, 1.04 at 5 α_c). Heuristic: Born with refracted q_z is a first approximation from 3 α_c and good to a few percent from 5 α_c in both angles, away from form-factor zeros. A detector image always includes α_f from 0 through the Yoneda band and α_i is usually 1 to 3 α_c, so a full 2D fit needs DWBA. A single layer without a reflecting interface is Born. Calibrate α_i: |t_i|² changes by a factor 1.6 between 0.9 and 1.1 α_c.

## Geometry (conventions used here)

z up, x along the beam, k = 2π/λ, α_f from the surface, 2θ_f in plane:

```text
q_x = k (cos 2θ_f cos α_f − cos α_i),  q_y = k sin 2θ_f cos α_f,  q_z = k (sin α_i + sin α_f)
```

Direct beam at α_f = −α_i, specular spot at α_f = α_i (q_z = 2k sin α_i, dz = L tan 2α_i above the direct beam). q_x, q_y are conserved across flat interfaces; only q_z is refracted. Pixel mapping and inverse: `scripts/gisaxs_dwba_core.py`.

## Critical angle, Yoneda band, depth

n = 1 − δ + iβ, δ = λ²ρ/(2π), ρ = r_e ρ_e. Define **sin²α_c = 2δ**; then q_c = 2k sin α_c = 4√(πρ), α_c ∝ λ. Computed at 12 keV: polystyrene 0.103°, silicon 0.148°. In a medium, k_z = k√(sin²α − sin²α_c + 2iβ), Im k_z ≥ 0; r = (k₀ − k_z)/(k₀ + k_z), t = 1 + r (field amplitudes).

- **Yoneda band:** at α_f = α_c of the layer that holds the scatterers, where |t_f|² peaks (|t|² = 4 at β = 0), independent of α_i; one band per critical angle (film, substrate). For particles a few nm tall the four terms interfere and the measured maximum can sit up to about 13% below α_c; the shift depends on height and α_i and is not monotonic. Columns on a substrate with α_c = 0.181°, α_i = 0.35°, average materials off, peak at 0.994, 0.873 and 0.969 α_c for heights 0.3, 6 and 20 nm (computed; the 6 nm case reproduced with BornAgain 25.1.0; with its default, average materials on, the 6 nm maximum is at about 0.9 α_c, depending on coverage). Read α_c from reflectivity.
- **Depth** (intensity 1/e) Λ = 1/(2 Im k_z): below α_c, Λ = 1/(q_c √(1 − sin²α/sin²α_c)), so 1/q_c = 4.6 nm in polystyrene for α ≪ α_c; 260 nm at α_c (β = 10⁻⁹ assumed, Λ = 1/(2k√β)); sin α/μ far above it. The jump between 0.5 and 1 α_c is 49× at β = 10⁻⁹ and scales as β^(−1/2) (22× at 5·10⁻⁹).

## The four DWBA terms

For islands in vacuum on a substrate, with F(q) = ∫ Δρ e^{−i q·r} d³r and r_i = r(α_i), r_f = r(α_f):

```text
A = F(q∥, k_zf + k_zi) + r_i F(q∥, k_zf − k_zi) + r_f F(q∥, k_zi − k_zf) + r_i r_f F(q∥, −k_zf − k_zi)
```

| Term | Weight | Matters when |
|---|---|---|
| direct | 1 | always; alone for α_i, α_f ≫ α_c |
| reflected-scattered | r_i | α_i ≲ 3 α_c; q_z → 0 at α_f = α_i |
| scattered-reflected | r_f | α_f ≲ 3 α_c: Yoneda band and horizon |
| reflected-scattered-reflected | r_i r_f | both angles small |

They add as amplitudes. For a point scatterer at the interface the sum is t_i t_f; for height h the cross terms oscillate along α_f with period ≈ λ/(2h). Particles buried in a film use the in-film k_z and the stack amplitudes (Parratt); islands on a film use the stack r. Pick the case that matches where the particles are. Details and signs: [dwba-theory](references/dwba-theory.md).

## Form factor and structure factor

| Approximation | Intensity | Fails when |
|---|---|---|
| decoupling (DA) | ⟨\|F\|²⟩ + \|⟨F⟩\|²(S − 1) | size correlates with position: dense packing with large dispersity, size segregation |
| local monodisperse (LMA) | Σ_a p_a \|F_a\|² S_a (common S: ⟨\|F\|²⟩ S) | sizes mix randomly within the correlation length |
| size-spacing (SSCA) | chain with ⟨d_n⟩ = D + κ(R_(n−1) + R_n − 2⟨R⟩) | spacing not tied to size |

With large dispersity run all three and report the spread as structural uncertainty. Peak width mixes domain size, disorder and resolution.

## Layers, roughness, instrument

- Film on substrate: two critical angles; Kiessig period 2π/d fixes the thickness. A filled layer has the volume-averaged SLD; BornAgain averages matrix and particles by default since release 24.
- Roughness: r → r e^{−2k_z0 k_z1 σ²} (Névot-Croce); roughness also scatters diffusely into the Yoneda band.
- Footprint h_b/sin α_i; divergence acts through |t_i|² near α_c; mask gaps, beamstop, direct and specular spots with a boolean mask on the residuals; scale and background are nuisance parameters.

## Fit protocol

1. Calibrate geometry and α_i = ½ arctan(Δz/L) from the direct and specular spots.
2. Fix δ, β and film thickness independently.
3. Fit the lateral structure on the Yoneda cut, then the vertical structure on a vertical cut, then refine all in 2D.
4. Use the Poisson deviance (or iteratively reweighted 1/μ weights, never 1/N), fit ln-parameters, mask with a boolean array, evaluate the model at the data pixels.
5. Residual map, Jacobian condition number, profiles; see [parameter-identifiability](../parameter-identifiability/SKILL.md).

## Short runnable check

```python
# run from scripts/ (or set PYTHONPATH=scripts)
import numpy as np
from gisaxs_dwba_core import R_E, alpha_c, delta_of, fresnel, wavelength

wl = wavelength(12.0)                    # Angstrom
sld = 0.340 * R_E                        # polystyrene, electron density 0.340 per cubic Angstrom
ac = alpha_c(sld, wl)                    # sin^2 alpha_c = 2 delta
r, t = fresnel(ac * np.array([0.5, 1.0, 3.0]), delta_of(sld, wl), 1e-9, wl)
print(np.degrees(ac), np.abs(r) ** 2, np.abs(t) ** 2)
```

The full run, with every limit asserted (q_c, total reflection, |t|² = 4, flux conservation, depth limits, Kiessig period, round trips, Poisson bias): `python3 -B scripts/gisaxs_dwba_core.py`.

## Established, heuristic, open

- **Established:** geometry; α_c and Fresnel limits; four-term structure; Parratt and Névot-Croce; DA formula; Poisson statistics.
- **Heuristic:** 3 α_c and 5 α_c Born thresholds; DA, LMA, SSCA validity in dispersity; variance floor of 3 to 10%.
- **Open:** reference medium of concentrated nanocomposites; graded interfaces and swelling gradients; identifiability of core-shell contrast.

## Pitfalls

- Reading α_c from the Yoneda maximum of a particle film (it moves by up to 13% for a 6 nm column); trusting an uncalibrated α_i.
- Weights 1/N or ln residuals at low counts (bias low); rebinning counts onto the model grid.
- Applying the refracted q_z, k[√(sin²α_i − sin²α_c) + √(sin²α_f − sin²α_c)] (absorption neglected, both angles above α_c, scatterers embedded in the layer), to islands on the surface, which keep k(sin α_i + sin α_f) with the reflected terms; the difference is 3.6% in q_z at α_i = 0.3°, α_f = 0.5° in polystyrene.
- Code from before BornAgain 24 does not run on 25; conventions for the sign of iβ and of the Fourier phase differ between codes.

## Further reading in this skill

- [dwba-theory](references/dwba-theory.md): conventions, optics tables, four-term derivation and its two cases, layers and roughness, DA, LMA, SSCA, instrument effects. Open before writing or reviewing a model.
- [fitting-gisaxs](references/fitting-gisaxs.md): cuts against 2D, noise model, correlations, staged order, BornAgain names, one verified fit, what to report. Open before running a fit.
- `scripts/gisaxs_dwba_core.py`: asserted numpy core (geometry, Fresnel, Parratt, four-term island amplitude, Poisson bias).

## Delegation

Hub: `science-suite:science-hub`. Transmission-geometry reduction and static I(q) fits: [saxs-waxs-reduction](../saxs-waxs-reduction/SKILL.md). In situ series and XPCS: [correlation-experimental-data](../correlation-experimental-data/SKILL.md). Aging and memory read-outs from series: [physical-learning-systems](../physical-learning-systems/SKILL.md).
