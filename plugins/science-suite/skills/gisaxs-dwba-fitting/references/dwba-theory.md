# GISAXS and DWBA: conventions, optics, the four terms, structure factors, instrument

Theory behind the decisions in [SKILL.md](../SKILL.md). Fitting practice and BornAgain: [fitting-gisaxs.md](fitting-gisaxs.md). Detector reduction, calibrants and absolute scale: [saxs-waxs-gisaxs-reduction](../../correlation-experimental-data/references/saxs-waxs-gisaxs-reduction.md). Generic form and structure factors: [scattering-models-diagnostics](../../correlation-experimental-data/references/scattering-models-diagnostics.md).

Labels: **established**, **heuristic**, **[verify]**, **computed** (printed and asserted by `scripts/gisaxs_dwba_core.py`, numpy only, 12 keV unless stated).

## Contents
- Geometry and conventions
- Optical constants, critical angle, penetration depth
- Born or DWBA: numbers
- The four DWBA terms
- Layers, roughness and the effective medium
- Form factor and structure factor: DA, LMA, SSCA
- Instrument effects
- Conventions that differ between codes
- Established, heuristic, open

## Geometry and conventions

Frame: z up from the sample surface, x along the beam projection, y across. k = 2π/λ, α_i incidence angle to the surface, α_f exit angle from the surface, 2θ_f in-plane exit angle.

    k_i = k (cos α_i, 0, −sin α_i),   k_f = k (cos 2θ_f cos α_f, sin 2θ_f cos α_f, sin α_f)
    q = k_f − k_i:  q_x = k (cos 2θ_f cos α_f − cos α_i),  q_y = k sin 2θ_f cos α_f,  q_z = k (sin α_i + sin α_f)

Established: the direct beam sits at α_f = −α_i, the specular beam at α_f = α_i and 2θ_f = 0 (q_x = q_y = 0, q_z = 2k sin α_i). Elastic scattering closes the system: |q|² = 2k² (1 − cos α_i cos α_f cos 2θ_f + sin α_i sin α_f), so q_x follows from (q_y, q_z, α_i). Lateral translation invariance of the flat interfaces conserves (q_x, q_y) across them: refraction changes only q_z.

Flat detector normal to the direct beam, origin at the direct-beam spot, dx along +y, dz up, distance L, R = √(L² + dx² + dz²):

    sin α_f = (dz cos α_i − L sin α_i)/R,   tan 2θ_f = dx / (L cos α_i + dz sin α_i)

Derived here and equal to the mapping in the reduction reference. The inverse (angles to pixel) is `angles_to_pixel` in the script. The specular spot lies at dz = L tan 2α_i above the direct beam, so α_i = ½ arctan(Δz/L) is measured from the two spots (computed). A tilted detector needs the full geometry.

A DWBA code computes on an angular grid (BornAgain: α_f and φ_f bins). Compare model and data by evaluating the model at the data pixels through `pixel_to_angles`, not by rebinning the counts (rebinning destroys the Poisson statistics). The sign of BornAgain's azimuth φ_f against 2θ_f here is `[verify]` on your detector; test with an asymmetric pattern.

## Optical constants, critical angle, penetration depth

n = 1 − δ + iβ, β ≥ 0 (absorbing). X-rays: δ = λ² ρ / (2π) with ρ = r_e ρ_e the X-ray scattering-length density (Å⁻²), r_e = 2.8179·10⁻⁵ Å, ρ_e the electron density; β = λ μ / (4π) with μ the linear attenuation coefficient. Unit conversion: 10⁻⁶ Å⁻² = 10⁻⁴ nm⁻².

Convention used throughout: **sin²α_c = 2δ** (from n² = 1 − 2δ + 2iβ, error O(δ²) ≈ 10⁻¹¹). Then α_c = λ √(ρ/π), α_c ∝ λ, and q_c = 2k sin α_c = 4 √(π ρ) exactly and independent of λ. In a medium the vertical wavenumber is

    k_z = k √(sin²α − sin²α_c + 2iβ),  Im k_z ≥ 0     (α the angle in vacuum)

Computed (electron density from 1.05 g/cm³ polystyrene C₈H₈, 2.33 g/cm³ silicon):

| Material | ρ_e (Å⁻³) | ρ (10⁻⁶ Å⁻²) | δ | α_c | q_c (Å⁻¹) | 1/q_c |
|---|---|---|---|---|---|---|
| polystyrene | 0.340 | 9.58 | 1.63·10⁻⁶ | 0.103° | 0.0219 | 4.6 nm |
| silicon | 0.699 | 19.7 | 3.35·10⁻⁶ | 0.148° | 0.0315 | 3.2 nm |

Fresnel amplitudes at a vacuum/medium interface (scalar, s-polarisation; the p correction is O(δ)): r = (k₀ − k_z)/(k₀ + k_z), t = 2k₀/(k₀ + k_z) = 1 + r, with k₀ = k sin α. These are **field amplitudes at the interface**; the transmitted energy flux is Re(k_z)/k₀ · |t|². Computed limits: |r| = 1 below α_c at β = 0 (R < 1 with absorption), |t|² = 4 at α = α_c, R + (Re k_z/k₀)|t|² = 1 above α_c, |t|² → 1 and R → (α_c/2α)⁴ for α ≫ α_c.

**Yoneda band.** Scattering from objects at the interface is multiplied by |t_f|², which peaks at α_f = α_c (|t|² = 4 at β = 0, 3.95 at β = 10⁻⁹ in polystyrene, maximum at 0.998 α_c). The band sits at fixed α_f = α_c of the layer that holds the scatterers, independent of α_i; a film on a substrate gives two bands (film and substrate). Its q_z = k (sin α_i + sin α_c) does move with α_i. For a bare film or scatterers much smaller than 1/k_z the band position checks the detector geometry and δ. **Caution, computed:** for particles a few nm tall the four terms interfere (below) and the measured maximum can sit up to about 13% below α_c. The shift depends on height and on α_i and is not monotonic in height. Columns on a substrate with α_c = 0.181° (δ = 5·10⁻⁶ at 12 keV), average materials off, α_f of the maximum over α_c:

| column height | 0.3 nm | 6 nm | 20 nm |
|---|---|---|---|
| α_i = 0.25° | 0.994 | 0.881 | 0.995 |
| α_i = 0.35° | 0.994 | 0.873 | 0.969 |

BornAgain 25.1.0 (cylinders of radius 4 nm and height 6 nm, average materials off, α_i = 0.35°) puts the maximum at 0.1582° against 0.1581° from the script, equal within one detector bin (0.0013°); with BornAgain's default, average materials on, the maximum moves to 0.1644° (0.91 α_c) at 10⁻³ particles per nm², because the layer's averaged material changes with coverage, so state the setting. With the small-scatterer limit (R = H = 1 nm) BornAgain gives 0.1794°, 1% below α_c. Read α_c from reflectivity or from a small-scatterer limit, not from the Yoneda maximum of a particle film.

**Penetration depth** (1/e of the field **intensity**) Λ = 1/(2 Im k_z) (a field-amplitude definition is 2× larger). Established limits: below α_c, β → 0: Λ = 1/(q_c √(1 − sin²α / sin²α_c)), which is 1/q_c for α ≪ α_c (asserted at 0.5 α_c); α ≫ α_c: Λ = sin α / μ with μ = 4πβ/λ. Computed for polystyrene with β = 10⁻⁹ (assumed, hydrocarbon order of magnitude at 12 keV, `[verify]` against tabulated attenuation):

| α/α_c | 0.001 | 0.5 | 1 | 2 | 5 | 30 |
|---|---|---|---|---|---|---|
| Λ (nm) | 4.6 | 5.3 | 260 | 2.6·10⁴ | 7.3·10⁴ | 4.4·10⁵ |

The evanescent regime ends abruptly: Λ rises by a factor of 49 between 0.5 α_c and α_c at β = 10⁻⁹, and at α_c the 1/e depth (260 nm here) already exceeds a 100 nm film. At α = α_c, Λ = 1/(2k√β), so the jump scales as β^(−1/2): 22× at β = 5·10⁻⁹ (computed). It is large only for a weakly absorbing film. A surface-sensitive depth profile therefore needs α_i below α_c and a known α_c.

## Born or DWBA: numbers

Computed for one vacuum/polystyrene interface, β = 0, at α = f α_c (|r| and R = |r|²: amplitude and weight of a reflected term; |t|²: transmission factor of the direct term for scatterers inside the medium):

| f = α/α_c | 2 | 3 | 5 | 10 |
|---|---|---|---|---|
| \|r\| | 0.072 | 0.029 | 0.010 | 0.0025 |
| R | 5.2·10⁻³ | 8.7·10⁻⁴ | 1.0·10⁻⁴ | 6.3·10⁻⁶ |
| \|t\|² per angle | 1.15 | 1.06 | 1.02 | 1.005 |

Two geometries, two readings. **Islands in vacuum on a substrate:** the direct term has weight 1 and the DWBA corrections are the reflected terms of relative amplitude |r_i|, |r_f|, about 3% each at 3 α_c and 1% at 5 α_c; the relative change of intensity is unbounded near zeros of the direct form factor, so any single percentage is a typical value, not a bound. **Scatterers inside a medium:** the direct term also carries t_i t_f, with |t_i t_f|² = 1.12 for α_i = α_f = 3 α_c and 1.04 at 5 α_c (computed), plus the reflected terms. Heuristic: 3 α_c in both angles is the earliest point where Born with refracted q_z is a first approximation, 5 α_c where it is good to a few percent away from form-factor zeros. Every detector image runs from α_f = 0 through the Yoneda band, and α_i is normally chosen between 1 and 3 α_c, so a full 2D fit always needs DWBA. Born is adequate for a cut taken far above α_c in both angles, or a single-layer sample with no reflecting interface (BornAgain applies DWBA automatically whenever the sample has more than one layer, and Born otherwise).

Sensitivity to α_i: |t_i|² = 3.24 at 0.9 α_c and 1.99 at 1.1 α_c (computed), a factor 1.6. A 0.01° error in α_i at α_c = 0.1° is a 10% error near this steep edge: calibrate α_i from the direct and specular spots and carry its uncertainty.

**Refracted q_z for the direct term.** For scatterers embedded in a layer of critical angle α_c with α_i and α_f both above α_c, q_z = k [√(sin²α_i − sin²α_c) + √(sin²α_f − sin²α_c)] (absorption neglected), that is Re k_zi + Re k_zf with in-layer k_z. At α_i = 0.3°, α_f = 0.5° in polystyrene the vacuum value 0.0849 Å⁻¹ becomes 0.0818 Å⁻¹ (3.6% lower, computed and asserted); a vertical spacing read from vacuum q_z would be 3.6% too small. The lateral q_y needs no correction. This formula applies only to scatterers inside the layer; islands on the surface keep q_z = k (sin α_i + sin α_f) together with the reflected terms.

## The four DWBA terms

Unperturbed system: flat interfaces. The field in the layer that holds the scatterers is a down-going wave plus an up-going wave, e^{−i k_z z} + r e^{+i k_z z} (z up from the interface below that layer); by reciprocity the final state has the same structure. First-order perturbation by the particles gives, with F(q) = ∫ Δρ(r) e^{−i q·r} d³r (q = k_f − k_i) and z up, for **islands in vacuum on a substrate**:

    A = F(q∥, k_zf + k_zi) + r_i F(q∥, k_zf − k_zi) + r_f F(q∥, k_zi − k_zf) + r_i r_f F(q∥, −k_zf − k_zi)

with r_i = r(α_i), r_f = r(α_f) the reflection amplitudes of the substrate (or of the whole stack, `parratt_r`) and vacuum k_z = k sin α. The height of a particle above the interface lives in F as the phase e^{−i q_z h}.

| Term | Path | Amplitude | q_z | Matters when |
|---|---|---|---|---|
| direct | scattered | 1 | k_zf + k_zi | always; the only one once α_i, α_f ≫ α_c |
| reflected-scattered | reflected, then scattered | r_i | k_zf − k_zi | α_i ≲ 3 α_c; q_z → 0 at α_f = α_i, where \|F\| is largest (derived from the q_z values), so it feeds intensity near the specular rod |
| scattered-reflected | scattered, then reflected | r_f | k_zi − k_zf | α_f ≲ 3 α_c: the Yoneda band and the horizon |
| reflected-scattered-reflected | reflected, scattered, reflected | r_i r_f | −(k_zf + k_zi) | both angles small |

The signs of q_z and the phase convention of F are linked: with F defined as above, the script's `island_amplitude` reproduces the BornAgain 25.1.0 Yoneda position of a 6 nm column within one detector bin; the opposite sign of the F phase gives no shift at all. The four terms add coherently for one particle, so the pattern is not the sum of four intensities. Consequences:

- **Point scatterer at the interface** (F independent of q_z, h = 0): the sum is (1 + r_i)(1 + r_f) = t_i t_f, so the Yoneda enhancement is |t_f|² of the interface (asserted).
- **Standing-wave fringes.** For a scatterer at height h, the cross term between direct and scattered-reflected carries the phase 2 k_zf h, so the intensity oscillates along α_f with period ≈ λ/(2h) far above α_c (derived from the phase; 0.99° for h = 3 nm at 12 keV).
- **Particles buried in a film** (index n_L, on a substrate): the layer holds down- and up-going waves whose amplitudes come from the Parratt recursion over the whole stack, k_z is the in-film value, and the same four-term pattern applies with those amplitudes. The pattern then shows the film and substrate Yoneda bands and thickness fringes. IsGISAXS documents separate cases (islands on a substrate or layer, inclusions in a substrate or under a layer, holes, particles encapsulated in a layer; manual section 2.4). Choose the case that matches where the particles are, including their burial depth.
- The in-plane structure factor is the same in all four terms because q∥ is conserved.

## Layers, roughness and the effective medium

- **Stack.** Parratt recursion, `parratt_r`: with r_j,j+1 the Fresnel amplitude between layers, X_j = (r_j,j+1 + X_j+1 e^{2i k_z,j+1 d_j+1}) / (1 + r_j,j+1 X_j+1 e^{2i k_z,j+1 d_j+1}), X = 0 in the substrate. Established (Parratt 1954). Kiessig fringes in R q_z⁴ are spaced 2π/d in q_z (computed: 15 minima against 14.3 expected for 50 nm of polystyrene on silicon over q_z = 0.12 to 0.30 Å⁻¹). The fringe period gives the film thickness independently of the particle model, so fix d from it.
- **Roughness of a flat interface**, rms σ: r → r e^{−2 k_z0 k_z1 σ²} (Névot and Croce, 1980), t → t e^{(k_z0 − k_z1)² σ²/2}; reflectivity falls as e^{−q_z q_z,t σ²}. Established for weak, short-correlated roughness (k_z σ ≲ 1 [heuristic]); the script checks the reflectivity factor. With k_z1 imaginary below α_c the factor has unit modulus.
- **Diffuse scattering from roughness** adds its own Yoneda-band signal (Sinha, Sirota, Garoff and Stanley, 1988): with a self-affine model the parameters are rms σ, Hurst exponent H and lateral correlation length ξ, plus the vertical correlation between interfaces. A horizontal cut at the Yoneda band mixes particle and roughness scattering; fit both, or take the cut where roughness is negligible [heuristic].
- **Effective medium of a composite layer.** The SLD of a non-interacting mixture is the volume average ρ = (1 − φ) ρ_m + φ ρ_p (established), so a filled layer has its own α_c that shifts with filler fraction φ. Which medium is the reference for the particle contrast (matrix or average) is a modelling choice; BornAgain takes the average of matrix and embedded particles by default since release 24 and has `simulation.options().setUseAvgMaterials(False)` to switch it off (docs page "Average materials"). For dilute fillers (φ below a few percent) the two agree; for concentrated nanocomposites test both and report which one you used.

## Form factor and structure factor: DA, LMA, SSCA

Scattering of a plane of particles of classes a (probability p_a, form factor F_a) at lateral positions, in the Born or DWBA form-factor sense (IsGISAXS manual section 2.2; established unless noted):

- **Monodisperse:** I = |F|² S(q∥).
- **Decoupling approximation (DA)**, valid when size and position are uncorrelated (the partial pair correlations do not depend on class): I = ⟨|F|²⟩ − |⟨F⟩|² + |⟨F⟩|² S = ⟨|F|²⟩ [1 + β(q)(S − 1)] with β = |⟨F⟩|²/⟨|F|²⟩ ≤ 1. The first term is diffuse scattering from the size disorder, the second the interference of the average amplitude. Kotlarchyk and Chen (1983).
- **Local monodisperse approximation (LMA):** over a coherence domain all neighbours of a particle have its size, so the intensity is an incoherent sum of monodisperse subsystems, I = Σ_a p_a |F_a|² S_a(q∥); with one common S this is ⟨|F|²⟩ S, which agrees with DA at large q where S → 1 (manual, Eq. 2.16 and 2.17).
- **Size-spacing correlation approximation (SSCA):** a chain of particles in which the mean neighbour distance depends on the two neighbouring sizes, ⟨d_n⟩ = D + κ [R_(n−1) + R_n − 2⟨R⟩] (manual, Eq. 2.18, with κ > 0 the coupling that acts like a hard core between neighbours; κ = 0 gives DA). BornAgain exposes κ as `setKappa`; its approximations example sets κ = 0 for DA and 1 for SSCA.

| Approximation | Assumes | Fails when |
|---|---|---|
| monodisperse | one size | size dispersity above a few percent: minima too deep, peaks too sharp |
| DA | size independent of position | neighbours exclude each other by size (hard cores at high coverage), or sizes segregate [heuristic: dispersity ≳ 15–20% with dense packing] |
| LMA | neighbours share the central particle's size | sizes mix randomly on the scale of the correlation length: peaks too sharp, peak position tied to size |
| SSCA | spacing grows linearly with the two sizes | spacing set by something other than size (ligand shell fixed, templating) or non-chain order [verify range] |

The three can give different parameters from the same data when dispersity is large. Fit the data with each, compare the fitted size, spacing and dispersity, and report the spread as a structural uncertainty next to the statistical one.

In-plane structure factors available for S: isotropic radial paracrystal (one distance D and a width), 2D lattices with a finite-size decay (peak width from domain size), and a hard-disk (excluded-volume) pair correlation, which BornAgain provides as `Dense2D` with the Percus-Yevick closure (release 24.0 notes). Peak width in q∥ has three origins that are not separable from one curve: domain size, paracrystalline disorder (width grows with peak order), and instrument resolution. Ordered films (block copolymer, mesocrystal) put peaks at q∥ = 2π/d with Bragg rods along q_z whose intensity is modulated by the four-term form factor.

## Instrument effects

- **Footprint.** The illuminated length is h_b / sin α_i for a beam of height h_b (a 20 µm beam at α_i = 0.15° covers 7.6 mm, computed). If the sample is shorter than this the intensity scales with sin α_i, an α_i-dependent factor to remove before comparing series at different angles; a curved or tilted sample moves the true α_i along the footprint. BornAgain has `FootprintSquare` and `FootprintGauss` with a beam-to-sample width ratio, attached with `beam.setFootprint(...)`.
- **Resolution.** Beam divergence in α_i acts through |t_i|² near α_c (the factor-1.6 edge above), so a divergence of order 0.1 α_c smears the Yoneda band and the horizon: model it [heuristic]. Wavelength bandwidth shifts α_c and q in proportion (Δα_c/α_c = Δλ/λ, derived): negligible for a crystal monochromator, visible near 1% bandwidth. Detector point-spread and finite pixels blur by a Gaussian; BornAgain: `detector.setResolutionFunction(ba.ResolutionFunction2DGaussian(σ_h, σ_v))` with σ in rad, one blur for all pixels.
- **Masks.** Mask module gaps, dead pixels, the beamstop and its shadow, and the direct and specular beams in the data and apply the same boolean mask to the model residual. Do not set masked pixels to zero. The specular rod and the horizon need an explicit mask or a reflectivity model.
- **Scale and background.** Intensity scale (flux, footprint, number of scatterers, contrast) and a flat background enter linearly in the model; treat them as nuisance parameters. On an absolute scale the scale carries physical information (number density times illuminated volume) only if flux, footprint and thickness are calibrated; otherwise it is degenerate with density and with contrast.
- **Solid angle.** The solid angle of a flat pixel normal to the beam goes as cos³ of the total scattering angle (reduction reference): 0.4% at 3°, negligible for GISAXS, not for GIWAXS.

## Conventions that differ between codes

IsGISAXS uses plane waves exp i(ωt − k·r), F(q) = ∫ exp(+i q·r) f(r) d³r and n = 1 − δ − iβ; this file uses exp(−iωt), F with exp(−i q·r) and n = 1 − δ + iβ. Fitted sizes and spacings do not depend on this; the phase of the four-term sum does. Code names also change across BornAgain major versions: see [fitting-gisaxs.md](fitting-gisaxs.md). State your conventions in the report.

## Established, heuristic, open

- **Established:** geometry and q components; α_c, q_c, Fresnel r and t and their limits; Yoneda enhancement |t_f|²; penetration depth limits; four-term DWBA structure and the interface sum rule; Parratt recursion; Névot-Croce factors; DA formula; Poisson counting.
- **Heuristic:** the 3 α_c and 5 α_c Born thresholds (from the computed table); DA, LMA and SSCA validity ranges in terms of dispersity; the divergence criterion; Sinha-type roughness validity.
- **Open or case-specific:** the reference medium for dense nanocomposites; graded interfaces and swelling gradients in a DWBA (IsGISAXS has a graded-interface case, section 2.4.6, not examined here); vertical correlations of particles in 3D-ordered films; identifiability of core-shell contrast in the DWBA.

References named above, with what was checked on 2026-12-19: Yoneda, Phys. Rev. 131, 2010 (1963); Parratt, Phys. Rev. 95, 359 (1954); Sinha, Sirota, Garoff and Stanley, Phys. Rev. B 38, 2297 (1988); Kotlarchyk and Chen, J. Chem. Phys. 79, 2461 (1983); Renaud, Lazzari and Leroy, Surf. Sci. Rep. 64, 255 (2009) are matched by journal records found through a web search (abstracts and bibliographic data only, no full text read); Lazzari, J. Appl. Cryst. 35, 406 (2002) is listed on gisaxs.com and its manual was read. Névot and Croce, Rev. Phys. Appl. 15, 761 (1980): the title and journal are confirmed, the volume and page `[verify]`. The Vineyard (1982) theory of the Yoneda peak was named by a search result and not read.
