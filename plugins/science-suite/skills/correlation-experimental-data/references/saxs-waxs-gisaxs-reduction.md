# SAXS / WAXS / GISAXS: from detector frames to a model-ready curve

Reduction chain for in situ synchrotron scattering. Main entry point for detector-to-I(q) reduction, anisotropy and static fits: [saxs-waxs-reduction](../../saxs-waxs-reduction/SKILL.md). Models and diagnostics: [scattering-models-diagnostics.md](scattering-models-diagnostics.md). Series and kinetics: [insitu-series.md](insitu-series.md). Containers and chunking of frame stacks: [zarr-cloud-arrays](../../zarr-cloud-arrays/references/detector-frames.md).

Labels: **established**, **heuristic**, **[verify]** (not certain; check against the instrument documentation or a primary source). Code marked "checked" ran with numpy 2.x; code marked "illustrative, not run" needs packages that were not installed when this file was written.

## Contents
- Pipeline
- Geometry and calibration
- Per-pixel corrections
- Azimuthal integration with Poisson errors
- Background, transmission, thickness
- Absolute scale
- Uncertainty rules
- GISAXS
- WAXS
- Pitfalls

## Pipeline

1. Record energy, sample–detector distance, pixel size, exposure, incident-flux monitor and transmission diode readings, and the stimulus log, with time stamps, for every frame.
2. Calibrate geometry with a standard measured in the same configuration; verify with a second standard or a second order.
3. Build a mask (beamstop, module gaps, dead or hot pixels, parasitic scatter) and keep it fixed across a series.
4. Apply per-pixel corrections, integrate to I(q) with errors, normalize by flux and transmission.
5. Subtract background (empty cell, solvent or matrix) with transmission weights.
6. Put the data on absolute scale if the model needs amplitudes (invariants, volume fractions, specific surface).
7. Store raw frames, the reduction parameters and the reduced curves together so every number can be regenerated.

## Geometry and calibration

- λ[Å] = 12.3984 / E[keV] (established). q = (4π/λ) sin θ, with 2θ the scattering angle.
- Flat detector normal to the beam, beam center (row₀, col₀), distance L, pixel size p: r = p·√((row−row₀)² + (col−col₀)²), 2θ = arctan(r/L), q = (4π/λ) sin(arctan(r/L)/2). For small angles q ≈ 2πr/(λL). Tilts and rotations need a full geometry (distance, beam center, three angles); fit them from calibrant rings and reuse the file, as pyFAI-style azimuthal integrators do [verify the geometry convention of your software].
- Calibrants: silver behenate for SAXS, first order d₀₀₁ = 58.380 Å (Huang et al., 1993) so q₁ = 2π/d = 0.1076 Å⁻¹, with higher orders at integer multiples; a certified powder (for example LaB₆ or CeO₂, lattice parameter from its certificate) for WAXS.
- Recalibrate after any motion of detector, flight tube or energy. Check on a second calibrant order or a second standard, and require agreement inside the q-resolution you need.
- Combined SAXS + WAXS detectors: merge on an overlap region after both are on absolute scale; a multiplicative mismatch there means a normalization error, not a sample feature.

## Per-pixel corrections

Combine them into one per-pixel factor c_i = (solid angle)(flat field)(polarization)(flux)(exposure) so the counting error stays simple (next section).

- Dark subtraction applies to integrating detectors; photon-counting detectors need none but need a bad-pixel mask.
- Solid angle of a pixel on a flat detector normal to the beam: ∝ cos³(2θ) (established); negligible at SAXS angles, up to tens of percent in WAXS.
- Flat field: pixel-response map from a uniform source (for example a fluorescence or diffuse standard); keep it fixed.
- Polarization (synchrotron beams are largely linearly polarized in one plane): with polarization degree P_h = (I_h − I_v)/(I_h + I_v) (a horizontal intensity fraction f enters as P_h = 2f − 1; P_h = 0 is unpolarized) and χ the azimuth measured from the horizontal in the detector plane (the convention of pyFAI's `polarization_factor`), P(2θ,χ) = ½[1 + cos²2θ − P_h sin²2θ cos2χ], reducing to 1 − sin²2θ cos²χ for P_h = 1 (check the convention of your own software). Divide the counts by P. Negligible at SAXS angles, important in WAXS.
- Flux: divide by the monitor reading for each frame, not by the nominal exposure time, when the beam current changes.

## Azimuthal integration with Poisson errors

For a photon-counting detector, pixel counts N_i are Poisson with mean c_i I(q). Within a q-bin the estimator I = ΣN_i / Σc_i has variance ΣN_i / (Σc_i)². This is the ratio of sums, not the mean of per-pixel ratios, and it stays valid at very low counts.

```python
import numpy as np

def q_map(shape, beam_center, distance_m, pixel_m, wavelength_A):
    """q (1/Angstrom) and 2theta for a flat detector normal to the beam; beam_center = (row, col)."""
    rows, cols = np.indices(shape)
    r = pixel_m * np.hypot(rows - beam_center[0], cols - beam_center[1])
    two_theta = np.arctan2(r, distance_m)
    return 4 * np.pi / wavelength_A * np.sin(two_theta / 2), two_theta

def integrate(counts, q, corr, mask, edges):
    """Radial average. Returns mean q, I, sigma_I and the raw counts per bin (flag bins with few counts)."""
    good = mask & np.isfinite(q)
    idx = np.digitize(q[good], edges) - 1
    nb = len(edges) - 1
    ok = (idx >= 0) & (idx < nb)
    N = np.bincount(idx[ok], weights=counts[good][ok], minlength=nb)
    c = np.bincount(idx[ok], weights=corr[good][ok], minlength=nb)
    n = np.bincount(idx[ok], minlength=nb)
    qm = np.bincount(idx[ok], weights=q[good][ok], minlength=nb) / np.maximum(n, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return qm, N / c, np.sqrt(N) / c, N

wl = 12.3984 / 12.0                                   # Angstrom at 12 keV
shape = (400, 400)
q, tth = q_map(shape, (200.0, 200.0), 3.0, 75e-6, wl)
rng = np.random.default_rng(0)
solid = np.cos(tth) ** 3
truth = 50.0 / (1 + (q * 40.0) ** 2) + 0.2            # Lorentzian plus background
N = rng.poisson(truth * solid).astype(float)
mask = np.hypot(*(np.indices(shape) - 200.0)) > 8     # beamstop
qm, I, sI, Nb = integrate(N, q, solid, mask, np.linspace(0.004, 0.04, 25))
v = np.isfinite(I)
ref = 50.0 / (1 + (qm * 40.0) ** 2) + 0.2
print("chi2/ndf vs truth:", round(float(np.sum(((I - ref)[v] / sI[v]) ** 2) / v.sum()), 2))
assert 0.5 < np.sum(((I - ref)[v] / sI[v]) ** 2) / v.sum() < 2.0
```

Notes:
- Use the mean q of the pixels in each bin, not the bin center, when the curve is steep.
- Pixel splitting and histogram smoothing correlate neighboring bins, so a fit's covariance is optimistic; bin more coarsely than the resolution if it matters.
- A bin with N = 0 has σ = 0 and breaks 1/σ² weights. Fit counts with a Poisson likelihood or with iteratively reweighted least squares, weights 1/λ from the previous iteration (see [data-analysis](../../data-analysis/references/uncertainty-and-bayesian-fits.md)), or merge bins until N ≳ 20 (heuristic threshold for the Gaussian approximation).
- Integrating detectors have gain g ≠ 1 and read noise: Var = g·counts + read-noise terms. The Poisson formula does not apply; calibrate the variance from repeated identical frames.
- Anisotropic patterns (shear, strain, field): integrate in azimuthal sectors (parallel and perpendicular to the stimulus) and keep the sector definition fixed across a series.

## Background, transmission, thickness

For sample plus container (sc) and empty container (c), with intensities per unit incident flux, transmissions T_sc = T_s·T_c and T_c, and thickness d (cm):

    dΣ/dΩ (sample) = [ I_sc/T_sc − I_c/T_c ] / d

(established; assumes thin samples, scattering from the container attenuated by the sample and vice versa, no multiple scattering). Variance: σ² = (σ_sc/T_sc)²/d² + (σ_c/T_c)²/d². Transmission and thickness errors are common to all q: they move the absolute scale, not the shape, so carry them as one overall-scale uncertainty, not in the per-point σ.

Thickness follows from d = −ln(T_s)/μ with μ the linear attenuation coefficient at the beam energy (tabulated mass attenuation times density). For a dispersion or a solvent-swollen network subtract the solvent or matrix scaled by its volume fraction, (1 − φ) I_solvent for a dilute, incompressible mixture [heuristic]; for concentrated, interacting or compressible systems the subtraction is model-dependent and needs a stated assumption.

```python
import numpy as np

def net_intensity(I_sc, I_c, T_sc, T_c, d_cm, s_sc=0.0, s_c=0.0):
    """dSigma/dOmega in 1/cm from sample+container and empty container (per unit incident flux)."""
    I_net = (I_sc / T_sc - I_c / T_c) / d_cm
    s_net = np.sqrt((s_sc / T_sc) ** 2 + (s_c / T_c) ** 2) / d_cm
    return I_net, s_net

I_net, s_net = net_intensity(np.array([3.0]), np.array([1.0]), 0.5, 0.8, 0.1)
assert np.allclose(I_net, (3.0 / 0.5 - 1.0 / 0.8) / 0.1)
```

Transmission is measured as flux behind the sample divided by flux without it, at the same position, with the same detector (diode or ion chamber). Use one transmission value per frame in a series when the sample absorbs differently over time (swelling, drying, loading).

## Absolute scale

Scale factor K = (dΣ/dΩ)_certified / I_measured,corrected for a certified glassy carbon (NIST SRM 3600) or another secondary standard measured in the same geometry, energy and pipeline, averaged over the certified q-range. Then dΣ/dΩ = K·I (units cm⁻¹ per steradian). Water is a secondary check: forward scattering n k_B T κ_T (Z r_e)² n with n the molecular density gives about 0.0164 cm⁻¹ at 20 °C (computed here from n = 3.337·10²² cm⁻³ at ρ = 0.9982 g cm⁻³, κ_T = 4.59·10⁻¹⁰ Pa⁻¹, Z = 10, r_e = 2.818·10⁻¹³ cm; n = 3.343·10²² cm⁻³ is the 4 °C density, so state the temperature). The commonly quoted measured value is 0.01632 cm⁻¹ at 20 °C (Orthaber, Bergmann and Glatter, 2000).

Absolute scale is needed for the invariant Q = ∫q²I dq, volume fractions, specific surface and for comparing frames taken at different times; relative curves suffice for peak positions and shapes.

## Uncertainty rules

- Per-point σ from counting statistics only; keep systematic scale factors (transmission, thickness, K, flux calibration) as separate nuisance parameters.
- Add variances for subtractions; do not average σ.
- If a smooth, correct model gives reduced χ² well above 1 across independent q-bins, the errors are underestimated or a systematic term (drift, mask, damage) is present; inflate σ by √χ²_red only after checking, and say so.
- Propagate through the integration before binning in time; binning frames sums counts and variances.

## GISAXS

Geometry (established; incidence angle α_i, exit angle α_f out of the surface, in-plane exit angle 2θ_f, k = 2π/λ):

    q_x = k [cos 2θ_f cos α_f − cos α_i]
    q_y = k sin 2θ_f cos α_f
    q_z = k [sin α_i + sin α_f]

Specular reflection (α_f = α_i, 2θ_f = 0) gives q_x = q_y = 0 and q_z = 2k sin α_i (checked numerically).

Pixel mapping (derived; checked numerically: the exit vector has unit length, and the specular geometry gives q_x = q_y = 0 and q_z = 2k sin α_i). For a flat detector normal to the direct beam, origin at the direct-beam position, horizontal offset dx, vertical offset dz (up positive), distance L, R = √(L² + dx² + dz²), and the sample surface tilted by α_i about the horizontal axis:

    sin α_f = (dz cos α_i − L sin α_i)/R
    q_y = k dx/R
    q_x = k [(L cos α_i + dz sin α_i)/R − cos α_i]
    q_z = k [sin α_i + sin α_f]

The first-order form 2θ_f ≈ arctan(dx/L), α_f ≈ arctan(dz/L) − α_i is exact on the vertical line dx = 0; at L = 2 m, α_i = 0.2°, dx = dz = 100 mm it is off by 0.003° in α_f (computed). A tilted detector needs the full geometry. For scatterers embedded in a layer of critical angle α_c, with α_i and α_f both above it, the direct (transmitted-wave) term of the distorted-wave Born approximation has q_z = k [√(sin²α_i − sin²α_c) + √(sin²α_f − sin²α_c)] (absorption neglected), which departs from the vacuum value most near α_c. Islands on the surface keep q_z = k (sin α_i + sin α_f) together with the reflected terms. pygix (the grazing-incidence extension of pyFAI) and BornAgain (GISAS simulation and fitting) are existing tools for the mapping and for modelling.

- Critical angle α_c = √(2δ) with refractive index 1 − δ + iβ and δ = λ² r_e ρ_e / (2π), so α_c = λ √(r_e ρ_e/π) (established). At 12 keV this gives about 0.10° for a polymer (ρ_e ≈ 0.33 Å⁻³) and 0.15° for silicon (0.70 Å⁻³), and α_c scales linearly with λ (computed here).
- Below α_c the field is evanescent, with a 1/e intensity depth 1/(q_c √(1 − sin²α/sin²α_c)). For polystyrene at 12 keV (β assumed 1e-9 [verify]) that is 5–8 nm up to 0.8 α_c, 10 nm at 0.9, 32 nm at 0.99, and about 1/(2k√β) (about 260 nm) at α_c; above α_c it probes the whole film. Choose α_i for the depth you need and state it.
- The Yoneda band lies at α_f = α_c of the layer holding the scatterers, where the transmission |t_f|² peaks, so it carries the enhanced scattering; for particles a few nanometres tall the four DWBA terms interfere and the measured maximum can sit up to about 13% below α_c, so read α_c from reflectivity (see `gisaxs-dwba-fitting`); horizontal cuts there give lateral correlations, vertical cuts give vertical structure. Near α_c the Born approximation fails and the distorted-wave Born approximation (reflected-and-scattered paths, shifted q_z) is required [established]; away from α_c, Born is a first approximation [heuristic].
- Footprint on the sample = beam height / sin α_i; the same shallow angle concentrates dose and can bleach or crosslink polymers (see Pitfalls).
- A missing wedge near the specular rod and beamstop, and Ewald-sphere curvature in grazing-incidence WAXS, must be masked and not fitted.
- Report cuts with their integration widths in q_y or q_z; they are not intrinsic.

## WAXS

- Peak position q → d = 2π/q. Apparent crystallite size (Scherrer) L ≈ 2πK/Δq with Δq the peak FWHM in q after removing instrumental broadening and K ≈ 0.9 (shape dependent); treat it as a lower bound on the coherent domain size [heuristic].
- Crystallinity from the ratio of crystalline peak area to total (peak plus amorphous halo) is model-dependent; fit the halo with its own function and keep the same halo model across a series.
- Orientation of a reflection with fiber symmetry: Hermans f = (3⟨cos²φ⟩ − 1)/2 with ⟨cos²φ⟩ = ∫I(φ)cos²φ sinφ dφ / ∫I(φ) sinφ dφ, φ the angle between the reflection's scattering vector and the stimulus axis; f = 1 aligned, 0 isotropic, −½ perpendicular. With the stimulus axis in the detector plane, the detector azimuth χ (from the stimulus axis) and Bragg angle θ_B give cos φ = cos θ_B cos χ (derived), so φ ≈ χ only at small θ_B, and the detector reaches only φ ≥ θ_B. The result is the orientation of the reflection normal, which equals the chain axis only for a (00l)-type reflection.
- Lattice strain from peak shifts: ε = −Δq/q.

## Pitfalls

- Radiation damage: polymers crosslink, scission, and form bubbles. Check I(q) of a fixed spot versus accumulated dose; translate the sample or attenuate the beam.
- Detector count-rate nonlinearity at the direct beam or strong Bragg peaks; keep peak rates inside the linear range.
- Frame-to-frame beam intensity drift when the monitor is absent: normalize or discard.
- Beamstop shadow and parasitic scattering set q_min in practice; look at the empty-beam pattern.
- Multiple scattering and low transmission (T ≲ 0.1 [heuristic]) distort the shape.
- Fluorescence near an absorption edge of the sample adds a flat background; move the energy or subtract a measured constant.
- Do not smooth the 1D curve before fitting; smoothing correlates points and biases widths.
