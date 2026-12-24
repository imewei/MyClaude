# Fitting GISAXS with a DWBA model: cuts, weights, order, identifiability, BornAgain

How to fit once the model is chosen. Theory and conventions: [dwba-theory.md](dwba-theory.md). Weighted-fit mechanics, ln-parameters and robust losses: [relaxation-fits](../../jax-optimization-pro/references/relaxation-fits.md). Series of frames (warm start forward and reverse): [insitu-series](../../correlation-experimental-data/references/insitu-series.md). Poisson errors through a reduction: [saxs-waxs-gisaxs-reduction](../../correlation-experimental-data/references/saxs-waxs-gisaxs-reduction.md).

Labels: **established**, **heuristic**, **[verify]**, **computed** (asserted in `scripts/gisaxs_dwba_core.py`).

## Contents
- Cuts or the full 2D image
- Noise model and residuals
- Parameter correlations
- Staged fit order
- Is the parameter identified
- BornAgain: version, names, one fit
- Other software
- What to report

## Cuts or the full 2D image

| Data | Gains | Risks | Fits |
|---|---|---|---|
| Horizontal cut at the Yoneda band (q_y at fixed α_f) | \|t_f\|² is one constant along the cut, so a lateral model is nearly Born-like; fast; robust against vertical-structure misfit | hides q_z information; the α_f window and the integration width are choices to report; roughness also scatters here | radius, dispersity, spacing, disorder, domain size |
| Vertical cut (α_f at fixed q_y, on a peak or Bragg rod) | height, burial depth, film thickness fringes | needs the full four-term model; sensitive to α_i and resolution | height, position of the particle layer, d |
| Full 2D | all the information, correlations visible | one unmodelled feature (diffuse roughness, specular tail, resolution) biases every parameter; slower | final refinement and covariance |

Heuristic order: fit cuts, then refine in 2D from the cut results. If the 2D parameters move by more than the cut uncertainties, the model is missing something; read the residual map before trusting either set.

## Noise model and residuals

- A photon-counting detector gives N_i ~ Poisson(μ_i). The Poisson deviance D = 2 Σ [μ − N + N ln(N/μ)] (the log term is 0 for N = 0) is the likelihood-ratio statistic. Signed deviance residuals d_i = sign(N − μ) √(2[μ − N + N ln(N/μ)]) satisfy Σ d_i² = D, so any least-squares driver can minimise them and JᵀJ approximates the Fisher information (asymptotic, high counts). No pixel with N = 0 breaks it.
- Weights 1/N bias the fit low: computed for a constant μ = 4, the mean fitted with weights 1/max(N, 1) is 2.88 (28% low), while the Poisson fit gives 4.004. For a scale of a known shape with μ from 0.3 to 30 counts per pixel (true scale 1) the 1/max(N, 1) weights give 0.882 and iteratively reweighted 1/μ weights 0.999, and the reweighted fit lands on the deviance minimum (all asserted in the script). Residuals in ln N are also biased low at small N (exp⟨ln max(N, 1)⟩ = 3.5 at μ = 4). Use ln residuals only where N ≳ 20 (heuristic threshold from the reduction reference), as √N (ln N − ln μ), because σ(ln N) = 1/√N.
- GISAXS spans three to five decades. The brightest pixels (Yoneda band, Bragg rods, the region next to the beamstop) dominate any linear residual and carry the largest model error. A relative variance floor, σ_i² = μ_i + (f μ_i)² with f of 0.03 to 0.10 (heuristic; set it from what the model cannot reproduce, such as resolution), keeps them from dominating. Show the residual map in the metric that was fitted.
- Integrating detectors do not follow Poisson; take the variance from repeated frames (reduction reference).
- A covariance from JᵀJ is a lower bound when the model is structurally wrong. Block-bootstrap the pixels, or compare frames of a series, before quoting error bars.
- Fit ln of every positive parameter (radius, spacing, scale, background): it removes bounds and equalises scales (see relaxation-fits).
- Scale and a flat background are linear in the model; fit them with the others in ln space, or profile them out in closed form for a Gaussian model. Never let a free scale hide a wrong form factor; check that the fitted scale is plausible against the expected number density and illuminated volume.

## Parameter correlations

| Pair | Reason | Action |
|---|---|---|
| scale and size | I(q → 0) ∝ n (Δρ V)² with V ∝ R² H for a cylinder, so ln scale and 4 ln R + 2 ln H trade off | resolve the Guinier knee and the first form-factor minimum; fix scale or particle number from an independent count or an absolute calibration |
| size and dispersity σ_R/R | the minima deepen and the high-q slope changes with σ_R/R; a sphere's first minimum is at qR ≈ 4.49 | need q_max R beyond that minimum; without it only the product is constrained |
| radius and spacing | hard core: D ≥ 2R plus any shell; both change the product P·S | impose D ≥ 2R; read R from the high-q side and D from the peak position |
| peak width: domain size, disorder, resolution | each broadens the peak | measure resolution on a standard; disorder broadening grows with peak order, size broadening does not |
| height, particle contrast, burial | the vertical form factor and the refraction both depend on them | fix δ of the particle from composition and density; fit burial from the vertical cut |
| film α_c and filler fraction | the layer's average SLD moves α_c | fix φ from an independent measurement, or fit α_c from reflectivity first |
| α_i and the near-α_c intensity | \|t_i\|² changes by a factor 1.6 between 0.9 and 1.1 α_c (computed) | calibrate α_i; give it a narrow prior as a nuisance parameter |

## Staged fit order

1. **Geometry.** Beam centre, distance and α_i from the direct beam and the specular spot, α_i = ½ arctan(Δz/L); check the Yoneda row against `yoneda_angle` for the film's known δ, remembering that for scatterers of height comparable to 1/k_z the maximum of a particle film moves off α_c (theory file); a reflectivity curve gives α_c cleanly.
2. **Optical constants and thickness.** δ and β of film and substrate from composition and density (`delta_of`), or fit α_c from a reflectivity curve; thickness from the Kiessig period 2π/d. Fix these.
3. **Lateral structure.** Horizontal cut at the Yoneda band: radius, dispersity, spacing, disorder, domain size, with DA, LMA and SSCA each tried when the dispersity is large.
4. **Vertical structure.** Vertical cut: height, burial, shell, with all four terms and the instrument resolution.
5. **Joint 2D refinement** from these values, with scale and background free, the mask applied, the Poisson deviance as the objective. Hold fixed what was determined independently.
6. **Checks.** Residual map in the fitted metric (structure at the Yoneda band, the horizon or the specular rod points to α_i, resolution or roughness); identifiability; the same fit from a second start; for a series, forward and reverse warm starts.

## Is the parameter identified

A converged fit does not show that a parameter is determined. Take the singular values of the deviance-residual Jacobian in ln parameters (a condition number of JᵀJ above about 10⁶ [heuristic], or a null direction, names the degenerate combination), then profile R, σ_R/R and D (the profile of a free scale included). The decision table, profile-likelihood procedure and the sloppy-spectrum reading are in [parameter-identifiability](../../parameter-identifiability/SKILL.md). Typical GISAXS outcomes: radius and dispersity not separable below the first minimum; spacing and domain size not separable from one peak; height and burial entangled when only a single α_i was measured. A second α_i, or a second contrast, is the cheapest way to break such pairs.

## BornAgain: version, names, one fit

Checked on 2026-12-19. PyPI lists bornagain 25.1.0 (uploaded 2026-12-10, Python ≥ 3.10) and the project page reads "Currently v25.1.0". The versioned `/25/` documentation path returned 404, so the names below were read from the `git-develop` documentation (scripts that declare `bornagain>=25,<26`) and then confirmed by installing bornagain 25.1.0 from PyPI in a scratch virtual environment and running the block below against it. Everything in the block ran there; the repository's own checks do not run it (BornAgain is not installed here).

The API changes between major versions, so code from older papers and tutorials will not run on 25:

| Release | Names seen | Source |
|---|---|---|
| 1.19 | `GISASSimulation`, `ParticleLayout` | search snippets of the 1.19 documentation `[verify]` |
| 20 | `ScatteringSimulation`, `std_samples.cylinders()` | GISAS example page, read |
| 23 and earlier | a `Layout` class holding the particles (`ParticleLayout`, `addLayout`) | release 24.0 news page (it says `Layout` was removed in 24), read |
| 24.0 | `Layout` removed; inter-particle structures (`Dilute2D`, `Dense2D`, `Crystal2D`, `RadialParacrystal`, ...) are children of `Layer`; `Datafield` accessors `xCenters`, `yCenters`, `intensities`; average materials is the default; graphical interface withdrawn | release 24.0 news page and options page, read |
| 25 | `Layer.deposit2D(structure)`, `ScatteringSimulation`, `ba.require_versions` | `git-develop` pages; the block below ran on 25.1.0 |

```python
# illustrative, not run by the repo's checks; run once against bornagain 25.1.0 in a scratch environment
# (fit recovered the known parameters, pulls within 1.1 sd, 7 iterations)
import numpy as np
import bornagain as ba
from bornagain import deg, nm
from scipy.optimize import least_squares
from gisaxs_dwba_core import deviance_residuals   # numpy, in scripts/: signed Poisson deviance residuals

ba.require_versions("bornagain>=25,<26")      # names change between major versions


def simulation(R, H, D, sigma_D, alpha_i=0.25*deg):
    film = ba.RefractiveMaterial("film", (0.9, 0.7, 0.2), 1.63e-6, 1e-9)    # name, display colour, delta, beta
    si = ba.RefractiveMaterial("Si", (0.3, 0.6, 0.8), 3.35e-6, 3.6e-8)
    part = ba.RefractiveMaterial("particle", (0.9, 0.2, 0.2), 4.0e-6, 2e-9)
    structure = ba.RadialParacrystal(ba.Particle(part, ba.Cylinder(R, H)), D, 1e3*nm)  # peak distance, damping length
    structure.setProbabilityDistribution(ba.Profile1DGauss(sigma_D))
    layer = ba.Layer(film, 100*nm)
    layer.deposit2D(structure)                # particle bottoms on this layer's bottom interface (docs: Layer page)
    sample = ba.Sample()
    for lay in (ba.Layer(ba.Vacuum()), layer, ba.Layer(si)):
        sample.addLayer(lay)
    det = ba.SphericalDetector(40, -1.5*deg, 1.5*deg, 120, 0, 1.5*deg)     # n_phi, phi range, n_alpha, alpha range
    sim = ba.ScatteringSimulation(ba.Beam(1e9, 0.1033*nm, alpha_i), sample, det)
    sim.options().setUseAvgMaterials(False)   # the default is True since release 24
    return sim


def model(p):                                 # intensities() has shape (n_alpha_f, n_phi_f)
    return simulation(*p).simulate().intensities().ravel()


def residuals(lp, counts, mask):              # lp = ln(R, H, D, sigma_D, scale, background)
    q = np.exp(lp)
    return deviance_residuals(counts[mask], q[4]*model(q[:4])[mask] + q[5])


shape = np.array([4.0*nm, 8.0*nm, 25.0*nm, 4.0*nm])
m0 = model(shape)
truth = np.append(shape, [200.0/np.percentile(m0, 99), 0.5])               # scale, background
counts = np.random.default_rng(1).poisson(truth[4]*m0 + truth[5]).astype(float)   # synthetic data
mask = np.ones(counts.size, bool)
mask[:40] = False                             # boolean mask for gaps, beamstop, specular spot (here: lowest alpha_f row)
x0 = np.log(truth*[1.15, 0.9, 1.08, 1.3, 1.2, 2.0])
fit = least_squares(residuals, x0, args=(counts, mask), x_scale="jac")
cov = np.linalg.inv(fit.jac.T @ fit.jac)      # approximate Fisher covariance of the ln-parameters
pull = (fit.x - np.log(truth))/np.sqrt(np.diag(cov))
print(np.round(np.exp(fit.x), 3), np.round(pull, 2), f"cond {np.linalg.cond(fit.jac.T @ fit.jac):.1e}")
```

Result of that run (bornagain 25.1.0, one model evaluation about 3 ms for 4,800 pixels): fitted R, H, D, σ_D = 3.996, 8.003, 25.023, 4.012 nm against 4, 8, 25, 4; scale and background 7.966 and 0.506 against 7.969 and 0.5; pulls −0.38, 0.19, 1.01, 0.41, −0.04, 0.43 (status 2: the cost change fell below tolerance, 7 iterations); deviance at the fit 5183.7 against 5187.3 at the truth for 4,760 pixels; cond(JᵀJ) = 2.2·10³.

Notes on the block:
- Units are nm; δ and β are dimensionless. A scattering-length density of 10⁻⁶ Å⁻² is 10⁻⁴ nm⁻², and δ = λ²ρ/(2π) converts it (use `delta_of` in the script).
- The film is a layer of finite thickness and `deposit2D` puts the particle bottoms on its bottom interface (documentation, Layer page), so the cylinders lie wholly inside the film and the pattern uses in-film waves and shows thickness fringes. Checked on 25.1.0 with the same sample: a particle given the film's own δ and β produces zero intensity at `translate(0, 0, z)` with z = 0 and z = 90 nm (inside the film), and non-zero intensity at z = −4 nm (4 nm into the substrate). At z = 95 nm (3 nm through the film top) it also gave zero, so a part sticking out of the layer is not given the vacuum contrast by `deposit2D` `[verify]`: keep particles inside one layer, or use the documented interface-crossing example. Average materials is switched off here so that the layer's α_c is the matrix value; leave it at the default for a concentrated composite, and fit with the same setting you used to read α_c.
- The model is not differentiable through BornAgain. The Jacobian above is by finite differences, which is why the fit uses `least_squares` with ln parameters rather than gradient-based NUTS. A JAX version of the four-term sum for simple shapes (`island_amplitude` in the script is a starting point) allows `jax.jacfwd` and NumPyro, but then form factors, structures and layer stacks are yours to implement; check any such code against BornAgain on a few pixels. The BornAgain documentation also has a Bayesian sampling page `[verify]`.
- The detector is angular. To compare with a flat detector, evaluate on a finer angular grid than the pixels and interpolate to the pixel angles from `pixel_to_angles` (oversample at least twofold); do not rebin counts. Whether BornAgain's φ_f has the same sign as the 2θ_f of the theory file is `[verify]`; test with an asymmetric pattern.
- Footprint, detector resolution and background are `Beam.setFootprint`, `detector.setResolutionFunction(ba.ResolutionFunction2DGaussian(σ_h, σ_v))` (σ in rad) and `simulation.setBackground(ba.ConstantBackground(...))`, from the documentation pages on those topics; beam-divergence classes are on their own page `[verify]` and not used here.
- The documentation lists fitting examples named fit-gisas, fit-with-masks, fit-along-slices, poisson-likelihood and consecutive-fitting; only fit-gisas (lmfit, residual vector) and poisson-likelihood (scalar Poisson deviance with Nelder-Mead) were read for this file.

## Other software

Listed with citations on the community page gisaxs.com (read, 2026-12-19): IsGISAXS (Fortran; Lazzari, J. Appl. Cryst. 35, 406, 2002; its manual was read for the DWBA cases and for DA, LMA and SSCA) and FitGISAXS (runs in the commercial Igor Pro; Babonneau, J. Appl. Cryst. 43, 929, 2010). Their current maintenance and availability are `[verify]`; BornAgain is the actively developed Python option and the one this skill uses. No other GISAXS fitting code was confirmed against current documentation, so none is recommended here.

## What to report

State: α_i with its uncertainty and how it was calibrated; λ, δ and β of every layer and where they came from; the DWBA case (islands on substrate, on film, buried in film) and whether average materials was on; the DA, LMA or SSCA choice and the spread among them; the in-plane structure factor model; the instrument terms included (footprint, resolution, mask); the noise model and objective; the pixels and α_f window fitted; the residual map; the Jacobian condition number and the profile intervals of the key parameters; what was fixed and why.
