---
name: saxs-waxs-reduction
disable-model-invocation: true
description: "Entry workflow for in situ synchrotron SAXS/WAXS of soft networks and nanocomposites: q-window planning, detector frames to I(q), anisotropy under strain or shear (azimuthal analysis, alignment factor, Hermans orientation), choosing a form-factor or structure model, dose and synchronisation. Use for \"reduce my SAXS/WAXS data\", \"2D pattern to I(q)\", \"anisotropic scattering under stretch\", \"butterfly pattern\", or planning an in situ scattering run."
---

# In Situ SAXS/WAXS Reduction and Analysis

## Expert Agent

- **`statistical-physicist`** — structure factors, fluctuations, nonequilibrium interpretation.
- **`python-pro`** — reduction pipelines and frame-stack I/O.

## Scope Boundary

Covered: planning and analyzing static and time-resolved SAXS/WAXS. Speckle dynamics: [xpcs-analysis](../correlation-experimental-data/references/xpcs-analysis.md) and [rheo-xpcs](../rheo-xpcs/SKILL.md). Grazing incidence: [gisaxs-dwba-fitting](../gisaxs-dwba-fitting/SKILL.md).

The detailed material already exists; open the file for the step at hand:

| Step | Open |
|---|---|
| Geometry, calibrants, corrections, integration code, background, absolute scale | [saxs-waxs-gisaxs-reduction](../correlation-experimental-data/references/saxs-waxs-gisaxs-reduction.md) |
| Guinier, Porod, gels, filled networks, affine test | [scattering-models-diagnostics](../correlation-experimental-data/references/scattering-models-diagnostics.md) |
| Series: SVD, kinetics, peak and invariant tracking | [insitu-series](../correlation-experimental-data/references/insitu-series.md) |
| Frame stacks in HDF5/Zarr | [detector-frames](../zarr-cloud-arrays/references/detector-frames.md) |

## Plan the q-window first

| Length of interest | Requirement |
|---|---|
| Particle or cluster R_g | q_min R_g < 1 for a Guinier region |
| Mesh or correlation length ξ | q spanning 1/ξ on both sides |
| Spacing d | peak at q = 2π/d inside the window |
| Segment and chain packing | WAXS, roughly 0.5-2 Å⁻¹ (polymer dependent) |

Set the frame time from the fastest structural change and the needed counts (relative error 1/√N per bin), not from the detector maximum.

## Acceptance gates before interpretation

1. Calibrant rings reproduce on a second standard.
2. Empty-cell subtraction uses the measured transmission of each state; thickness under strain is updated (incompressible uniaxial stretch λ: d ∝ λ^(−1/2) for a film).
3. Residual background does not change the conclusion across a plausible range.
4. Dose test: a fixed spot shows no change over the planned exposure.
5. Each frame carries a time stamp on the same clock as the strain, stress or temperature log.

## Anisotropy under deformation

At each |q| band, fit I(χ) = a₀ + a₂cos 2χ + b₂sin 2χ + a₄cos 4χ + b₄sin 4χ over unmasked azimuth bins with 1/σ² weights. A plain Fourier sum over a pattern with detector gaps is biased.

- Amplitude A₂ = √(a₂² + b₂²)/a₀; direction χ₀ = ½ atan2(b₂, a₂); alignment factor A_f = A₂/2.
- χ₀ is the direction of strong scattering in reciprocal space: elongated objects scatter perpendicular to their long axis.
- Friedel symmetry I(χ) = I(χ + π) holds for flat-Ewald transmission SAXS and can fill gaps; check it, and do not assume it at wide angle.
- For a Bragg or amorphous-halo orientation factor (Hermans) use the WAXS section of the reduction reference.
- Report A₂ and χ₀ against q and strain: different q levels can orient in opposite senses (matrix, aggregate, filler network).
- After unloading, the residual A₂(q) and its recovery are memory read-outs; see [physical-learning-systems](../physical-learning-systems/SKILL.md).

`uv run python scripts/anisotropy_check.py` (numpy, seeded) recovers a known anisotropy through a detector gap.

## Model fitting

Start model-free (slopes, invariant, peak position), then fit the simplest form factor × structure factor the q-range can constrain. SasView and its `sasmodels` library cover standard shapes; custom models fit with [jax-optimization-pro](../jax-optimization-pro/SKILL.md), and priors or degeneracies go to [bayesian-inference](../bayesian-inference/SKILL.md). Check identifiability with [parameter-identifiability](../parameter-identifiability/SKILL.md) before quoting radius, polydispersity and volume fraction together.

## Not yet checked against primary text [verify]

The 0.5-2 Å⁻¹ WAXS range and the acceptance gates.

## Delegation

Composite interpretation: [nanocomposites-and-adaptive-materials](../nanocomposites-and-adaptive-materials/SKILL.md). Network chemistry and controls: [polymer-network-synthesis](../polymer-network-synthesis/SKILL.md). Simulated I(q): [trajectory-analysis](../trajectory-analysis/SKILL.md).
