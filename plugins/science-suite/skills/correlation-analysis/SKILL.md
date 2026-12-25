---
name: correlation-analysis
disable-model-invocation: true
description: Meta-orchestrator for correlation function analysis. Routes to mathematical foundations, physical systems, computational methods, and experimental data interpretation skills. Use when computing correlation functions, analyzing DLS/SAXS/WAXS/GISAXS or XPCS data (in situ synchrotron scattering, g₂, two-time correlation, aging), implementing FFT-based or XPCS correlators, or connecting microscopic correlations to macroscopic response. Also lists the fitting, uncertainty, data-container, signal-processing and figure skills that scattering workflows need.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Read the sub-skill the tree selects before looking for inputs or answering.** This hub routes; the method, and which inputs it needs, are in the sub-skill.

# Correlation Analysis

Orchestrator for correlation function analysis across statistical physics, condensed matter, and experimental data. Routes problems to the appropriate specialized skill.

## Expert Agent

- **`statistical-physicist`**: Specialist for correlation functions, spectral analysis, and statistical mechanics.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`
  - *Capabilities*: Green's functions, response theory, critical phenomena, scattering, and experimental data analysis.

## Core Skills

### [Correlation Math Foundations](../correlation-math-foundations/SKILL.md)
Mathematical theory: Green's functions, Wiener-Khinchin theorem, fluctuation-dissipation, and spectral representations.

### [Correlation Physical Systems](../correlation-physical-systems/SKILL.md)
Physical applications: pair correlations, structure factors, dynamic susceptibilities, and critical exponents.

### [Correlation Computational Methods](../correlation-computational-methods/SKILL.md)
Numerical computation: FFT-based correlators, Monte Carlo estimators, and GPU-accelerated correlation kernels.

### [Correlation Experimental Data](../correlation-experimental-data/SKILL.md)
Experimental analysis: noise correction, resolution deconvolution, and fitting correlation models to scattering data.

### [SAXS/WAXS Reduction](../saxs-waxs-reduction/SKILL.md)
Detector image to I(q): calibration, corrections, background, anisotropy, and static form- and structure-factor fits.

### [GISAXS DWBA Fitting](../gisaxs-dwba-fitting/SKILL.md)
Modelling and fitting grazing-incidence patterns: the Yoneda band, the four distorted-wave terms, BornAgain set-up, and when the Born approximation is not enough.

### [Rheo-XPCS](../rheo-xpcs/SKILL.md)
XPCS under shear or flow: which q sees advection, the beam-profile envelope on g₂, oscillatory, start-up and step two-time protocols, clock synchronisation.

> **Python `freud` ecosystem** (RDF / S(q) / Steinhardt / F(q,t) / neighbor lists): see `correlation-physical-systems` for worked examples + `correlation-computational-methods` for algorithmic notes. No native Julia equivalent — Julia users go through `PythonCall.jl` per the handoff pattern in `chaos-attractors`.

## Routing Decision Tree

```
What is the correlation analysis task?
|
+-- XPCS while the sample is sheared or flowing (advective decay, stroboscopic or start-up two-time maps)?
|   --> science-suite:rheo-xpcs (g2 fits of a sample at rest: correlation-experimental-data)
|
+-- Compute g2 or two-time maps from detector frames or a speckle stack, baseline or normalization drift included?
|   --> science-suite:correlation-computational-methods
|
+-- Derive or understand correlation formalism?
|   --> science-suite:correlation-math-foundations
|
+-- Compute correlations for a physical model?
|   --> science-suite:correlation-physical-systems
|
+-- Implement numerical correlation computation?
|   --> science-suite:correlation-computational-methods
|
+-- Plan or reduce a SAXS/WAXS run, or get anisotropy or a static form or structure factor fit from one?
|   --> science-suite:saxs-waxs-reduction
|
+-- Analyze reduced SANS curves (raw neutron detector reduction is not covered), time-resolved scattering
|   series, already computed XPCS g2 or two-time maps, DLS, FCS or microscopy (particle-tracking) data?
|   --> science-suite:correlation-experimental-data
|       (network and filled-gel models, in situ kinetics, XPCS g2 and two-time fits)
|
+-- Model or fit a grazing-incidence (GISAXS) pattern: Born versus DWBA, Yoneda band, BornAgain?
|   --> science-suite:gisaxs-dwba-fitting (grazing-incidence pixel mapping: correlation-experimental-data)
|
+-- Dielectric spectra (permittivity, loss peaks)?
|   --> science-suite:dielectric-spectroscopy
|
+-- X-ray absorption or emission spectra (XANES, EXAFS, XES)?
|   --> science-suite:xas-xes-spectroscopy
|
+-- Why g2 = 1 + beta|g1|^2, speckle or photon-count statistics?
|   --> science-suite:correlation-math-foundations (references/intensity-correlations.md)
|
+-- None of the above / concern is ambiguous?
    --> Delegate to statistical-physicist for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Skill Selection Table

| Task | Skill |
|------|-------|
| Green's functions, FDT, spectral rep. | `science-suite:correlation-math-foundations` |
| Structure factor, critical exponents | `science-suite:correlation-physical-systems` |
| FFT correlators, MC estimators | `science-suite:correlation-computational-methods` |
| Noise correction, model fitting | `science-suite:correlation-experimental-data` |
| SAXS/WAXS detector-to-I(q) reduction, anisotropy, static fits | `science-suite:saxs-waxs-reduction` |
| In situ series, GISAXS geometry, XPCS g₂ fits | `science-suite:correlation-experimental-data` |
| Multi-tau, two-time maps, pixel-group errors | `science-suite:correlation-computational-methods` |
| Siegert relation, speckle statistics, aging definitions | `science-suite:correlation-math-foundations` |
| Network, gel, nanocomposite signatures; Γ(q) scaling | `science-suite:correlation-physical-systems` |
| GISAXS DWBA modelling and fitting (Yoneda band, four terms, BornAgain) | `science-suite:gisaxs-dwba-fitting` |
| Shear- or flow-coupled XPCS (advective envelope, stroboscopic and start-up protocols) | `science-suite:rheo-xpcs` |
| Broadband dielectric spectroscopy | `science-suite:dielectric-spectroscopy` |
| X-ray absorption and emission spectroscopy | `science-suite:xas-xes-spectroscopy` |

## Companion Skills for Scattering Workflows

Outside this hub (data and fitting side, reached through `ml-and-data-science`):

- [dielectric-spectroscopy](../dielectric-spectroscopy/SKILL.md): dipole and conductivity relaxations to set beside XPCS times.
- [xas-xes-spectroscopy](../xas-xes-spectroscopy/SKILL.md): element-specific local structure (XANES, EXAFS, XES).
- [jax-optimization-pro](../jax-optimization-pro/SKILL.md): weighted fits of relaxation curves with Optimistix, covariance and correlation matrix of parameters, warm start for NUTS.
- [data-analysis](../data-analysis/SKILL.md): Poisson error propagation through a reduction, Bayesian fits with NumPyro and ArviZ diagnostics.
- [zarr-cloud-arrays](../zarr-cloud-arrays/SKILL.md): HDF5/NeXus layouts and chunked Zarr stores for detector-frame time series.
- [signal-processing](../signal-processing/SKILL.md): lock-in demodulation of stimulus-modulated series, baselines, peak finding, irregular time stamps.
- [scientific-visualization](../scientific-visualization/SKILL.md): conventions for I(q), g₂ with residuals, two-time maps, GISAXS panels.
- [parameter-identifiability](../parameter-identifiability/SKILL.md): whether τ, β, the amplitude or mode parameters of a g₂ fit are determined by the lag window and the noise (profile likelihood, Fisher information).

## Checklist

- [ ] Identify whether the task is theory, simulation, or experiment before routing
- [ ] Verify the normalization for each observable: covariance C(0) = variance; normalized ACF C(0) = 1; DLS intensity correlator g2 has intercept 1 + β
- [ ] Check ergodicity assumptions when applying time-average = ensemble-average
- [ ] Use FFT-based methods (O(N log N)) rather than direct summation (O(N²))
- [ ] Confirm statistical uncertainty estimates are included in all fitted parameters
- [ ] For XPCS: check stationarity (two-time map) before reading a stretched exponent, and the normalization (pixel-ensemble, symmetric) before reading a plateau
- [ ] For in situ scattering: one calibration and mask per series, Poisson variance carried through every subtraction, radiation-damage control
- [ ] Validate computational correlators against analytic results for simple test cases
- [ ] Account for finite-size effects in simulation correlation lengths near criticality

## Further reading in this skill

This hub has no `references/` directory of its own. Scattering and XPCS material lives in the sub-skills: `correlation-experimental-data/references/` (reduction, models, in situ series, XPCS analysis), `correlation-computational-methods/references/xpcs-correlators.md` (estimators) and `correlation-math-foundations/references/intensity-correlations.md` (Siegert and speckle statistics).
