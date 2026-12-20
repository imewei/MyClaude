# Referee checks for manuscripts on memory, aging, physical learning and in situ scattering

Load in `standard` and `comprehensive` mode when the manuscript concerns memory formation, history-dependent response, aging and rejuvenation, physical learning, rheology or relaxation of polymer networks and nanocomposites, or in situ X-ray scattering (SAXS, WAXS, GISAXS, XPCS). These checks add to the six lenses; they do not replace them. Tie each to a section, figure or claim of the manuscript. Technical background: `science-suite:statistical-physics-hub` (aging, glassy dynamics, physical learning), `science-suite:continuum-mechanics-and-rheology` (DMA, rheology, transient networks), `science-suite:statistical-physics` (XPCS and scattering analysis). The design-side version of the same list is in `../../experiment-designer/references/history-dependent-design.md`, and the scored version in `../../research-quality-assessment/references/soft-matter-red-flags.md`.

Contents: 1 Memory and history claims; 2 Physical-learning claims; 3 Rheology and relaxation fits; 4 In situ scattering and XPCS; 5 Quantities to recompute; 6 Major or minor; 7 Phrasing.

## 1. Memory and history claims

- What is the read-out, and how does it differ from the training protocol? Could the read itself have written or erased the state?
- Is there a specimen with the same elapsed time and temperature and no training? Is age zero defined, and are arms compared at equal age?
- Is a drift reference repeated across sessions?
- Is there a positive control (a system known to remember this read-out) and a negative control (untrained, or scrambled order)?
- Is protocol order a confound? If several protocols ran on one specimen, was a reset verified by a read-out, or was the order reversed on other specimens?
- How does the memory fade (time, temperature, noise, reads)? A memory described as persistent needs a tested loss condition.
- How many specimens per arm and from how many batches? Are scans treated as replicates? Are the individual specimens shown, including those without the effect?

## 2. Physical-learning claims

- Is the task defined as an input-output mapping, with a metric and threshold fixed before training?
- Do the baselines include an untrained arm, a time-matched idle arm and a conventional-optimisation reference?
- Is performance measured on held-out and out-of-distribution inputs, or only on the training inputs? A property shift after training shows the material changed, not that it learned the task.
- Is retention of an earlier task tested after a later one?

## 3. Rheology and relaxation fits

- Was the linear regime established before linear viscoelastic claims, and does the read stay inside it?
- Is time-temperature superposition tested (overlap in more than one representation, smooth shift factors), or assumed?
- Do relaxation times and exponents carry intervals from a profile likelihood or a posterior, with their correlation? Is the model comparison (stretched exponential against multi-mode) specified in advance and judged on held-out data?
- Do results depend on the fit window? Was a relaxation spectrum obtained by inversion, and is the regularisation stated?
- Loading and thermal history before the test, gap and geometry, slip, edge effects and, for solvent-containing networks, evaporation.

## 4. In situ scattering and XPCS

- Dose: was there a repeated-exposure test at the used flux and exposure, and for XPCS a test of the relaxation rate against flux? Is heating excluded?
- Stationarity: for dynamics that age, is a one-time `g2` justified by a two-time function or windowed comparison?
- Contrast: is the speckle contrast reported against a static reference, and is the decay amplitude explained?
- Which function does a quoted relaxation time describe, `g1` or `g2 - 1`? (They differ by `2**(1/alpha)` for a stretched form.) Is static scattering handled with a heterodyne term when present?
- Interpretation of an exponent (for example `alpha > 1`) as a mechanism is a hypothesis; ask for evidence beyond the exponent.
- Scattering fits: are form factor and structure factor separable, is the model unique, and are the fitted parameters model-dependent or model-independent features? Are `q` range, resolution, calibration, background, absolute scale and anisotropy handled and stated?
- GISAXS: incidence angle and penetration depth stated before bulk conclusions are drawn.
- Was the analysis plan fixed before the run, and are exclusions defined?

## 5. Quantities to recompute

Show the arithmetic in the report. Single-mode Maxwell crossover: `G' = G''` at `omega = 1/tau`. Mean time of a stretched exponential: `tau * Gamma(1 + 1/alpha)`. Angular frequency against frequency (`omega = 2*pi*f`). Consistency of `tau` from `g1` against `g2 - 1`. Whether intervals follow from the stated `n` of specimens, not of scans. Units and conversions of `q`, time constants, shift-factor logarithm base and reference temperature.

## 6. Major or minor

Major: no separate read-out; no aging or idle control; one specimen per arm; learning claimed without held-out inputs; no dose control for an in situ result; one-time `g2` for aging dynamics; uncertainty absent on the headline relaxation time. Minor: units, axes, missing sample identifiers, reduction details that can be added, wording of the abstract.

## 7. Phrasing

Request rather than accuse, and give the path forward: "The authors may wish to show the response of an untrained specimen aged for the same time", "The reported uncertainty appears to reflect scan-to-scan scatter on one specimen; a specimen-level interval would clarify whether the shift exceeds specimen variability", "Please state whether the quoted relaxation time refers to `g1` or `g2 - 1`". Data-integrity concerns go only to the Confidential Comments to Editor.
