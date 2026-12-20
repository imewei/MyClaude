# Red flags in memory, aging, rheology and in situ scattering work

Domain additions to the red-flag table and the scoring rubric in `SKILL.md`. Reporting guidelines such as CONSORT and STROBE rarely fit materials physics; use the checks below as the reporting standard for this kind of work. The score effects are heuristics for ranking concerns, not calibrated penalties. For the question-and-request form used in a referee report, see `../../scientific-review/references/soft-matter-review-checks.md`.

Contents: 1 Memory, aging and training claims; 2 Physical-learning claims; 3 Rheology and relaxation fits; 4 In situ scattering and XPCS; 5 Mapping to the six dimensions.

## 1. Memory, aging and training claims

| Red flag | What to look for | Usually lowers |
|---|---|---|
| Read-out is the write protocol | "Memory" shown only as the response to the stimulus used for training; no separate read | Methodology, Result validity |
| No aging or idle control | No specimen with the same elapsed time and temperature and no training; age zero not defined; arms compared at different ages | Experimental design |
| No drift control | No repeated reference measurement across sessions | Data quality |
| Order confound | Fixed protocol order, no reversed or randomised order; counterbalancing used on a material with persistent history without a verified reset | Experimental design |
| Scans as replicates | One specimen per condition; error bars from scan scatter or fit covariance only; unit of analysis not stated | Statistical rigor |
| No positive or negative control | No material or protocol known to remember; no untrained or scrambled-order arm | Methodology |
| Fading not tested | A memory called persistent with no tested loss (time, temperature, noise, reads); retention metric not defined | Result validity |
| Selected specimens | Best specimen shown, others in supplement or absent; exclusions not defined beforehand | Statistical rigor |

## 2. Physical-learning claims

| Red flag | What to look for | Usually lowers |
|---|---|---|
| No task or metric | Learning described without a defined input-output task, metric and threshold | Methodology |
| Changed, not learned | A property shift after training offered as learning; no task metric before and after | Result validity |
| Missing baselines | No untrained arm, no time-matched idle arm, no conventional-optimisation reference, no shuffled-target training | Experimental design |
| No out-of-distribution test | Improvement only on training inputs; no held-out or out-of-range inputs | Result validity |
| No forgetting or retention test | A second task learned without re-testing the first | Result validity |

## 3. Rheology and relaxation fits

| Red flag | What to look for | Usually lowers |
|---|---|---|
| No linear-regime check | Linear viscoelastic claims with no strain or amplitude sweep; reads possibly rewriting the state | Data quality |
| Untested time-temperature superposition | Master curve built with no check of overlap in more than one representation (for example the loss tangent, or the phase angle against complex modulus) and no check that shift factors follow a smooth law | Result validity |
| Relaxation time without an interval | One `tau` from one fit; fit covariance as the total uncertainty; no profile likelihood, posterior or specimen-level spread | Statistical rigor |
| Correlated parameters reported as independent | Stretched-exponential `tau` and exponent quoted separately with no joint interval | Statistical rigor |
| Model comparison after the fact | Stretched exponential against multi-mode chosen after seeing data, by a pointwise criterion on correlated points | Statistical rigor |
| Fit-window dependence | Window shorter than the relaxation time, or results shown for one window only | Data quality |
| Ill-posed inversion stated as data | A relaxation spectrum from numerical inversion with no regularisation or uncertainty statement | Result validity |

## 4. In situ scattering and XPCS

| Red flag | What to look for | Usually lowers |
|---|---|---|
| No dose or damage control | One exposure condition; no repeated-exposure test; XPCS relaxation rate not tested against flux | Data quality, Result validity |
| Heating ignored | High flux on a soft sample with no temperature check | Data quality |
| No stationarity check | One-time `g2` reported for dynamics that age; no two-time function or windowed comparison | Result validity |
| Contrast not reported | No speckle contrast, no static-scatterer reference; decay amplitude unexplained | Data quality |
| Time-constant convention missing | A relaxation time given without saying whether it comes from `g1` or `g2 - 1` (differ by `2**(1/alpha)`) | Publication readiness |
| Reduction not reproducible | Calibration, masks, background, transmission, absolute scale and software version absent | Publication readiness |
| Surface or bulk confusion | Grazing-incidence data interpreted as bulk with no penetration depth or incidence angle | Result validity |
| No plan-versus-actual | Run plan, analysis plan and exclusions not stated; thresholds appear to follow the data | Methodology |

## 5. Mapping to the six dimensions

Weights in `SKILL.md` stay as given. When several flags in one table lower the same dimension, score that dimension in the Weak band (3 to 4) or below and name the flags as the reason. A claim in section 1 or 2 with no separate read-out, no aging control and one specimen per arm has no valid test of the claim; say so in the summary instead of averaging the missing parts into the score.
