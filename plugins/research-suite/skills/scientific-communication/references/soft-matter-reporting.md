# Reporting scattering, rheology and relaxation results

Domain notes for the methods and results of papers, reports and proposals on memory, aging, physical learning and in situ scattering in polymer networks and nanocomposites. Technical detail on the measurements is in the science-suite hubs (`science-suite:statistical-physics`, `science-suite:continuum-mechanics-and-rheology`); this file covers what to write and show. Apply the commons style rules (`../../_research-commons/style/writing_constraints.md`) as usual.

Contents: 1 What a reader needs to judge a memory claim; 2 Protocol table; 3 Figures; 4 Honest uncertainty; 5 Wording of claims; 6 Methods details.

## 1. What a reader needs to judge a memory claim

A reader can accept "the material remembers X" only if the text states:

1. The write protocol in full: variables, levels, durations, temperature, number of cycles, and the zero of age.
2. The read-out, and why it is not the write protocol and does not rewrite the state.
3. The controls: untrained, idle aging, drift reference, a positive control (a system known to remember) and a negative control (untrained or scrambled order).
4. How the memory fades: the variable tested and the retention at each level.
5. The number of specimens per arm, the number of scans per specimen, and what the error bars represent.
6. The results for every specimen, including those that did not show the effect.
7. Which analyses were fixed before the data and which were chosen after.

For a physical-learning claim add the task, the metric, the untrained and conventional-optimisation baselines, and the held-out and out-of-distribution test results.

## 2. Protocol table

Give the history as a table, one row per step, so a reader can reconstruct the order:

| Step | Purpose | Variable and level | Duration | Temperature | Specimens (n) | Read after step |
|---|---|---|---|---|---|---|
| 1 | erase | anneal above the glass transition, then cool at a stated rate | `[value]` | `[value]` | all | reference read |
| 2 | write | strain amplitude `gamma_t`, `N` cycles at a stated frequency | `[value]` | `[value]` | arm A, arm B | none |
| 3 | wait | idle | `[value]` | `[value]` | all | read at `[ages]` |

Fill the bracketed cells with measured values; the rows above show the structure only. Include the idle and drift-reference specimens as rows of their own.

## 3. Figures

- **Scattering.** `I(q)` on log axes with units of `q` and the intensity scale (absolute or arbitrary) stated, counting-statistics error bars, the fitted `q` range marked. Time series as a map with a colour bar and a log time axis. For XPCS: `g2(q, tau)` with the fit and residuals for at least two `q` values, the contrast, the two-time function with the window used for any one-time average, and the relaxation rate against `q` on log axes with the fitted slope.
- **Rheology.** `G'` and `G''` against angular frequency (state rad/s, not Hz) with the strain amplitude and the linear-regime check. A master curve states the reference temperature, shows the shift factors, and shows overlap in a second representation.
- **Relaxation.** `tau` against age on log axes, one marker per specimen plus the summary, with the interval method stated in the caption.
- **Memory.** Trained, untrained and idle-control read-outs on common axes; retention against the erasing variable.
- Untruncated axes, a colour-blind-safe palette, and one colour per protocol across all figures.

## 4. Honest uncertainty

- Say what an error bar is: standard deviation across specimens, standard error, a confidence interval, or a fit-based interval. Give `n` for specimens and for scans separately.
- Report a relaxation time and exponent as a joint interval from a profile likelihood or a posterior; they are correlated. State how the interval was computed.
- Keep digits to what the interval supports.
- A null result carries an interval or a minimum detectable change. "No difference" without an interval is not a result.
- Mark exploratory analyses as exploratory.

## 5. Wording of claims

Match the verb to the controls. "Consistent with a memory of the training amplitude" fits a read-out with an idle control and one specimen; "demonstrates memory" needs the full list in section 1. Use "learning" only with a held-out test beyond the training inputs. Define memory, learning and adaptation in the sentence where the paper first uses them. The abstract states the read-out and the controls, not only the effect. The limitations paragraph names what was not controlled (dose, humidity, specimen number).

## 6. Methods details to include

Sample identifiers and batches; synthesis and preparation; history before the first measurement; instrument and settings (beamline or rheometer, photon energy, flux or attenuation, detector and distance, exposure and frame time, geometry and gap); reduction software and versions, calibration and masks; fit models, parameter bounds and the criterion for model comparison; random seeds; where the raw data and code are kept.
