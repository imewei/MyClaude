# Detailed plan (optional mode of Stage 8)

Run this only when the user wants to proceed toward execution. It expands the minimum viable evidence (MVE) in `08_evidence.md` into a plan grounded in what the available instruments can resolve, and is appended to the same file under `## Detailed plan`, each step as a `###` subsection. The MVE is not rewritten.

## Inputs

- `08_evidence.md`: the design table is authoritative for independent variables or interventions, dependent variables or metrics, and controls. This mode expands those rows; it does not re-derive them.
- `07_architecture.md`: `**Refuted if.**` and `**Fails if.**` clauses, success criteria per aim, the feasibility screen.
- `T3_prototype.md`, only if it exists: the predicted observable and its uncertainty decomposition (numerical, parametric, statistical). The capability map compares the instrument against that.
- If `T3_prototype.md` does not exist: take effect sizes and noise from the MVE metric rows and the Stage 7 feasibility screen, and write in the section that the capability map rests on an estimate, not a validated prediction.

## Why these additions

An MVE names the smallest decisive evidence; it is not yet a plan. Three things must be added before it becomes one:

1. The instrument can resolve the predicted signal (the capability map, the central artifact here).
2. Success is pre-registered, so "we found what we were looking for" cannot be claimed after the fact.
3. Ways the plan can fail are named with contingencies and early signals.

## Steps

### 1. Instrument capability map

One set of rows per MVE dependent-variable row: expected signal against instrument capability on each dimension, the margin, the risk flag. Template `../templates/instrument_capability_map.md`. Required dimensions: temporal resolution, total duration, signal amplitude against baseline noise, expected SNR, control variables; add technique-specific ones.

The 3x margin rule is the default: a margin below 3x on any dimension marks the measurement high-risk and needs a specific mitigation. The value is a heuristic; override it with a logged reason when experience with the instrument supports a different threshold. For APS Rheo-XPCS work, `aps_rheo_xpcs_capabilities.md` holds the baseline; update it after each beamtime run.

### 2. Pre-registered metrics

Template `../templates/metrics_prereg.md`. Start from the thresholds already fixed in `07_architecture.md` and the matrix's minimum meaningful outcome column; copy them, do not invent new ones. New here: sample size, test, and the response to an inconclusive result, written before data. If a threshold changes, log old value, new value and reason.

### 3. Controls

Start from the design table's control column; each control already names the alternative it rules out, so carry both over unchanged. Add replicates, blocking, calibration, and any positive, negative or null control the MVE lacks. A plan with fewer than three control types has a hole; ask what is being cut and why. Log every design-table row you change.

- Positive control: the expected signal should appear strongly, showing the pipeline can see it.
- Negative control: the signal should not appear, showing the pipeline does not invent it.
- Null control: the new effect switched off, recovering the baseline.

### 4. Power analysis

`../scripts/power_analysis.py` covers two-sample t-test, one-way ANOVA and linear regression. Inputs: effect size (from `T3_prototype.md` or the MVE metric row), noise, test, alpha, power. Compare the required N with the feasible N. If required exceeds feasible, tighten the measurement, rescope the claim, or log the accepted risk.

### 5. Design-of-experiments matrix

`../templates/doe_matrix.md` selects among full factorial, fractional factorial, response surface and Latin hypercube; `../scripts/doe_generator.py` produces the run list. After generation check factor balance, randomization and feasibility: a balanced design that needs 500 runs at one shift per run is a wishlist.

### 6. Multimodal sequencing (when applicable)

`multimodal_sequencing.md`: cheapest and most diagnostic first, with a decision point and pass criterion between adjacent modalities.

### 7. Risk register

`../templates/risk_register.md`. Each risk has probability, impact, mitigation and an early signal (what in month 1 or 2 would show the risk materializing). Every high-priority risk needs a signal checkable early. Stage 9 (`../../premortem-critique/SKILL.md`) turns these signals into milestones.

### 8. Timeline and resources

Shifts, sample preparation, analysis, write-up, dependencies. Include buffer; 60 to 70 percent of scheduled beamtime on the primary measurement is typical.

## Failure modes

- Setting success metrics after seeing preliminary data. Set them now, from the thresholds in `07_architecture.md`.
- Skipping the capability map because "we know our instrument". The 3x check catches surprises even on familiar instruments, especially with a new sample class or observable.
- A risk register of easily mitigated risks only. The risks that cannot be fully mitigated feed the premortem.
- A DoE matrix not generated by the script. Generate the concrete list and confirm it is what you plan to run.
