---
name: experiment-designer
disable-model-invocation: true
description: Stage 8 of the research-spark pipeline, Minimum Viable Evidence (MVE). Use when the user asks what evidence would convince a skeptic, how to support a claim, "claim-to-evidence", "design the minimum study", which controls and baselines are needed, what alternative explanations to rule out, what pilot to run first, "plan the experiment", "power analysis", "check instrument capability", "pre-register the metrics", "memory protocol", "order effects", "how many specimens", "beamtime run plan", "dose budget", "XPCS stationarity", or after Stage 7 (07_architecture.md) completes. Builds the evidence around the claim to be supported, not around the experiment the researcher wants to run. It builds a claim-to-evidence matrix (claim type, evidence required, supporting and refuting evidence, alternative explanations, minimum meaningful outcome), a design table where every control names the alternative it rules out, the smallest pilot that cuts the top uncertainty, and a falsifiability check for hypothesis claims. Optional Detailed plan mode adds an instrument capability map (3x margin rule), pre-registered metrics, power analysis, DoE matrix and risk register when the user wants to proceed toward execution.
---

# experiment-designer

Stage 8, Minimum Viable Evidence (about 90 minutes). Writes `artifacts/08_evidence.md`. Role: Methodologist. Anti-anchoring: take this role fresh. Re-read the inputs and do not defend the aims you wrote in Stage 7; if the evidence cannot be built for an aim, say so and loop back.

## Why design from the claim

A study designed from the experiment you want to run proves what the experiment can show. A study designed from the claim asks what a skeptic would need to see, what would count against it, and which rival explanations must be excluded. The evidence follows from the claim, so the experiment is the cheapest thing that produces it.

## Inputs

- `06_argument.md`: the central insight and evidence sentence.
- `07_architecture.md`: central claim, aims, `**Refuted if.**` and `**Fails if.**` clauses, the feasibility screen.
- `04_landscape.md`: the table of standard evaluation methods and baselines. Controls take their baselines from here; the field's own baseline is the one a reviewer will ask about.
- `T3_prototype.md`, if the prototype track ran, and `T1_theory.md`.

## Workflow

### 1. List the major claims and type each one

One claim per aim success criterion and one for the central claim. The central claim's row starts with the `**ID.**` it has in `07_architecture.md` (K1) and quotes its `**Claim.**` text verbatim, so the two files stay linked and the outcome and units cannot drift. Claim ids are unique; a duplicate id is a finding. Mark the type, which sets the evidence required:

| Claim type | Evidence required |
|---|---|
| improves | comparison with suitable baselines |
| causes | credible causal identification |
| explains | mechanistic evidence and competing explanations |
| generalizes | independent or out-of-distribution validation |
| efficient | resource, cost and performance comparison |
| robust | sensitivity analysis and stress tests |

### 2. Fill the claim-to-evidence matrix

Template `templates/evidence_template.md`. For each claim fill supporting evidence, refuting evidence, alternative explanations and the minimum meaningful outcome (the smallest result worth acting on, stated with a number or threshold). A claim with no refuting evidence is not yet a claim. Set it from the decision the study informs, not from the expected effect size. A minimum meaningful outcome you cannot state means that decision is not yet defined: write `unknown` and say what is missing. If the expected effect size is also unknown, make the pilot estimate plausible effects and measurement noise. Never invent effect sizes.

### 3. Build the design table

For each intervention or comparison: independent variable, dependent variable with how it is measured and the expected effect size, control or baseline (from `04_landscape.md`), and the alternative explanation that control rules out. A control with no named alternative is padding. A named alternative with no control is a hole: add the row or record why it stays open. Every control must be a method named in that table; to use another, add `Replaced baseline: <old> -> <new>: <reason of at least 8 words>` inside the Design table section (the old one must be in `04_landscape.md`, and the reason says what the new control still rules out). Order rows so the cheapest decisive test comes first.

### 4. Choose the pilot

Name the smallest pilot analysis, simulation, proof of concept or preliminary experiment that would reduce the top uncertainty before committing, and the result that would change the plan. If the aim is a mechanism or model, the prototype track (`../numerical-prototype/SKILL.md`, needs `T2_formalism.tex`) can serve as the pilot; call it only with the user's agreement. If nothing is feasible, write `none feasible, because ...` and the reason.

### 5. Falsifiability check

For each claim tagged `(hypothesis)`, apply `../falsifiable-claim/templates/falsifiability_checklist.md`: the kill criterion must be direct, achievable, pre-specified and distinguishing. Write each property as `pass: <rationale>`; `fail: <reason>` sends the claim back to Stage 7. If `07_architecture.md` types the central claim as hypothesis, the central claim's own row must carry `(hypothesis)` and get its block, which repeats the `**Refuted if.**` text of 07 verbatim as a `- Refuted if:` line; tagging another claim does not satisfy this. Other claim types write `n/a`.

### 6. Weakest assumption

Close with the uncertainty block (format in the template). Set `top_uncertainty` in `_state.yaml` to the one the pilot targets.

### 7. Check and hand off

`<workspace>` is the folder holding `_state.yaml`.

```bash
python3 ${CLAUDE_PLUGIN_ROOT}/skills/experiment-designer/scripts/evidence_check.py --architecture <workspace>/artifacts/07_architecture.md --landscape <workspace>/artifacts/04_landscape.md <workspace>/artifacts/08_evidence.md
python3 ${CLAUDE_PLUGIN_ROOT}/skills/_research-commons/scripts/style_lint.py --strict <workspace>/artifacts/08_evidence.md
```

Fix findings, then update the living document and state (see the end of this file).

## Detailed plan (optional mode)

Run only when the user wants to proceed toward execution; never auto-enter. It expands the MVE and is appended to `08_evidence.md` under `## Detailed plan`. The design table stays authoritative for independent variables, metrics and controls. If `T3_prototype.md` exists it supplies the predicted observable; otherwise take effect sizes from the MVE metric rows and state that the capability map rests on an estimate.

Contents (steps and criteria in `references/detailed_plan.md`):

- Instrument capability map with the 3x margin rule: `templates/instrument_capability_map.md`; baseline for APS Rheo-XPCS in `references/aps_rheo_xpcs_capabilities.md`.
- Pre-registered metrics: `templates/metrics_prereg.md`.
- Controls (positive, negative, null), power analysis (`${CLAUDE_PLUGIN_ROOT}/skills/experiment-designer/scripts/power_analysis.py`; n counts specimens, not scans; for the interval of a relaxation time or exponent use `references/precision-planning.md`), DoE matrix (`templates/doe_matrix.md`, `${CLAUDE_PLUGIN_ROOT}/skills/experiment-designer/scripts/doe_generator.py`), multimodal sequencing (`references/multimodal_sequencing.md`), risk register with early signals (`templates/risk_register.md`), timeline.

## Domain notes: history-dependent materials and in situ scattering

For memory, aging, training, physical-learning or in situ synchrotron claims, order is a confound and the specimen, not the scan, is the replicate. A memory claim needs a read-out distinct from the write protocol, plus aging, drift, positive and negative controls. Procedure controls (drift sentinel, dose test, order randomisation) go under `### Controls`; design-table controls still need a Stage 4 baseline or a `Replaced baseline:` line; extra `###` headings in `## Detailed plan` must not contain capability map, pre-registered metrics, controls, power analysis or risk register.

### Further reading in this skill

- `references/history-dependent-design.md`: memory and learning claims, order and reset, replicates, drift and aging controls. Open when the study writes or reads a history.
- `references/in-situ-run-plan.md`: dose budget, kinetics sampling, frozen analysis plan, fallbacks, data management, XPCS checks. Open when the plan uses beamtime; keep the run log with `../beamtime-experiment-log/SKILL.md`.
- `references/precision-planning.md`: runnable simulation of the interval on a relaxation time or exponent, and the number of specimens. Open at the power-analysis step.
- Technical depth: `science-suite:statistical-physics-hub`, `science-suite:continuum-mechanics-and-rheology` (then polymer-network-synthesis to specify and verify the specimens), `science-suite:statistical-physics` (then correlation-analysis, saxs-waxs-reduction for q-window and reduction).

## Failure modes

- Treating repeated scans on one specimen as replicates.
- Designing the experiment first and back-filling claims to fit it.
- A refuting-evidence cell that restates the supporting evidence. Refuting evidence is an observation that would make the claim lose.
- Controls that do not come from the literature baselines, so the comparison is against a straw man.
- Treating the pilot as optional decoration. It is the cheapest way to learn whether the effect size was a guess.

## Handoff and updates

Hand off to Stage 9, `../premortem-critique/SKILL.md`, which reads `08_evidence.md` (the Methodologist and Statistician perspectives start here; risk-register early signals become milestones if the Detailed plan exists).

Final step: update `idea_canvas.md` sections E (evidence and methodology: claims, evidence required, controls and baselines, metrics, refutation criteria, alternative explanations, pilot, and the minimum meaningful outcomes) and G (feasibility and risk: resources, data access, major uncertainties, failure modes). Minimum meaningful outcomes are the smallest results worth acting on; they are not the contributions. Leave section F as Stage 7 wrote it, and only revise it if an outcome shows a contribution cannot be claimed as stated. In `_state.yaml` add `8` to `stages_completed` if it is not already listed, set `current_stage` to 9 and refresh `top_uncertainty`. If the artifact and the canvas disagree, the artifact wins.
