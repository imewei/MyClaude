# Hostile self-audit (Stage 9 procedure)

Shared procedure for `../../premortem-critique/SKILL.md`. It simulates the review panel a solo researcher does not have, and it runs after Stage 8 and before the concept note is built, so that fixes change the earlier artifacts instead of being argued around in prose. Reasoning only: no code, no new experiments.

## 1. Perspective questions

Ask each perspective its question of the whole core (01-08, plus T1/T2/T3 if present) and keep the single most damaging objection, naming the row or sentence it attacks. Prompts: `reviewer2_persona.md`.

| Perspective | Critical question |
|---|---|
| Domain expert | Is this problem genuinely important? |
| Novelty skeptic | Has this already been done? |
| Theorist | Is the conceptual foundation sound? |
| Methodologist | Can the proposed methods answer the question? |
| Statistician | Will the evidence support the conclusions? |
| Feasibility reviewer | Can this realistically be completed? |
| Funding reviewer | Why should we invest now? |
| Impact reviewer | What changes if the research succeeds? |

## 2. Severity rubric

- **Fatal.** The primary idea or claim cannot stand as written: the question is already answered, the key evidence cannot exist, the claim cannot fail, an essential premise is false, or the effect sits below the noise floor. Fatal flaws must be fixed in an earlier artifact before the concept note exists.
- **Major.** The plan fails or is rejected unless something changes, but the idea survives: a missing control, an underpowered design, a baseline not compared against, a feasibility gap with a known remedy.
- **Minor.** Weakens the case without changing the plan: a clarity issue, a secondary reference missing, a limitation that belongs in the limitations column.

Test: if the objection were true and unanswered, would you still run this project? No means fatal; yes with a changed plan means major; yes unchanged means minor.

## 3. Resolution and the loop-back rule

Each objection gets one resolution: a scope change (narrow the claim, regime or population), a named validation step (a specific control, replicate, held-out test or calibration), `loop-back to stage N`, or `accepted risk`. Accepted risk is not allowed for fatal. "We will control for confounds" is not a resolution; "add a frozen-kinetics null run at the same strain" is.

For a fatal flaw, resolution means editing the earlier artifact: the research question or candidate choice (05), the literature search (04), the argument or claim (06, 07) or the design (08). Write the change into that file, record it under `## Loop-backs` as `- done: Stage N, 0N_name.md: what changed` (use `- pending:` until the file has changed), then re-run the perspective that raised it. A fatal flaw that survives its edit stays open, and the concept note waits.

## 4. Kill switch

"If I were given $100,000 to disprove my primary claim in three months, how would I do it?" Write the experiment or edge case concretely and fold it into the claim's refutation or failure condition in 07. If nothing comes to mind after real effort, say so; a claim nobody can picture disproving is itself a finding.

## 5. Bottleneck route

For every aim: "If [technique X] fails to deliver sufficient [resolution / convergence / signal], I will pivot to [technique Y], which relaxes assumption [Z]." Name the real fallback and the assumption it relaxes, not "we will investigate alternatives".

## Exit gate

All eight perspectives graded, no fatal flaw open, every fatal fix listed under `## Loop-backs`, the kill switch placed in the claim or marked unresolved, and each aim has a bottleneck route. Passing is not the absence of risk; it is risk on the page instead of hidden.

## Worked example 1 (soft-matter rheology)

Idea: a spectral-gap collapse in Rheo-XPCS predicts flocculation onset in a vitrimer-like slurry.
- Novelty skeptic, fatal: a 2025 simulation study already reports the collapse, so the claim as written is not new. Resolution: loop-back to stage 4; rerun Pass B with the simulation as closest work, narrow the claim in 07 to the experimental regime, record both edits under Loop-backs.
- Methodologist, major: beam heating could mimic a collapse. Resolution: validation step, add a heating-free dark control to the 08 design table.
- Statistician, major: detector saturation near the transition. Resolution: validation step, an attenuator sweep showing the signal does not depend on intensity.
- Domain expert, minor: the application to coatings is asserted, not shown. Resolution: scope change, state it as motivation only.
- Kill switch: run the null control (bond-exchange kinetics frozen) at a Deborah number of order 1; if the gap still collapses, bond exchange is not the mechanism.
- Bottleneck route: "If XPCS temporal resolution cannot reach the predicted 10 ms window, I will pivot to bulk oscillatory rheology at coarser time resolution, which relaxes the need for spatially resolved dynamics."

## Worked example 2 (clinical, outside physics)

Idea: late-evening light exposure raises next-day glucose variability in adults with type 2 diabetes.
- Methodologist, fatal: short sleep may drive both late light exposure and variability, and the design cannot separate them. Resolution: loop-back to stage 7; change the central claim to a within-person crossover with randomized evening light on alternating weeks, and rewrite Aim 2 and the 08 design table to match.
- Statistician, major: a 12-person within-person design is underpowered for a 5-point effect. Resolution: validation step, state the minimum participant count from the power estimate or shrink the claim to a feasibility study.
- Feasibility reviewer, major: lux-hours are self-reported. Resolution: validation step, use a wearable light sensor.
- Funding reviewer, minor: why now is thin. Resolution: scope change, cite the new sensor availability as the reason.
- Kill switch: randomize evening light on alternating weeks; if variability differs by less than the pre-specified margin, the claim is refuted.
- Bottleneck route: "If continuous glucose monitors cannot be obtained for all participants, I will pivot to fasting finger-stick readings, which relaxes within-day resolution and tests only the morning effect."
