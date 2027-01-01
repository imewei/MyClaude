---
name: falsifiable-claim
disable-model-invocation: true
description: Stages 6 and 7 of the research-spark pipeline. Stage 6 turns the selected primary idea into a seven-component scientific argument (context, limitation, consequence, knowledge gap, central insight, evidence, contribution) and a one-paragraph pitch. Stage 7 builds the research architecture (overarching objective, central research question, central claim typed hypothesis, proposition or evaluation-criteria, a three-aim table, dependency check, Fermi feasibility screen, theory-track decision). Use after 05_selection.md exists, or on phrases like "what is my research question", "write the hypothesis", "specific aims", "structure the aims", "what is my central insight", "write the pitch", "explain why this matters", "is this falsifiable", "what would prove me wrong", "is this even measurable", "order-of-magnitude check", "turn this into something testable", or, for memory and learning claims, "is this a real memory effect", "memory or aging or drift", "history-dependent response", "what would falsify 'the network learned'". Use it even when the idea is theoretical, qualitative or design-oriented and a hypothesis does not fit, and it states how the project can fail without forcing a hypothesis.
---

# falsifiable-claim

Stages 6 and 7. Stage 6 writes the argument for the primary idea; Stage 7 turns it into aims that can be evaluated. Not every project needs a falsifiable hypothesis, but every project needs a stated way to fail.

## Why this stage exists

Weak proposals name a gap and jump to a method. Stage 6 forces the step in between: the central insight, which says why the approach should work. Stage 7 then structures the work so one negative result does not end it, and checks that the effect is large enough to see before anyone designs an experiment.

Start each stage by re-reading its inputs and taking its role fresh: do not defend what an earlier stage concluded.

## Stage 6: scientific argument (40 min, role: scientific writer and strategist)

Input: the primary idea in `05_selection.md`, its Pass B entry in `04_landscape.md`, and its card in `03_candidates.md`. If the primary is hard-rejected, stop and return to Stage 5.

### 1. Write seven sentences, one per heading, in order
`## 1. Context` (what is known), `## 2. Limitation` (where it fails), `## 3. Consequence` (why that matters), `## 4. Knowledge gap` (what specifically is unknown; reuse the gap type and the why-consequential line from Pass B), `## 5. Central insight` (the new explanation or approach), `## 6. Evidence` (how validity will be established), `## 7. Contribution` (how the field changes if it works). Each is one sentence. Take literature claims from `04_landscape.md` with their locators, or write `UNVERIFIED`; do not add citations from memory. The Context sentence and any sentence that attributes a result to the literature must carry a real locator (`doi:10.xxxx/...`, `arXiv:NNNN.NNNNN`, a URL, or `[n]` matching an entry of `## Sources` in `04_landscape.md` that itself has a locator or `UNVERIFIED`, and whose number appears once in the list) or the word `UNVERIFIED`; the bare words DOI or arXiv do not count. A sentence about the user's own observation with no literature cue cites its fragment instead (`(F3)`, a row of the `## Fragments` table in `01_primitives.md`), which keeps its provenance. Every `[n]` and F-id is validated even next to a direct locator. The checker enforces this.

### 2. Make the central insight carry a because-clause
"We will apply X to Y" is a method, not an insight. Say why X should work on Y: the mechanism, structure or property that makes the approach expected to succeed. The insight is a different sentence from the Evidence sentence: the insight explains why it should work, the evidence says how you will find out. If you cannot write the because-clause, that is the finding; record it as the weakest assumption.

### 3. Compose the pitch
Join the seven sentences into one paragraph under `## Pitch`, word for word and in order; the checker compares them after ignoring case, spacing and punctuation. Read it aloud: if the argument stops being coherent, a sentence is doing two jobs or the gap does not follow from the limitation. Then read it as a scientist from another subfield: could they say what does not work now, why that matters and why this approach might? Fix the sentence, not the paragraph.

### 4. Close
Add the `## Weakest assumption` block (format in `../_research-commons/scripts/uncertainty.py`), fill `templates/argument_template.md` into `<workspace>/artifacts/06_argument.md` (`<workspace>` is the folder holding `_state.yaml`) and run `python3 ${CLAUDE_PLUGIN_ROOT}/skills/falsifiable-claim/scripts/claim_check.py --stage 6 <workspace>/artifacts/06_argument.md --landscape <workspace>/artifacts/04_landscape.md --primitives <workspace>/artifacts/01_primitives.md --selection <workspace>/artifacts/05_selection.md --candidates <workspace>/artifacts/03_candidates.md`. The primary must be the one Stage 5 selected and have a Stage 3 card, and a direct locator must already be in the `## Sources` of `04_landscape.md`; a new source goes through Stage 4 first. Then update `idea_canvas.md` section C (insight, rationale, assumptions that must hold, conditions for failure) and `_state.yaml`: add 6 to `stages_completed` if it is not already listed, set `current_stage` to 7, refresh `top_uncertainty`.

## Stage 7: research architecture (60 min, role: methodologist)

### 1. Objective and central question
`## Overarching objective` in one or two sentences; `## Central question` as one question the aims together answer. Use the community terms from `04_landscape.md`.

### 2. Choose the central claim type
Give the claim a stable `**ID.** K1`: Stage 8 carries it into its matrix row and falsifiability block. Pick the type by what the project can actually deliver, using the forms in `templates/claim_schema.md`:
- **hypothesis**: a measurable effect with direction and size. Needs `**Refuted if.**` with a number or threshold, an event-order criterion, or a named absent observable (examples in `templates/claim_schema.md`), written as a separate sentence from the claim. A provisional number with its source (a Stage 4 baseline or the Fermi screen) is fine. What does not count is a clause that no observation could trigger ("clearly better"): state a refutation condition in one of the three forms.
- **proposition**: a theoretical or conceptual statement. Needs `**Fails if.**`, the explicit condition under which it breaks (a derivation step, a limit not recovered, a counterexample).
- **evaluation-criteria**: a design, exploratory or qualitative aim. Needs `**Evaluation criteria.**` (thresholds where possible) and/or `**Fails if.**`.
Forcing a hypothesis onto a design or theory project produces a threshold nobody believes. Name the real standard instead.

### 3. Aims table (typically three)
Columns: `Aim | Purpose | Question | Hypothesis or proposition | Methodology | Data | Success criteria | Limitations | Alternative strategy`. Aim 1 characterizes the problem, Aim 2 explains the mechanism or builds the solution, Aim 3 validates and generalizes. One to five rows; every cell filled, or `n/a, because ...`. Success criteria are where each aim states how it can fail.

### 4. Dependency check
Say what survives if Aim 1 is negative and which aims run without which. If a negative Aim 1 makes the project impossible, restructure the aims; a negative result should redirect the project, not end it.

### 5. Feasibility (Fermi) screen
Run `templates/fermi_screen.md`: two to four order-of-magnitude rows (effect size against noise floor, sample size, compute or time), each with a verdict `reachable`, `below the noise floor` or `unknown: <what is missing>`, plus an overall verdict. Below the floor by an order of magnitude means promote the backup idea in `05_selection.md` (a backup promotion reopens Stages 5 and 6 first, because the Stage 6 checker requires the primary to match Stage 5) or reframe the aim; do not build the plan around it.

### 6. Theory-track decision
Write `Needed: yes` or `Needed: no`, because ... in `## Theory track`. Yes when Aim 2 asks to explain a mechanism or develop a model and the system admits a formal one; the orchestrator reads this line, then offers the optional track in `../theory-scaffold/SKILL.md`. Never start it unprompted.

### 7. Close
Add the `## Weakest assumption` block, fill `templates/architecture_template.md` into `<workspace>/artifacts/07_architecture.md` and run `python3 ${CLAUDE_PLUGIN_ROOT}/skills/falsifiable-claim/scripts/claim_check.py --stage 7 <workspace>/artifacts/07_architecture.md --argument <workspace>/artifacts/06_argument.md`. `## Central claim` also carries `**Primary.**` and `**Central insight.**` copied verbatim from Stage 6, so a changed intervention or outcome has to loop back to Stage 6. Then update `idea_canvas.md`: section D (architecture), section F (contributions: copy the Stage 6 Contribution sentence, then revise it whenever the aims or claim type change) and section G (the feasibility rows). Update `_state.yaml`: add 7 to `stages_completed` if it is not already listed, set `current_stage` to 8, refresh `top_uncertainty`.

## Failure modes worth naming
- **Insight that is the method restated.** If the because-clause could be deleted without changing the sentence, there is no insight.
- **A Refuted-if nothing could trigger.** "Significant improvement" with no threshold, event order or named observable is not pre-specified.
- **Hypothesis theater.** A threshold or criterion invented to satisfy the checker. If the project is a design or theory aim, change the type.
- **Aims in a chain.** Aim 3 needing Aim 2 needing Aim 1 to succeed.
- **Skipping the Fermi screen because the effect feels obvious.** Obvious effects are sometimes orders of magnitude below the noise.
- **A threshold below the noise.** A `Refuted if` smaller than the replicate-to-replicate spread is met or missed by chance. State it against that spread, with the estimator named.

## Worked domain notes

For memory, history-dependent response, aging or physical-learning claims (adaptive soft matter, rheology, in situ scattering), read `references/memory-and-learning-claims.md` at Stage 6 or 7, before writing the central insight or choosing the claim type. It defines memory against aging, drift, fatigue and linear fading memory, lists the controls and nulls a claim must name, says what falsifies "the network learned", and gives two copy-ready claim blocks. Technical depth: invoke `science-suite:statistical-physics` or `science-suite:continuum-mechanics-and-rheology`.

## Files
Under `${CLAUDE_PLUGIN_ROOT}/skills/falsifiable-claim/`: `templates/argument_template.md`, `templates/architecture_template.md`, `templates/claim_schema.md`, `templates/fermi_screen.md`; `scripts/claim_check.py`. `templates/falsifiability_checklist.md` (direct, achievable, pre-specified, distinguishing) is applied in Stage 8 to each hypothesis-type claim, not here.

## Handoff
Stage 8 builds the minimum viable evidence for this claim: `../experiment-designer/SKILL.md`. The adversarial reviewer in Stage 9 later attacks both artifacts.
