---
name: theory-scaffold
disable-model-invocation: true
description: Optional track of the research-spark pipeline, called from Stage 7 (research architecture) when an aim is "explain the mechanism or develop a model" and 07_architecture.md records a Theory track decision of Needed = yes. It is not a numbered stage and never appears in `stages_completed`. Derives a theoretical framework from first principles, formalizes it in LaTeX, checks known limits, and identifies governing dimensionless groups. Triggers on phrases like "derive the equations", "write down the theory for this claim", "formalize the model", "check the limits", "identify the dimensionless groups", "build the Fokker-Planck / Langevin / GLE / variational structure for this", "work out the math for the claim", "what equations and limits for a relaxation, aging or learning claim", or when Stage 7 marks the theory track as needed. Also triggers on SciML gray-box specifications where the user needs to draw the boundary between physics-prescribed and learned components. Enforces a stepwise derivation protocol that blocks multi-step mathematical leaps, because that is where symbolic errors concentrate. Produces artifacts/T1_theory.md plus a compilable artifacts/T2_formalism.tex.
---

# theory-scaffold

Optional track, called from Stage 7. Derives the theoretical framework and produces a formalized mathematical statement. The 9-stage core is complete without it; the track never renumbers anything and is recorded only as `tracks: {theory: pending | done | skipped (reason)}` in `_state.yaml`.

## When to run it (and when not to)

Run it when an aim in `07_architecture.md` is "explain the mechanism or develop a model", the question is a mechanism or prediction question, and the system admits a formal model (physical science, dynamics, SciML). Stage 7 records this call under `## Theory track` as `Needed: yes`; confirm it with the user and keep `tracks.theory` at `pending` until the work is done.

Skip it for design and measurement questions and for domains with no formalizable governing structure; Stage 8's evidence plan carries the methods in those cases and a formalism adds length without adding testability. Write `theory: skipped (reason)` in `_state.yaml` and under `## Theory track`.

Theory earns its cost by turning a hunch into a prediction. A spectral gap "should" drop before flocculation, but by how much, over what timescale, under what scaling? With a model that is a quantified prediction Stage 8 can test and the prototype track can compute. If the claim is already sharp enough to test, derivation delays the work.

Derivation and formalization interleave: formalizing exposes a missing assumption, the derivation is revisited, a new dimensionless group appears. One skill handles both to avoid artificial handoffs.

## Inputs

- `04_landscape.md`: the terminology map (use community symbols and names) and the standard methods and baselines, which are the reference results the limit checks recover.
- `06_argument.md`: the central insight (section 5) is the thing to formalize; the because-clause says which mechanism the model must express.
- `07_architecture.md`: the aim, the central claim and its `Refuted if` / `Fails if` condition, and the success criteria. The aim's success criteria fix what the model must predict.
- `08_evidence.md`, if it exists: the metric rows in the design table are the observables the model must produce. If the formalism cannot yield a quantity in those rows with a stated magnitude, it does not yet serve the claim.

## Workflow

### 1. Name the governing framework and the assumptions

From the argument and the landscape, identify conservation laws (mass, momentum, energy, charge, particle number), symmetries (translation, rotation, time-reversal, gauge), variational structure (action, free energy functional), the stochastic framework (Langevin, Fokker-Planck, generalized Langevin with memory, master equation), and linear vs nonlinear regime.

Write these at the top of `artifacts/T2_formalism.tex` as "Assumptions and framework", and list the target observables (metric rows or Aim 2 success criteria) as the model's outputs. Every downstream step references back. Give each assumption an explicit validity regime and the cost of violation (qualitative, quantitative, catastrophic); an assumption without a regime is a trap.

### 2. Load and follow the stepwise derivation protocol

`templates/stepwise_derivation_protocol.md` is the most important piece of this skill. It enforces one conceptual step per invocation with a verification pass before the next. That is inconvenient in the short term and pays back on any derivation longer than five steps.

One atomic operation (substitute, linearize, transform, integrate by parts) per step, followed by at least one verification (dimensional check, limit check, sanity argument). Name the operation; "after some algebra" is not an operation. Multi-step leaps hide sign errors and dropped terms.

### 3. Derive the core equations

Emit each step into `T2_formalism.tex` with a LaTeX comment giving the step number and the operation. `templates/derivation_skeleton.tex` is the scaffold. Each step's output is a labeled equation that later work (the prototype track's reconciliation, the eventual paper) can reference. End with an explicit expression for each target observable.

### 4. Known-limit checks

For every core equation, switch off the new physics (or take a known limit) and verify the theory reduces to the reference result, such as a Stage 4 baseline. `python3 ${CLAUDE_PLUGIN_ROOT}/skills/theory-scaffold/scripts/limit_check.py <spec.json>` does symbolic right-hand limits (direction `+`) via SymPy, so for a two-sided claim check the left side by hand ($x/|x|$ passes against 1 at 0 but has no two-sided limit). With several variables in the spec's `limit` it takes iterated limits one variable at a time, which can pass although the joint limit does not exist, so for a joint-limit claim also check path dependence: a common scaling can miss it ($x^2y/(x^4+y^2)$ tends to 0 along every line through the origin but equals $1/2$ along $y=x^2$), so claim a joint limit only with an argument covering all paths. For qualitative or dimensional limits, write the limit and target explicitly.

This catches sign errors, dropped terms, coefficient errors (powers of 2 or pi) and assumptions missing from step 1. If a limit fails, the error is in the derivation or an unstated assumption. Find which; do not proceed until the limit passes, because a rationalized failure propagates silently.

### 5. Dimensional analysis

Identify governing dimensionless groups via Buckingham Pi. `templates/dimensional_analysis.md` has the worksheet and worked examples; `python3 ${CLAUDE_PLUGIN_ROOT}/skills/theory-scaffold/scripts/dimensional_audit.py <workspace>/artifacts/T2_formalism.tex` extracts equations from the LaTeX for an audit table. The groups say which parameters the prototype track should sweep, which experimental conditions access which regime, and whether a variable was miscounted (the Pi count equals variables minus the rank of the dimension matrix, which can be smaller than the number of base dimensions present).

### 6. Gray-box boundary (SciML only)

If the claim involves learned components, specify the boundary with `templates/graybox_boundary.md`: what physics prescribes, what is learned, and how each learned piece is validated standalone before coupling. Without per-component validation the loss cannot distinguish a theory error, a generalization failure and a preprocessing bug.

### 7. Write `artifacts/T1_theory.md`

The prose companion the user re-reads to remember what the theory says; it points into the `.tex` for detail. Sections: framework and assumptions; core result with physical interpretation; predicted form of each target observable; derivation outline with pointers to LaTeX sections; limits verified; dimensionless groups; gray-box spec if SciML; open questions. End it with the uncertainty block from `../_research-commons/scripts/uncertainty.py`: `## Weakest assumption` with the four fields.

### 8. Feed back, compile, lint, hand back

- Append a short note under Aim 2 in `07_architecture.md` (what the model predicts, which limits passed, what it changed about the aim) and, if `08_evidence.md` exists, update the MVE metric rows with the predicted form and expected effect size. Do not renumber or restructure either file.
- Run `bash ${CLAUDE_PLUGIN_ROOT}/skills/theory-scaffold/scripts/latex_compile_check.sh <workspace>/artifacts/T2_formalism.tex` and fix undefined references. Style-lint with `python3 ${CLAUDE_PLUGIN_ROOT}/skills/_research-commons/scripts/style_lint.py --strict <workspace>/artifacts/T1_theory.md`.
- Set `tracks.theory: done` in `_state.yaml` (do not touch `stages_completed`) and update `idea_canvas.md` sections C (theoretical rationale, assumptions) and D (Aim 2).

## Failure modes worth naming

- **Deriving theory the claim does not need.** A formalism that predicts nothing in the metric rows or Aim 2 success criteria is decoration. Return to the `## Theory track` decision in `07_architecture.md` instead of deriving on.
- **Leaping multiple steps because "the algebra is obvious."** This is where sign errors live.
- **Skipping the limit check because "the derivation is clean."** Clean derivations routinely have dropped factors; limit checks are cheap.
- **Implicit dimensionless groups.** Write them down even when they feel obvious; a mental list does not transfer to the prototype track.
- **Gray-box boundary without per-component validation plans.** A component that "learns what the physics does not" is unvalidated until you state what would falsify it in isolation.
- **Notation drifting from the community's.** The Stage 4 terminology map exists so reviewers can read the formalism.

## Worked domain notes

For relaxation, aging, memory or learning claims in soft matter (polymer networks, rheology, XPCS), read `references/soft-matter-examples.md` at step 1: the equations and assumptions to state first, the limits to check, the dimensionless groups, and the prototype stack. Detail lives in the science suite: invoke `science-suite:continuum-mechanics-and-rheology`, `science-suite:statistical-physics-hub` or `science-suite:science-hub`.

## Templates and scripts

- `templates/stepwise_derivation_protocol.md`: one-step-at-a-time discipline
- `templates/derivation_skeleton.tex`: LaTeX scaffold
- `templates/dimensional_analysis.md`: Buckingham Pi worksheet with worked examples
- `templates/graybox_boundary.md`: SciML boundary spec
- `scripts/dimensional_audit.py`: extracts equations from LaTeX for audit
- `scripts/limit_check.py`: SymPy-based symbolic limit verification
- `scripts/latex_compile_check.sh`: compile plus undefined-reference check

## Handoff

Return to the core: the next stage is Stage 8, [experiment-designer](../experiment-designer/SKILL.md), which reads the Aim 2 note and the updated metric rows. The orchestrator (`research-spark`) resumes where it left off. Stage 9 reads `T1_theory.md` and `T2_formalism.tex` if they exist. If a pilot or simulation is wanted, Stage 8's `## Pilot` can call [numerical-prototype](../numerical-prototype/SKILL.md), which takes `T2_formalism.tex` as the authoritative equation set; if code and LaTeX disagree, either the theory or the code is wrong, and finding out which is the point.
