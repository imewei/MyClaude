---
name: premortem-critique
disable-model-invocation: true
description: Stage 9 of the research-spark pipeline, adversarial review and refinement. Attacks the whole core (01-08, plus T1/T2/T3 if they exist) from eight reviewer perspectives (domain expert, novelty skeptic, theorist, methodologist, statistician, feasibility, funding, impact), grades every objection fatal, major or minor, and forces fatal flaws to be fixed in the earlier artifact (research question, literature search, design) before the concept note is built. Also writes the premortem, the $100k kill switch and the bottleneck route per aim. Use whenever the user says "poke holes in this", "reviewer objections", "what would kill this", "do a premortem", "stress-test the proposal", "is this fundable", "play devil's advocate", "find the fatal flaw", "red-team my idea", "poke holes in my beamtime plan", "what could go wrong at the beamline", or after Stage 8 completes. Success is that an earlier artifact changed, not that the review reads well.
---

# premortem-critique

Stage 9, role: Adversarial reviewer. Runs after [Stage 8](../experiment-designer/SKILL.md) and writes `artifacts/09_review.md`. Time box: 60 min.

## Why this stage exists

A solo researcher has no hostile panel. Defensive prose in a proposal ("we will control for confounds") hides a flaw without removing it, and a reviewer finds it anyway. This stage finds the flaws while changing the idea is still cheap, and it counts as done only when a fatal flaw has been fixed upstream. If no earlier artifact changed, either the idea was unusually sound or the review was soft; say which, with evidence.

## Inputs

Read `01_primitives.md` to `08_evidence.md`. Read `T1_theory.md`, `T2_formalism.tex` and `T3_prototype.md` only if they exist; do not invent failure modes for tracks that were skipped.

## Workflow

### 1. Take the adversarial role fresh

Re-read the artifacts as if someone else wrote them, and do not defend earlier stages. In Claude Code, run the eight prompts in `../_research-commons/templates/reviewer2_persona.md` in fresh sub-agents given only the artifacts, so none of them anchors on the author's reasoning.

### 2. Run the eight perspectives

Domain expert (is this problem genuinely important?), Novelty skeptic (has this already been done?), Theorist (is the conceptual foundation sound?), Methodologist (can the methods answer the question?), Statistician (will the evidence support the conclusions?), Feasibility reviewer (can this realistically be completed?), Funding reviewer (why invest now?), Impact reviewer (what changes if it succeeds?). Each perspective reports its single most damaging objection, naming the row or sentence it attacks. Grade it with the severity rubric in `../_research-commons/templates/hostile_self_audit.md`: fatal (the idea or primary claim cannot stand as written), major (the plan fails or is rejected without a change), minor (weakens but does not change the plan).

### 3. Resolve, fatal first

Every objection gets one resolution: a scope change, a named validation step, `loop-back to stage N`, or `accepted risk` (never for fatal). For a fatal flaw, first write the loop-back as a `pending:` record under `## Loop-backs` in `09_review.md`, and mark the re-entered stage and every later artifact `stale:` in `_state.yaml` (keep the old file as `NN_name.v1.md`, set `core_complete: false`, as `research-spark` requires), then edit the earlier artifact itself: rewrite the research question or the candidate choice (05_selection.md), rerun the literature search that missed the prior work (04_landscape.md), or change the claim or design (07_architecture.md, 08_evidence.md). Record each edit under `## Loop-backs` with the file and what changed. A sentence in the concept note does not count. After the edit, re-run the perspective that raised it; write `none unresolved` under `## Fatal flaws` only if it no longer applies. If a fatal flaw survives the edit, name the loop-back target there and stop.

### 4. Premortem

Assume the project failed two years on and write a past-tense narrative (months, incidents, the ignored first sign), seeded with the fatal and major objections. Cluster the failure modes by root cause (theoretical error, measurement artifact, scale or resource limit, external dependency, timeline mismatch), at least two clusters. Name the cheapest diagnostic that would show each cluster brewing in month 1 or 2, and turn each into a milestone or an edit in 07 or 08, recorded in the `Change made` column. Structure and a worked example: `templates/premortem_template.md`. For beamtime-limited in situ work the diagnostic must run before the allocation or in its first shift, not in month 1 or 2; clusters, diagnostics and edits: `references/beamtime-premortem.md`.

### 5. Kill switch and bottleneck route

Kill switch: given $100k and three months to disprove the primary claim, what would you run? Fold it into the claim's refutation or failure condition in 07_architecture.md, or say it is unresolved. Bottleneck route: for each aim write "if X fails, pivot to Y, which relaxes assumption Z", naming a real fallback and the assumption it relaxes.

### 6. Decide

`Proceed | Refine | Pivot | Abandon`, the highest-priority uncertainty (the unknown whose resolution most changes the plan), and the next action with the greatest information gain for the least effort. Pivot means return to the backup in 05_selection.md; Abandon means log the reason and stop.

### 7. Write and check
Fill `templates/review_template.md` into `<workspace>/artifacts/09_review.md`, delete the instruction lines, and end with the `## Weakest assumption` block. `## Fatal flaws` is exactly `none unresolved`, or one `- loop-back to stage N: flaw` bullet per open flaw. `## Loop-backs` records each changed earlier artifact as `- done: Stage N, 0N_name.md: what changed` once the file is edited, or `- pending: ...` while it is not. `## Decision` has exactly one `- Decision:` line. Run from anywhere (`<workspace>` is the project folder holding `_state.yaml`):
```bash
python3 ${CLAUDE_PLUGIN_ROOT}/skills/premortem-critique/scripts/review_check.py --architecture <workspace>/artifacts/07_architecture.md --selection <workspace>/artifacts/05_selection.md <workspace>/artifacts/09_review.md
python3 ${CLAUDE_PLUGIN_ROOT}/skills/_research-commons/scripts/style_lint.py --strict <workspace>/artifacts/09_review.md
# run the --gate command only after step 9 has recorded Stage 9 and top_uncertainty in _state.yaml
python3 ${CLAUDE_PLUGIN_ROOT}/skills/premortem-critique/scripts/review_check.py --gate --architecture <workspace>/artifacts/07_architecture.md --selection <workspace>/artifacts/05_selection.md --state <workspace>/_state.yaml <workspace>/artifacts/09_review.md
```
The first run checks structure, so a review with an open fatal flaw or a Pivot or Abandon decision can still be saved. `--gate` additionally fails (findings prefixed `gate:`) while a fatal flaw is unresolved, any loop-back record is `pending`, or the decision is Pivot or Abandon; only a `--gate` pass makes the project eligible for the concept note. `--architecture` requires the `## Bottleneck route` to be the review's covered-aims list: one `- Aim N:` line for every aim in 07's Aims table and none for an aim 07 lacks. Every review needs exactly one `Primary idea: C<n>` line in its header block (before the first `##`), and `--selection` requires that id to equal the Stage 5 `**Primary.**`; the route may not repeat an aim, and 07 may not list one twice. With `--state`, `--gate` reads `_state.yaml` through the strict loader (`../_research-commons/scripts/state_io.py`) and also fails unless it describes a finished core: `schema` the integer 2, a non-empty `idea_slug`, `current_stage` 9, `stages_completed` exactly 1-9, `stale: []` present and empty, `primary_idea` exactly one id equal to the Stage 5 primary, a boolean `core_complete` (`proposal_draft.md` must exist when true), `tracks` limited to theory and prototype with pending, done or `skipped (reason)` and the output files of any done track, `overrides` a list, `last_updated` ISO-8601, and `top_uncertainty` equal to the review's `Highest-priority uncertainty` line. The pass message lists anything it did not check. State contract: required keys are `schema`, `idea_slug`, `current_stage`, `stages_completed`, `core_complete`, `primary_idea`, `stale` (present, `[]`), `tracks` (a mapping; `{}` means no track has started) and `top_uncertainty`; optional keys are `overrides` (absent reads as none; if present it is a list, so write `[]` or omit it, never a bare `overrides:`) and `last_updated` (absent is fine; if present ISO-8601). A bare `key:` is null and fails every typed key. Quoted values decode `\"`, `\\`, `\n`, `\t` (double quotes) and `''` (single quotes), so a saved value with inner quotes equals the review text. Only live text counts: sections, fields and ids inside HTML comments or fenced blocks (in the review, 05 or 07) are ignored, an unclosed comment or fence is a finding, and the Stage 5 primary is read from the `## Portfolio` section of 05 alone. Each required heading and field appears exactly once. Each Aims row in 07 needs a parseable `Aim <number>` id, and the review's `Highest-priority uncertainty` line appears exactly once. The whole-workspace check is `python3 ${CLAUDE_PLUGIN_ROOT}/skills/research-spark/scripts/workspace_check.py <workspace>`.
### 8. Optional: one-page summary and external critique

If the user will send the idea outside the group, read the template `../_research-commons/templates/onepage.md` (never edit it) and write the summary from the resolved artifacts to `<workspace>/artifacts/09_onepage.md`. For a cold read, run the eight prompts again against the one-page summary alone and answer each critique with accept, acknowledge or rebut; leave unanswered critique listed as residual risk.

### 9. Update the canvas and state, then hand off
Update `idea_canvas.md` section H (the strongest argument against novelty, significance, methodology and feasibility, and the evidence that resolves each) and section I (decision, highest-priority uncertainty, next action); refresh sections F-G if feasibility or risk changed. In `_state.yaml` add 9 to `stages_completed` if it is not already listed once the structural `review_check.py` run passes, set `current_stage: 9`, and copy the `## Decision` line `Highest-priority uncertainty:` of `09_review.md` into `top_uncertainty` (the gate compares them), and write `primary_idea` as the single Stage 5 id. Then, once `stale:` is empty (after a loop-back, hand back for the ordered reruns and clear each entry after its checker passes), run the `--gate` command from step 7. Do not set `core_complete`; the orchestrator owns it.
Hand back to the orchestrator (`research-spark`) to assemble the concept note with `../_research-commons/templates/proposal_assembly.md` only when the whole-workspace check passes (`research-spark/scripts/workspace_check.py <workspace>` exits 0; `review_check.py --gate` is one part of it). On an open fatal flaw, hand back for the loop-back. On Pivot or Abandon, record the decision, hand back, and stop without assembling or setting `core_complete`.
## Failure modes

- **Soft reviewers.** "Interesting work, a few questions" means the calibration is off; use the harsher prompt in the persona file. Cheap skepticism now beats expensive skepticism later.
- **Everything graded major.** If nothing is fatal, check each perspective once more against the rubric examples; honest "none" is allowed, a reflex "none" is not.
- **Defensive resolution.** A resolution that adds words but changes no artifact is not a resolution.
- **Repeating earlier checks.** Test the plan as a whole; do not restate the Stage 7 feasibility screen or the Stage 8 falsifiability check.

## References

- `templates/review_template.md`, `templates/premortem_template.md`, `scripts/review_check.py`
- `references/beamtime-premortem.md`: failure clusters for beamtime-limited in situ work; open it at Stage 9 step 4 when the plan depends on synchrotron scattering
- Shared: `../_research-commons/templates/hostile_self_audit.md`, `reviewer2_persona.md`, `onepage.md`
