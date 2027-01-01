# Concept note assembly

Run at the core-completion checkpoint, only after `python3 ${CLAUDE_PLUGIN_ROOT}/skills/research-spark/scripts/workspace_check.py <workspace>` exits 0 (every stage checker, an empty `stale:` and the Stage 9 gate, so no unresolved fatal flaw in `09_review.md`). It turns `01_primitives.md` through `09_review.md` (plus `T1_theory.md`, `T2_formalism.tex` and `T3_prototype.md` when those tracks ran) into `proposal_draft.md`, a 2 to 3 page, literature-informed research concept note. It is not a grant proposal, and the note says so on its first line; for the full proposal the user runs `research-suite:research-proposal`, which reads this workspace.

## Why reverse-order drafting

Write the part the reader cares about most first, and make the rest serve it. Writing the background first produces a literature summary that points nowhere. Drafting aims first keeps every paragraph accountable to an aim.

## Order of drafting

1. **Aims**, from `07_architecture.md`. One declarative sentence per aim, each with its hypothesis or proposition and its failure condition (`Refuted if`, `Fails if`, or evaluation criteria). Check the dependency check: a negative Aim 1 must not kill the project.
2. **Evidence and Methods**, from `08_evidence.md` (claim-to-evidence matrix, design table, pilot) and the track artifacts if they ran. Every method traces to an aim; every aim has the evidence that would support it and the evidence that would refute it.
3. **Risk**, from `09_review.md`: the accepted major and minor objections, the premortem's cheapest early signals, the kill switch and the bottleneck routes. State what remains uncertain.
4. **Background and gap**, from `04_landscape.md` and `06_argument.md`: context, limitation, consequence, knowledge gap, central insight. Cite only sources that carry a locator; carry `unverified` flags through, never upgrade them.
5. **Opening paragraph**, written last: the seven-sentence pitch from `06_argument.md`, revised to match the finished aims. Open with the central insight, not with a method.

## Concept note structure

> *Preliminary concept note, not a grant proposal.*
> **Working title** (canvas B)
> **Pitch** (7 sentences)
> **Background and gap** (with gap type and why it is consequential)
> **Central insight** (why the approach should work)
> **Aims** (table: aim, question, hypothesis or proposition, success criteria, failure condition)
> **Minimum viable evidence** (the claim-to-evidence matrix, shortened, plus the pilot)
> **Risks and alternatives** (from the review, with the decision: proceed, refine, pivot or abandon)
> **Next concrete action** (the one with the most information gain per effort)

Fill `idea_canvas.md` sections B to I from the same artifacts before drafting; the canvas is the checklist, the artifacts are the source.

## Write for a reader who never saw the pipeline

The note is read by a busy scientist, not by the next stage. Blind reviews of earlier runs scored the ideas well but marked the prose down for leaking internals.

- No pipeline vocabulary or identifiers: no "Stage 4", candidate IDs (C3), fragment IDs (F2, K1), file names (`04_landscape.md`), "backup card" or "Pass B". Say what the thing is ("the second-ranked idea, X").
- Spell out each abbreviation and statistical shorthand once, or drop it.
- 2 to 3 pages is a ceiling, about 1,200 words. A longer note means material belongs in the artifacts, not the note. Trim before asking for more room.
- The first paragraph answers the user's own question from their notes (is there a project here, and which one). Do not bury it in Background.
- The pitch is at most one short paragraph of plain sentences, not a chain of clauses.

## Exit gate

The note names no stage, ID or artifact file. It is at most about 1,200 words. Every aim has a failure condition. Every claim in the Aims has matching evidence in the matrix. Every paragraph traces to an aim (line-of-sight check). Every citation has a locator or an `unverified` flag. The pitch was written last from the finished aims. Run `../scripts/style_lint.py --strict` on `proposal_draft.md`.

Then record `core_complete: true` in `_state.yaml` and ask whether to stop or extend. The theory and prototype tracks and Stage 8's detailed plan mode are entered by reopening the stage that calls them (Stage 7 for theory, Stage 8 for the prototype pilot or detailed plan). Feed their results back into 07, 08 and 09, set `core_complete: false` while they run, and repeat Stages 7 to 9, the whole-workspace check (`workspace_check.py` exits 0) and this assembly before the note uses any track result.

## Two-day concept sprint (default time budget, about 12 hours)

A starting budget, not a limit. Complex topics need more time for literature verification and feasibility testing; log any overrun.

| Day | Step | Stage | Time |
|---|---|---|---|
| 1 | Raw thought decomposition | 1 | 20 min |
| 1 | Conceptual relationship mapping | 2 | 30 min |
| 1 | Candidate idea generation | 3 | 40 min |
| 1 | Literature orientation (Pass A) | 4 | 60 min |
| 1 | Adversarial novelty search (Pass B) | 4 | 120 min |
| 1 | Idea scoring and selection | 5 | 30 min |
| 2 | Scientific argument construction | 6 | 40 min |
| 2 | Research questions and aims | 7 | 60 min |
| 2 | Methodology and evidence mapping | 8 | 90 min |
| 2 | Feasibility assessment | 7-8 | 45 min |
| 2 | Adversarial review | 9 | 60 min |
| 2 | Concept note synthesis | assembly | 60 min |
| 2 | Final refinement | assembly | 30 min |

If time is short, protect Stages 4 and 9: skipping the adversarial novelty search and the review is how a feasible but already-done idea reaches the funding panel.
