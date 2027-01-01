---
name: landscape-scanner
disable-model-invocation: true
description: Stages 4 and 5 of the research-spark pipeline. Stage 4 grounds the candidate ideas in the literature with two passes, an orientation pass and an adversarial novelty search on 3 to 5 of the candidates. Stage 5 ranks them with hard rejection criteria and a weighted matrix and picks one primary idea plus one or two backups. Use after 03_candidates.md exists, or on phrases like "literature check", "novelty check", "has this been done", "is this already solved", "am I about to be scooped", "check for prior art", "what do people call this", "gap analysis", "find the gap", "which idea should I pursue", "rank my ideas", "pick the best research direction", "compare these candidates". Also use when a user has several research ideas and cannot choose.
---

# landscape-scanner

Stages 4 and 5. Two different jobs, two different roles. Stage 4 is a **Literature investigator** who tries to break each candidate with evidence. Stage 5 is a **Research strategist** who chooses among the survivors by rule, not by enthusiasm.

> For general research synthesis outside an active research-spark project, use `/lit-review`.

## Why two passes and a rule-based ranking
Searching only to confirm an idea finds papers that agree with it. The literature should also reveal opportunities, so Pass A learns the field's vocabulary and frameworks first, and Pass B then searches on purpose for evidence that a candidate is already done, rests on a false assumption, or cannot be carried out. Ranking by which idea feels exciting, or which is easiest, repeats the premature convergence the earlier stages avoided. Hard rejection comes before any score.

## Keep the roles apart
Re-read the input artifacts at the start of each stage and take that stage's role fresh. Do not defend the candidates you wrote in Stage 3. In Claude Code, run Pass B and Stage 5 each in a fresh sub-agent given only the artifacts (`01_primitives.md`, `02_map.md`, `03_candidates.md`, `04_landscape.md`), not the conversation. A sub-agent cannot spawn sub-agents: when this skill already runs inside one (the research-spark orchestrator), ask the parent to dispatch the reviewer, or run a separate artifact-only pass and log the override in `_state.yaml`.

## Stage 4: two-pass literature

### 1. Set the window and show the plan
No hard year cap and no source cap. Foundational literature is required alongside recent work, because a 2 to 3 year window misses older work that already addresses the idea. Write the span in the `Window:` line. Record the older literature sought on an exact `Foundational:` line giving the span and the query run. The Window is the overall span of all searches, so the foundational pass lies inside it: the Window start must be no later than the earliest Foundational year (`pre-2000` or `before 2000` means searched back to 2000, so `Window: 1990-2026` passes and `Window: 2005-2026` fails). Foundational means the span reaches back at least 10 years before the window ends (years in the query do not count); a field younger than that writes `Foundational: field begins YYYY; earliest work searched YYYY via `query``, with the earliest year 0 to 2 years after the start, the Window starting no later than it, and no year past the Window end (the same future-year rule applies to the ordinary span); if search cannot run, omit it and use the unavailable path. Show the search strings before running them; users often know the one review that matters. Search strategy and layers: `references/search_strategy.md`. For memory, aging, physical-learning, polymer-network or scattering candidates, build the terminology map from `references/soft-matter-vocabulary.md`, which also lists words that mean something else in other fields.

### 2. Pass A: orientation (30 to 60 minutes)
Do not read comprehensively. Produce three things in `04_landscape.md`: a terminology map (the user's word, the community's term, a source), the dominant frameworks and open controversies, and the standard evaluation methods and baselines with what each is judged on (for memory, aging or learning candidates include the field's controls as baselines: untrained, idle aging, scrambled order, conventional optimisation, so Stage 8 can use them). Name seminal works and reviews only with a locator or the word `unverified`. The community's terms feed Pass B, since absence under the user's own words often means a different vocabulary.

### 3. Pass B: adversarial novelty (60 to 120 minutes)
Take 3 to 5 candidates from `03_candidates.md`. Settle which in the main session, before any sub-agent starts, and pass it the ids: ask the user, and if they have no preference, choose for spread (different problems and operations, including the `(unconventional)` card), not for promise, which nothing has tested yet. Tell the user which cards were left out: they are unchecked, not rejected. For each, search for evidence that invalidates its novelty, assumptions or feasibility, using the community's terms and one adjacent-field phrasing. If a card revives an abandoned approach, find out why it was dropped and whether that reason is really gone. Record:
- **Verdict**: SOLVED (same problem, same regime, resolved), PARTIAL (resolved elsewhere or in part), OPEN (nothing close after the community's terms were tried), UNCLEAR (sources conflict or access was limited).
- **Closest work**: a table with locator, what they did, what remains different.
- **Gap type**: Empirical (evidence missing or inconsistent), Theoretical (theories cannot explain it), Methodological (current methods are fundamentally limited), Mechanistic (relationship known, cause unclear), Generalization (not validated under relevant conditions), Integration (knowledge is disconnected), Translational (established knowledge cannot be applied).
- **Why consequential**: a reason the gap matters. The absence of research is not a justification by itself.
- **Evidence against novelty, assumptions or feasibility**: what the search found, or `none found` with the strings tried.

Check a keyword hit against regime and measured quantity before calling it SOLVED (for soft matter the axes are listed in `references/soft-matter-vocabulary.md`). For a SOLVED or UNCLEAR candidate, say so plainly to the user; do not advance it silently. The optional deep mode (steelman notes, gap matrix, Reviewer 2 pass) is in `references/deep_scan.md`.

### 4. If search is unavailable
Write `UNVERIFIED: search unavailable` as the search tool, cite nothing from memory, list the strings to run and where, set every verdict to `UNCLEAR`, mark every table entry `unverified`, and write no URL or DOI anywhere (Sources reads `none: search unavailable`; the checker rejects a locator on this path). A wrong citation here carries into the argument and the proposal.

Open `Pass B` with a `Shortlist: C1, C2, C3` line; the blocks must match it, once each.

### 5. Check
`python3 ${CLAUDE_PLUGIN_ROOT}/skills/landscape-scanner/scripts/landscape_check.py --candidates <workspace>/artifacts/03_candidates.md <workspace>/artifacts/04_landscape.md` (`--candidates` is required, without it the script exits 2, and every Shortlist and Pass B id must be a `### C<n>:` card there; template: `templates/04_landscape.md`; `<workspace>` is the project folder holding `_state.yaml`). The checker is structural; a person still confirms each locator supports the claim attached to it. Then update the Weakest assumption block and commit Stage 4 (Final steps).

## Stage 5: rank and select (30 minutes)

### 1. Hard rejection first
For each candidate on the Stage 4 `Shortlist:` fill the table in `templates/05_selection.md`. All four columns are worded so that `yes` means the criterion fails: essential data inaccessible (yes: the data the test needs cannot be obtained), unacceptable ethics (yes: the work cannot be done ethically as framed), unresolved novelty (yes: Pass B verdict SOLVED, or UNCLEAR that cannot be resolved), cannot produce meaningful evidence (yes: no feasible observation would discriminate). Rejected is derived, not chosen: any `yes` means Rejected `yes`, and all `no` means Rejected `no`. The checker flags both mismatches. To reject on other grounds, mark the criterion that fails; if none fits, add a `- C<n> reason: ...` line under the table. A rejected candidate cannot be primary whatever its score; a high score never rescues it. A candidate whose Pass B verdict is SOLVED is never scored as a survivor, so it appears only as Rejected with Unresolved novelty `yes`; an ID missing from the Shortlist stays out of the table entirely (the checker flags it even as rejected); add it to the Shortlist via Stage 4 first.

### 2. Score the rest
Scores 1 to 5, weights 20 / 20 / 15 / 15 / 10 / 10 / 10 for significance, novelty, feasibility, testability, mechanistic depth, resource alignment, broader impact. Weighted /100 = sum(weight * score / 5). Bands: 80 and above Strong, 65 to 79 Promising, 50 to 64 Marginal, below 50 Weak. These are heuristics. To adapt them, declare the weights in the Scores header (`Significance (25)`, summing to 100) and a `**Bands.** Strong >=80, Promising 65-79, Marginal 50-64, Weak <50` line (one `>=` top band, ranges whose upper limit meets the band above, and a closing `<N` equal to the lowest lower bound), log why, and the checker recomputes with your values. Write a one-line reason per score (`- C1 novelty: ...`, every candidate and criterion) that cites Stage 4 evidence, and keep the novelty score consistent with the Pass B verdict. Fill every hard-rejection cell with exactly `yes` or `no`.

### 3. Select
Choose the highest-scoring non-rejected candidate as primary, plus one or two distinct backups. Each needs a Pass B verdict of PARTIAL or OPEN: a blank, SOLVED or UNCLEAR verdict is not eligible (UNCLEAR means retry the search). If Stage 4 recorded `search unavailable`, every verdict is UNCLEAR, so do not rank: the checker stops with a finding. Retry the search and rerun Stage 4; there is no override, because a ranking built on unverified novelty would carry into the proposal. If the primary is not the top score, write an `**Override reason.**` line and say why. Name the weakest assumption of the primary in the shared block.

### 4. Check
`python3 ${CLAUDE_PLUGIN_ROOT}/skills/landscape-scanner/scripts/rank_ideas.py --landscape <workspace>/artifacts/04_landscape.md <workspace>/artifacts/05_selection.md` (`--landscape` is required; without it the script exits 2) ties every candidate to the Stage 4 Shortlist and Pass B verdicts, recomputes every total with the declared weights and bands, flags mismatches, out-of-range scores, an incomplete rejection table and a hard-rejected or missing primary, and prints the ranking.

### 5. When too few candidates survive
A passing portfolio needs one primary plus one viable backup (not rejected, not SOLVED). Never invent a backup or soften a rejection to reach two. If fewer survive (all or mixed SOLVED, or several UNCLEAR because search was unavailable), stop and tell the user: return to Stage 3 to add candidates, then rerun Stage 4 Pass B on them, or rerun Stage 4 when search is available. Do not append 5 to `stages_completed`. A SOLVED candidate narrowed to a residual gap becomes a revised candidate: add it to `03_candidates.md` under a new id, put it on the Shortlist, recheck it in Pass B, and only then score it. If the Shortlist already has five, it takes the place of the SOLVED candidate, which stays in `03_candidates.md`; name that candidate and its closest work in the new Pass B block.

## One declaration per item
Both checkers require exactly one of each required heading, field and line (Search tool, Window, Foundational, Shortlist, each candidate block and its Verdict, Gap type, Why consequential, Closest work, Evidence, the Read-past-abstract line, and in 05 each table, the Bands line, each score reason, Primary, each Backup slot and the Override reason). Comments and fenced code blocks are examples, not declarations: a heading, field or card id inside one does not count, in 03, 04 or 05, and a comment or fence that never closes is a finding. Source numbers are plain integers (`1.`, not `01.`) and every number on the `Read past the abstract:` line must be in the list (or write `none`). A second, conflicting copy is a finding and is never read as the "first wins" value; edit the artifact instead of appending a correction.

## Exit gate
Stage 4: a verdict with evidence for every shortlisted candidate, a gap type and a consequence line, every source located or marked `unverified`, the user told plainly about any SOLVED verdict; it closes on its own, before any ranking. Stage 5: a primary and at least one distinct backup that pass `rank_ideas.py`.

## Failure modes
- Reading to confirm. Pass B counts only when it looked for the disconfirming paper.
- Accepting OPEN on the user's words alone. Retry with the community's terms.
- A gap justified only by absence. Add the consequence or drop the gap.
- Citing from memory or from titles. Locator or `unverified`, always.
- Scoring by excitement or ease. Hard rejection first; justify each score with evidence.
- Letting the artifact become a literature review. Pass A is orientation; depth belongs to the deep mode.

## Final steps
Each stage commits separately; neither appends the other's number.
- **Stage 4**, after `landscape_check.py` passes: record verdicts and the shortlist in `idea_canvas.md` section B (existing knowledge, evidence challenging the gap, supporting literature); in `_state.yaml` add 4 to `stages_completed` if it is not already listed, set `current_stage: 5`, and refresh `top_uncertainty` from the 04 Weakest assumption.
- **Stage 5**, after `rank_ideas.py` passes: update `idea_canvas.md` section B from the primary (working title, target phenomenon, limitation, consequence, specific gap); in `_state.yaml` add 5 to `stages_completed` if it is not already listed, set `current_stage: 6`, set `primary_idea` (for example `C2`; backups stay in `05_selection.md`), and refresh `top_uncertainty` from the primary's Weakest assumption.

Files: `templates/04_landscape.md`, `templates/05_selection.md`, `scripts/landscape_check.py`, `scripts/rank_ideas.py`; soft-matter search terms: `references/soft-matter-vocabulary.md`; deep mode: `references/deep_scan.md`, `templates/steelman_note.md`, `templates/gap_matrix.md`, `scripts/dedupe_refs.py`, `scripts/bib_to_steelman.py`.

## Handoff
Stage 6 reads `05_selection.md` (primary and backups) and the Pass B block of the primary. Next: `../falsifiable-claim/SKILL.md`.
