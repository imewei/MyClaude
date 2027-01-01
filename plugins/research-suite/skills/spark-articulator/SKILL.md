---
name: spark-articulator
disable-model-invocation: true
description: Stages 1-3 of the research-spark pipeline. Turns sparse, disconnected or fragmentary notes into a portfolio of 5-10 competing candidate research ideas by decomposing them into knowledge primitives with epistemic tags, mapping the relationships between them, and applying ten intellectual operations, without searching any literature and without converging on one problem statement. Use whenever the user shares scattered notes, "I have a pile of observations", a rough idea, odd results, half-formed questions, or asks to brainstorm research directions, "what could this become", "what could I do with this", "help me find a good research question", "I had this thought about...", "rough idea:", "what if we could...", "I've been wondering whether...", or "I'm stuck on where to start", including rheology, scattering or beamtime notes ("turn these notes into a research question", "what could these data mean"). Also the entry point when the orchestrator advances to Stage 1, 2 or 3. Anything the notes do not contain is reported as an empty category, which is a finding.
---

# spark-articulator

Stages 1, 2 and 3. Sparse notes go in; a portfolio of competing ideas comes out. The stage does no literature work and picks no winner: ranking is Stage 5, after Stage 4 has grounded the candidates.

## Why divergence first

A single early problem statement is the fastest way to a feasible but uninteresting project: the first framing hides every better one, and later stages then polish it. Interesting ideas tend to sit in the relations between fragments, not inside any one of them, and they need several rivals to be seen. So this skill widens the field in three controlled steps and defers every choice. It never searches: reading papers now would pull the ideas toward whatever the loudest papers say, and Stage 4 is where that check belongs, with a protocol.

## Rules for all three stages
- Never invent a fact, dataset, effect size, mechanism or citation. When a step needs something the notes lack, mark it Unknown, list it as an empty category, or put it under a card's Evidence required. At most three targeted questions to the user; then proceed.
- Running several stages in one conversation: at the start of each, re-read its inputs and take that stage's role fresh. Do not defend the earlier stage's output.
- Soft-matter, rheology or scattering notes: read [references/soft-matter-examples.md](references/soft-matter-examples.md) for the questions to ask (specimen history, run order, controls, replicates) and seeds for the ten operations.
- Artifacts go in `artifacts/`. Time boxes are defaults; overriding one needs a logged reason in `_state.yaml`.
- `<workspace>` is the project folder holding `_state.yaml`. Check each artifact from anywhere (exit 0 pass, 1 findings, 2 usage) and fix findings before the exit gate:
  ```bash
  python3 ${CLAUDE_PLUGIN_ROOT}/skills/spark-articulator/scripts/spark_check.py --stage 1 <workspace>/artifacts/01_primitives.md
  python3 ${CLAUDE_PLUGIN_ROOT}/skills/spark-articulator/scripts/spark_check.py --stage 2 <workspace>/artifacts/02_map.md --primitives <workspace>/artifacts/01_primitives.md
  python3 ${CLAUDE_PLUGIN_ROOT}/skills/spark-articulator/scripts/spark_check.py --stage 3 <workspace>/artifacts/03_candidates.md --primitives <workspace>/artifacts/01_primitives.md --map <workspace>/artifacts/02_map.md
  ```

## Stage 1: decompose into knowledge primitives (15-20 min, role: knowledge organizer)
1. Ask for everything: intuitions, odd observations, data on hand, failed attempts, questions. A one-sentence idea is not enough input; fragments carry the mechanism and data clues a sentence drops. If nothing more exists, finish Stage 1 and say so. Stop there, and ask for more source material, only if the recorded fragments cannot support Stage 2's cross-category link and three directions grounded in the notes; otherwise continue to Stage 2 only if the request covers it.
2. Split the dump into fragments, one row each, **in the user's words**: no editing, no merging, no tidying.
3. Give each fragment one category and one status. Categories: Observation, Problem, Mechanism, Assumption, Contradiction, Opportunity, Resource, Unknown. Status: fact, observation, inference, speculation. Category questions and wording cues: [references/operations.md](references/operations.md). Ask for the status when the user did not give it; if they cannot say, use `speculation`.
4. List the empty categories with what each absence implies (no Mechanism: an observation-led idea; no Resource: nothing yet to test with; no Problem: a solution looking for one). This is a finding, not a defect; do not fill the gap.
5. Write the single most consequential unknown in one line.

Artifact: `artifacts/01_primitives.md` from [templates/01_primitives.md](templates/01_primitives.md). Sections: `## Fragments` (table `ID | Fragment | Category | Status`, IDs F1, F2, ...), `## Empty categories`, `## Most consequential unknown`.
Exit gate: every row has a valid category and status; empty categories are listed or `none`; the unknown is one line; wording is the user's; the checker passes.

## Stage 2: conceptual relationship map (20-30 min, role: conceptual synthesizer)
Grouping fragments is not enough. Connect them pairwise and look at what the connections reveal.
1. Link fragments by relation: causal, conditional, contradicts, complements. Give each a one-line why drawn from the notes. Include at least one link across two categories and, where the notes allow, one `contradicts`.
2. Scan for tensions and tag each: unexplained anomaly, conflicting assumption, boundary condition, missing mechanism, cross-domain transfer. If the notes describe a trade-off, ask whether the physics imposes it or only the protocol or measurement does, and what would tell the two apart.
3. Name 3 or more directions D1, D2, ... (unique ids), each citing the F-ids and the relation it grew from. Cite it as `causal F2 to F1`: the pair and relation type must be a row of your Relations table, and causal or conditional keep the table's From to To order (contradicts and complements may use `and`). Add the row first if the direction needs one. Directions are places to look, not research questions yet.

Artifact: `artifacts/02_map.md` from [templates/02_map.md](templates/02_map.md). Sections: `## Relations` (table `From | Relation | To | Why`), `## Anomalies and tensions`, `## Directions`.
Exit gate: at least one cross-category relation, 3 or more directions each tied to F-ids and to a row of the Relations table, every F-id resolves to Stage 1, checker passes with `--primitives`.

## Stage 3: competing candidate ideas (30-45 min, role: creative scientist)
Generate 5 to 10 candidates and keep them all. Apply the ten operations (Challenge, Explain, Extend, Integrate, Transfer, Simplify, Generalize, Reframe, Predict, Intervene); the table with each operation's question is in [references/operations.md](references/operations.md). One operation per card.
1. Use the directions and tensions as seeds. Each card cites the F-ids it grows from, so no card floats free of the notes; it may also name its direction in the Fragments field (`F2, F5; D1`), and the checker verifies that D-id against the map.
2. Use at least 4 different operations. Include a card that challenges or reframes a dominant assumption, and one plausible but unconventional card with `(unconventional)` in its title.
3. If the user already has a favorite idea, make it one card and write rivals beside it. If the notes start from a capability (an instrument, a method, a dataset), write cards for different questions it could answer, each with its Problem stated as a proposal; an idea with no problem behind it is a tool looking for a use.
4. Write each insight as a proposal, not a fact. Evidence required names the observation or comparison that would support or refute it, with no invented data. If the notes are too thin for 5 grounded cards, ask the user for more fragments instead of padding.
5. Do not rank, score or select. The portfolio note says in one line which problems the cards cover and what they leave out, and names no favorite: a preference stated before the literature check steers the search.

Artifact: `artifacts/03_candidates.md` from [templates/03_candidates.md](templates/03_candidates.md). Cards `### C<n>: <title>` with bold fields `**Operation.**`, `**Problem.**`, `**Insight.**`, `**Contribution.**`, `**Evidence required.**`, `**Greatest uncertainty.**`, `**Fragments.**`; then `## Portfolio note`.
Exit gate: 5 to 10 cards, 4 or more distinct operations, one Challenge or Reframe card, one `(unconventional)` card, no selection made, checker passes with `--primitives`.

## Failure modes
- **Tidying the user's words** in Stage 1. A merged fragment loses the odd detail that often holds the idea.
- **Quiet convergence.** Three cards that are the same question in different words. Each card needs a different operation or a different problem.
- **Searching "just to check".** A lookup now anchors the portfolio. Put the question under Evidence required for Stage 4.
- **Filling an empty category** to look complete. The gap is the output.

## Final step
At the end of each stage, after its checker passes, update `_state.yaml`: add that stage's own number to `stages_completed` if it is not already listed (Stage 1 adds 1, Stage 2 adds 2, Stage 3 adds 3, never a later one; a re-run never lists a number twice) and set `current_stage` to the next stage (2, 3, then 4). Set `top_uncertainty` from `## Most consequential unknown` in `01_primitives.md`. Update `idea_canvas.md` section A (fragments, relations, directions); when Stage 3 ends, also write the candidate list (`C1: title`, unranked) into section B's working title. If the user stops after Stage 1 or 2, record that stage and stop.

Next: [../landscape-scanner/SKILL.md](../landscape-scanner/SKILL.md), which reads `03_candidates.md` and `01_primitives.md` (the Resource and Unknown rows tell it what the user can and cannot test).
