---
name: research-spark
description: Orchestrator for a research idea discovery, development and validation pipeline. Turns sparse, fragmentary, even disconnected notes into a literature-informed 2-3 page research concept note through nine stages that expand the idea space before narrowing it (decompose, relationship map, competing candidate ideas, two-pass literature, ranking, scientific argument, research architecture, minimum viable evidence, adversarial review). Optional theory and prototype tracks plug in for formalizable systems. Triggers on phrases like "work on my idea about X", "here are my notes, what could this become", "I have a pile of observations and no direction", "turn this into a research question", "refine this research spark", "which of my ideas is worth pursuing", "walk this idea through research-spark", "continue the project on Y", or "back to the X work". Also the single entry point for any one piece of the pipeline on its own, for example "has this been done / novelty check / literature gap", "rank my ideas / which should I pursue", "what is my research question / specific aims / central insight", "what evidence would convince a skeptic / design the pilot", "poke holes in my plan / premortem / is this fundable", "derive the equations", "prototype the model". It works out from the request which stage is needed, jumps straight there, enforces the artifact contract and keeps state; the specialist stage skills are not listed separately. Not for refereeing someone else's manuscript (scientific-review).
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` targets below
> are mostly slash-only (`disable-model-invocation: true`), so the Skill tool will not fire those. Load one by
> reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md`; Claude Code
> substitutes that variable with this plugin's install directory. A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# research-spark

The only registered entry point for the research idea pipeline. The seven specialist skills (spark-articulator, landscape-scanner, falsifiable-claim, experiment-designer, premortem-critique, and the optional theory-scaffold and numerical-prototype) are sub-skills: they are not offered to the model or listed in the plugin, and are loaded here by Read. This skill reads the request, detects or jumps to the stage, loads the specialist, enforces the artifact contract and keeps state.

**Speak in plain terms.** Users need not know the stage numbers. Say what is being done ("checking novelty against the literature", "attacking the plan as a reviewer would"), and use a stage number or artifact name only when the user asks or when naming a file.

The principle: expand the idea space before narrowing it, and narrow it before investing heavily. Converging on one problem statement too early yields a feasible but uninteresting proposal, so the first three stages diverge on purpose and the choice of idea waits for literature evidence.

## The nine stages

| Stage | Name | Skill | Artifact | Role |
|---|---|---|---|---|
| 1 | Decompose into knowledge primitives | [spark-articulator](../spark-articulator/SKILL.md) | `01_primitives.md` | Knowledge organizer |
| 2 | Conceptual relationship map | spark-articulator | `02_map.md` | Conceptual synthesizer |
| 3 | Competing candidate ideas | spark-articulator | `03_candidates.md` | Creative scientist |
| 4 | Two-pass literature (orientation, adversarial novelty) | [landscape-scanner](../landscape-scanner/SKILL.md) | `04_landscape.md` | Literature investigator |
| 5 | Rank and select | landscape-scanner | `05_selection.md` | Research strategist |
| 6 | Scientific argument (7 components) | [falsifiable-claim](../falsifiable-claim/SKILL.md) | `06_argument.md` | Scientific writer |
| 7 | Research architecture (aims, feasibility) | falsifiable-claim | `07_architecture.md` | Methodologist |
| 8 | Minimum Viable Evidence | [experiment-designer](../experiment-designer/SKILL.md) | `08_evidence.md` | Methodologist |
| 9 | Adversarial review and premortem | [premortem-critique](../premortem-critique/SKILL.md) | `09_review.md` | Adversarial reviewer |

After Stage 9 passes and `scripts/workspace_check.py <workspace>` exits 0 (it re-runs every stage checker across artifacts and requires an empty `stale:` and the Stage 9 gate), the orchestrator assembles `proposal_draft.md`, the concept note, using `../_research-commons/templates/proposal_assembly.md`, then sets `core_complete: true`. Stopping there is a complete result.

**Optional tracks** (unnumbered, never entered unprompted; an explicit request is enough): [theory-scaffold](../theory-scaffold/SKILL.md) from Stage 7 when an aim is to explain a mechanism or build a model of a formalizable system (`T1_theory.md`, `T2_formalism.tex`); [numerical-prototype](../numerical-prototype/SKILL.md) from Stage 8 as the pilot, which needs `T2_formalism.tex` (`T3_prototype.md`, `code/`). Track results flow back as notes in 07, 08 and 09; they never renumber a stage.

Artifact names are canonical: specialists write to these paths, and the stop hook and downstream stages read them by path.

## Routing

```
What triggered the invocation?
+-- Notes, hunches or a pile of observations, no artifacts   --> Stage 1
+-- Resuming ("back to X")                                   --> read _state.yaml, summarize, ask continue or jump
+-- Stage N complete, N < 9                                  --> verify N's artifact, update the canvas, load N+1
+-- Stage 9 complete, workspace_check.py exits 0             --> assemble proposal_draft.md, set core_complete
+-- Stage 9 saved with a fatal flaw, Pivot or Abandon        --> do not assemble; loop back to the stage it names
|                                                                (mark that stage and later ones stale first), or stop on Abandon
+-- Anything else (a stage or track by name or intent)       --> "Jumping in from a request" below
```

**Inputs each stage needs.** 2 needs 01. 3 needs 01, 02. 4 needs 03. 5 needs 03, 04. 6 needs 01 (fragments, for F-id citations), 03 (the primary's card), 04 (its verdict, baselines and sources) and 05. 7 needs 04 (terminology), 06 and, when a feasibility result promotes a backup, 05. 8 needs 04 (baselines), 06, 07. 9 needs 01 to 08 (and T1 to T3 if they exist). The prototype track needs `T2_formalism.tex`. Starting a stage without its input is cargo-culting the pipeline: name the missing stage and offer to run it.

**Stage 4 can stop an idea.** A SOLVED verdict means the candidate is already done in the literature: drop it, or narrow it to its residual gap in Stage 5 (re-checked in Pass B before scoring); never carry it forward as the primary. If fewer than a primary plus one viable backup survive Stages 4 and 5 (all SOLVED, a SOLVED and UNCLEAR mix, or no search so nothing ranks past UNCLEAR), go back to Stage 3 for new candidates in the new vocabulary, or to Stage 4 once search is available. Never invent a backup. Stage 4 commits on its own (`stages_completed` gains 4); Stage 5 commits the primary.

**Loop-backs are real work.** When Stage 9 names a fatal flaw, the earlier artifact changes (the research question in 07, the search in 04, the design in 08), and the change is logged as a `done:` record under `## Loop-backs` in `09_review.md` (`pending:` until the file has changed, and `--gate` fails while any is pending). Defensive prose in the note does not count. Every loop-back, and every Stage 4 reversal or backup promotion, sets `core_complete: false`, lists the re-entered stage and each downstream artifact under `stale:` in `_state.yaml` (the old file is kept as `NN_name.v1.md`) and re-runs those stages in order, with their checkers, before Stage 9 and reassembly. On resume, if `stale:` is non-empty, go to its earliest stage, re-run it, and remove its entry only after its checker passes; repeat until the list is empty. `core_complete` stays false, and a completed workspace's earlier `core_complete: true` is history, not state, until Stage 9 and assembly pass again. A stale artifact cannot be accepted as is: re-run it, or drop the aim or claim that depends on it.

## Jumping in from a request

Match the request to a row, then follow the jump rules below; a named request beats the state rows of the tree above. Stage numbers here are internal.

| The user asks for | Go to | Needs |
|---|---|---|
| Scattered notes, observations, a rough idea, "what could this become" | Stage 1, then 2 and 3 | nothing |
| "How do these connect", contradictions, hidden links | Stage 2 | 01 |
| "Brainstorm directions", "give me candidate ideas" | Stage 3 | 01, 02 |
| "Has this been done", novelty or prior-art check, literature gap, "am I about to be scooped" | Stage 4 | 03 |
| "Which idea should I pursue", rank, compare, pick a backup | Stage 5 | 03, 04 |
| Research question, hypothesis, central insight, pitch, "is this falsifiable" | Stage 6 | 01, 03, 04, 05 |
| Specific aims, structure the project, feasibility, aim dependencies | Stage 7 | 04, 06 |
| What evidence would convince a skeptic, controls, baselines, pilot, power, pre-registration | Stage 8 | 04, 06, 07 |
| Poke holes in the user's own plan, premortem, reviewer objections, red-team, "is this fundable" | Stage 9 | 01 to 08 |
| "Write it up", concept note, proposal draft | assemble | `workspace_check.py` exits 0 |
| Derive the equations, formalize, dimensionless groups (formalizable system) | theory track | 07 `Theory track` reads `Needed: yes` |
| Prototype or simulate the model, predicted observable | prototype track | `T2_formalism.tex`, Stage 8 pilot naming it |
| "Where was I", "continue", "back to the X work" | resume | `_state.yaml` |

**Jump rules.**
1. Find the workspace: the project the user names (ask if several fit), else `./research-spark/<slug>/`. Read `_state.yaml`; create `project_log.md` if missing. Before relying on a finished stage, run its checker: an artifact that fails counts as missing. No workspace: create one at the default path and say where, then use the user's material as in 3 (ranking still waits for the literature check). If the user mentions notes they have not pasted, ask for them.
2. Needs met: log the jump, load the specialist by Read, run only that stage and update state. Jumping to a finished stage is a re-entry (see Loop-backs): say in one line that it reopens that stage, then mark it stale first. An explicit request is enough to enter a track, but theory needs 07's `Needed: yes`, and prototype needs `T2_formalism.tex` and a Stage 8 pilot naming it: offer the missing one first. If 07 says no, ask whether to reopen 07 or take the user's own formalism.
3. Needs missing but the user's message or files cover the step: run the owning stage on that material and write only the nearest missing artifact (03 from a pasted candidate list, not 01 and 02). Label it the user's statement (inference or speculation, never fact), add no literature, log each skipped stage under `overrides`, and keep it out of `stages_completed`: skipped stages must run before assembly. One candidate cannot be ranked: ask for a second or run Stage 3.
4. Needs missing and nothing covers them: name the step in plain words and offer to run it.
5. A request spanning several stages starts at the earliest missing one. A request that fits no row, or concerns someone else's manuscript (read `scientific-review`), is not a pipeline request: clarify or hand off, touch no workspace.
6. After a jump, say what changed, what is stale and the next cheapest step; do not walk through later stages unless asked.

## Reduce the biggest uncertainty first

Every artifact from Stage 4 on ends with a `## Weakest assumption` block (checked by `../_research-commons/scripts/uncertainty.py`): the assumption, whether the idea collapses if it is wrong, the cheapest test, and whether resolving it changes direction. After each stage copy the current top item into `top_uncertainty` in `_state.yaml`. When the cheapest test is cheap and could change direction, run it before moving on; that beats polishing the next stage.

## The living canvas

`idea_canvas.md` (template in `../_research-commons/templates/idea_canvas.md`) is created at Stage 1 and updated by each stage's last step. It is a rolled-up view; the artifacts win on any disagreement.

## Starting, resuming, jumping

**New project.** Propose a short slug, confirm the location, create the workspace, initialize `_state.yaml` and `idea_canvas.md`, load spark-articulator. **Resuming.** Read `_state.yaml`, summarize the stage, the primary idea and the top uncertainty, ask whether to continue or jump. **Jumping.** Check inputs; log the jump. Re-entering a completed stage keeps the old artifact as `NN_name.v1.md` and marks that stage itself and every later artifact stale before any work starts (see Loop-backs), so an interrupted re-run cannot resume past it; the user chooses when to re-run them, but assembly waits until `stale:` is empty.

## State file

```yaml
schema: 2
idea_slug: gel_point_early_warning
current_stage: 5                # Stage 9 sets 9; a finished core is stages_completed 1-9, current_stage 9
stages_completed: [1, 2, 3, 4]   # each stage adds only its own number, once; re-runs never duplicate it
core_complete: false          # true only after Stage 9 passes and proposal_draft.md exists
primary_idea: pending         # set at Stage 5 (C3 etc.), must equal 05's primary; backups are in 05_selection.md
stale: []                     # artifacts invalidated by a loop-back, e.g. [06, 07, 08]
tracks: {theory: pending, prototype: pending}   # pending | done | skipped (reason)
top_uncertainty: "Is the signal separable from solids loading in the old batches?"   # after Stage 9: copy of 09 `Highest-priority uncertainty:`
last_updated: 2026-04-18T14:22:00
overrides:
  - "Stage 4 read 4 sources past the abstract (default 6); two reviews disagreed"
```

`schema: 2` marks the nine-stage layout. Workspaces without it use the older eight-stage layout; the stop hook still verifies those against their old filenames, and a new project should start fresh rather than renumber.

## Principles

**The core is a valid endpoint.** A ranked, argued, evidenced and attacked concept note is a finished result.
**Overrides are legitimate but logged.** Time boxes, the source depth and the review are defaults that exist because skipping them usually costs later. Record each skip in `_state.yaml` and `project_log.md` with a one-line reason.
**Evidence status travels.** Facts, observations, inferences and speculation keep their labels from Stage 1 to the note; `unverified` literature claims are never upgraded.

## Default workspace

```
./research-spark/<idea-slug>/
├── _state.yaml
├── idea_canvas.md
├── project_log.md
├── proposal_draft.md   # written at the core checkpoint
├── artifacts/          # 01_primitives.md ... 09_review.md, plus T1/T2/T3 if tracks ran
└── code/               # only if the prototype track runs
```

## What breaks and how to recover

**Missing prior artifact:** name the missing stage and offer to run it. **Corrupt `_state.yaml`:** surface it and ask whether to repair or recreate; never overwrite silently. **Artifact in the wrong path:** move it, log it, continue. **User pushes past a depth gate** (time box, source depth): allow it with a logged override. The Stage 9 gate and a non-empty `stale:` list are never overridable.

## Fresh reviewers

Stage 4 Pass B, Stage 5 and Stage 9 are judged by a reader who sees only the artifacts. In the main session, dispatch a sub-agent for each. A sub-agent cannot spawn sub-agents, so when this skill runs inside an agent, ask the parent to dispatch the reviewer, or run a separate artifact-only pass and log the override.
