# Research Suite

## Overview

Scientific research workflows for Claude Code. Four complementary tracks:

1. **`scientific-review`** — produce a rigorous, journal-ready peer review as a `.docx` (for reviewing *other people's*
   manuscripts).
2. **`research-spark` stack** — develop sparse research notes into a literature-informed concept note through nine
   artifact-gated stages
   (for scoping *your own* project).
3. **`research-proposal`** — write or check a full proposal in English or Chinese, with references fetched from DOI
   records and an optional physics review by the science-suite agents.
4. **`research-practice` hub** — general research methodology: study design, paper reproduction, quality assessment,
   scientific writing (IMRaD), and evidence synthesis (PRISMA, meta-analysis, GRADE).

All four prioritize domain rigor, adversarial critique, and explicit handoffs over freeform chat.

## Quick Start / Usage Examples

research-spark and research-practice are skill-driven — just describe the task and
the matching skill auto-triggers. Paper reproduction and literature review also have
dedicated commands (`/paper-implement`, `/replicate`), and `/lit-review` and `/research-proposal` are workflow skills: type
them, or describe the task and Claude loads the one that fits.

A research-spark project is ready to turn into a concept note only when
`python3 ${CLAUDE_PLUGIN_ROOT}/skills/research-spark/scripts/workspace_check.py <workspace>` exits 0.

```bash
# Peer review (scientific-review skill, one-shot)
"Review this manuscript for Physical Review Letters"

# Research spark pipeline (orchestrator, multi-stage)
"I have a rough idea about spectral gaps as early warning for flocculation —
 can we run it through research-spark?"

# Direct stage invocation, skipping the orchestrator
"Premortem the current plan in ./research-spark/my-project/"

# Research methodology (research-practice hub routes)
"Help me design this RCT: arms, controls and pre-registration"
"Reproduce the results of https://arxiv.org/abs/2310.12345"
"Write a systematic review of diffusion-model generalization papers"
```

## Agents

| Agent | Model | Specialization |
|-------|-------|----------------|
| `research-expert` | opus | Research methodology, literature synthesis, scientific communication — one-off tasks |
| `research-spark-orchestrator` | opus | Autonomous driver for the research-spark pipeline (9-stage pipeline to a research concept note + optional theory and prototype tracks); owns state, enforces artifact contract, asks the parent for fresh artifact-only reviewers |

Use `research-expert` for discrete methodology tasks (study design, systematic review, IMRaD structuring); a
sample size or a test on its own goes to `statistical-analysis` (science-suite). Use
`research-spark-orchestrator` when you have a rough research idea you want to walk through the nine stages (decompose →
candidate ideas →
literature → ranking → argument → architecture → evidence → adversarial review) with artifact-gated handoffs; the
pipeline is done at Stage 9 (a literature-informed concept note) unless you ask for the optional theory or prototype
tracks.

## Commands

| Command | Purpose |
|---------|---------|
| `/paper-implement` | Implement a paper's core method in JAX or Julia — parse equations, scaffold the algorithm, wire up a minimal experiment, run smoke validation |
| `/replicate` | End-to-end replication pipeline — fetch paper, extract claims, implement in JAX or Julia, validate outputs against reported numbers within tolerance |

`/lit-review` is a workflow skill, typed the same way: structured literature review (topic scan, claim extraction,
evidence synthesis, gap identification), output as summary, table, or annotated bibliography.

`/research-proposal` writes a full proposal (PhD proposal, 开题报告, grant narrative, facility time) in English or
Chinese. A script fetches references from their DOI records and refuses invented, mismatched and retracted ones;
sources without a usable record are entered by hand and listed for the user to confirm.
`--science off|advice|checks|pilot` sets how far the science-suite agents review the physics; `checks`, which allows small
calculations, is the default for physics topics. For funders that do not accept AI-written text (NSFC and NIH, read on
2026-12-31) it prepares the outline, references and review instead of the text. The choice is a line in `brief.md`, `Drafting: full` or
`Drafting: assist`; `check` and `render` stop without it. An existing research-spark workspace is checked for unfinished or
outdated stages before its results are reused. It uses the writing skills
`science-research-writing`, `sci-ssci-polishing`, `academic-humanizer`, `humanizer` and `avoid-ai-writing` if they are
installed; none is required.

The legacy `/paper-review` command was removed because `scientific-review`
auto-triggers on "review this paper" phrasings and produces a strictly better
deliverable (.docx with journal-specific adaptation, Six-Lens analysis,
Confidential Comments to Editor). Everything else (research-spark,
research-practice) stays skill-driven — no command needed.

## Skills

`research-hub` is the registered entry router: it sends a request to `scientific-review`, `research-spark`,
`research-proposal`, `lit-review`, the `research-practice` methodology hub, or the paper-reproduction commands. A
sample size or a test on its own goes to `statistical-analysis` (science-suite).

### Stand-alone workflows

| Skill | Role |
|-------|------|
| `scientific-review` | Six-lens peer review → `.docx` |
| `daily-research-journal` | Journal RSS in NetNewsWire → evidence-graded paper notes and a dated digest in an Obsidian vault (slash-only) |

`daily-research-journal` needs the [netnewswire-mcp](https://github.com/imewei/netnewswire-mcp) server (macOS,
NetNewsWire
running), the [claude-obsidian](https://github.com/AgriciDaniel/claude-obsidian) plugin and Python 3.11 or newer. Start
with
`/research-suite:daily-research-journal setup`: it records the vault path, the engine location and the feed allowlist in
`~/.config/daily-research-journal/` (nothing personal is kept in the plugin) and adopts the vault only with your
approval.
Then `/research-suite:daily-research-journal preview` shows what a run would file without writing, and `catchup` files
it
after you approve the plan. With `mark_read` turned on, `catchup` also marks the
articles it screened as read in NetNewsWire; `drj.py mark-read --undo` reverses that. Retrieval, screening and reading
have been run against a live NetNewsWire; `apply` and `mark-read` have been run only in tests.

### research-spark stack (pipeline)

`research-spark` is the only registered entry point. The skills below it are sub-skills it loads on demand, so users
never pick a stage: ask in plain words ("has this been done?", "poke holes in this plan", "what are my specific aims?")
and the hub jumps to the stage that fits, creating or resuming the project state as needed.

| Skill | Role |
|-------|------|
| `research-spark` | Orchestrator for the refinement pipeline (9-stage pipeline + optional theory and prototype tracks) |
| `spark-articulator` | **Stages 1–3** — knowledge primitives, relationship map, 5–10 competing candidate ideas |
| `landscape-scanner` | **Stages 4–5** — two-pass literature (orientation, adversarial novelty) + weighted ranking |
| `falsifiable-claim` | **Stages 6–7** — seven-part scientific argument + research architecture (aims, feasibility) |
| `experiment-designer` | **Stage 8** — Minimum Viable Evidence (claim-to-evidence matrix, pilot); optional detailed plan |
| `premortem-critique` | **Stage 9** — eight-perspective adversarial review + premortem |
| `theory-scaffold` | **Optional track** (from Stage 7) — stepwise derivation → LaTeX formalism |
| `numerical-prototype` | **Optional track** (from Stage 8) — JAX or Julia prototype + three validation passes |
| `_research-commons` | Shared style, code architecture, templates, scripts (not invoked directly) |

### research-practice hub (methodology)

| Skill | Role |
|-------|------|
| `research-practice` | Hub routing to the six methodology sub-skills below |
| `research-methodology` | Study design, hypothesis formulation, literature review strategy |
| `research-paper-implementation` | Reproduce published results from methods sections |
| `research-quality-assessment` | Evaluate statistical rigor, reproducibility, sample-size justification |
| `scientific-communication` | IMRaD structure, technical reports, posters |
| `evidence-synthesis` | PRISMA, meta-analysis, GRADE |
| `beamtime-experiment-log` | Pre-run record, per-scan entries and reconciliation for beamtime and experiment series, with a log checker |

> **Figures:** publication-quality scientific visualization is provided by `scientific-visualization` in `science-suite`
> — cross-suite because it's useful beyond research (ML training curves, physics sweeps). Load it when figures matter.

### The research-spark artifact contract

Each stage writes one canonical artifact that the next consumes. This is the load-bearing invariant of the pipeline.

| Stage | Artifact | Format |
|-------|----------|--------|
| 1 | `01_primitives.md` | Fragments in eight categories with epistemic status |
| 2 | `02_map.md` | Typed relations, anomalies and tensions, candidate directions |
| 3 | `03_candidates.md` | 5–10 idea cards from ten intellectual operations |
| 4 | `04_landscape.md` | Terminology, frameworks, baselines, per-candidate novelty verdict and gap type, sources |
| 5 | `05_selection.md` | Hard-rejection check, weighted scores, primary and backups |
| 6 | `06_argument.md` | Seven-component argument and pitch |
| 7 | `07_architecture.md` | Central claim, three aims, dependency check, feasibility screen |
| 8 | `08_evidence.md` | Claim-to-evidence matrix, design table, pilot |
| 9 | `09_review.md` | Eight reviewer perspectives, severity, premortem, decision |
| track | `T1_theory.md` + `T2_formalism.tex`, `T3_prototype.md` + `code/` | Optional theory and prototype results |

After Stage 9 the orchestrator runs
`python3 ${CLAUDE_PLUGIN_ROOT}/skills/research-spark/scripts/workspace_check.py <workspace>` (every stage checker, empty
`stale:`, Stage 9 gate); when it exits 0 it assembles `proposal_draft.md`, a 2–3 page concept note. `idea_canvas.md` is
the single living summary.

State lives in `_state.yaml` at the project root; the orchestrator reads it before every action.

## Adversarial patterns worth knowing

- **Adversarial novelty search** (stage 4, Pass B): for 3 to 5 candidates, search for
  evidence that the idea is already done, rests on a false assumption or is infeasible.
- **Eight-perspective review** (stage 9): domain expert, novelty skeptic, theorist, methodologist,
  statistician, feasibility, funding and impact reviewers grade each objection fatal, major or
  minor; fatal flaws send the pipeline back to the earlier artifact.
- **Stepwise derivation protocol** (theory track): one conceptual step per invocation,
  with a verification pass (dimensional check, limit check, sanity argument) before
  the next step. Blocks multi-step symbolic leaps where errors concentrate.
- **Instrument capability margin** (stage 8, detailed plan mode): for each measurable quantity, compute
  the margin between the predicted signal and instrument capability on each axis.
  Margin < 3× → high-risk measurement requiring explicit mitigation before the plan advances.

## Requirements

### scientific-review
- `python-docx` for `.docx` generation (markdown fallback available).
- `pandoc` for DOCX ingestion; `pdftotext` / `pypdf` / `pymupdf` for PDF.

### research-spark stack
- Python 3.12+, `uv` for dependency resolution.
- Stage-specific: `sympy` (theory-scaffold), `scipy` + `pyyaml` (experiment-designer), `jax` + `jaxlib`
  (numerical-prototype), `pdflatex` (latex_compile_check.sh).
- All scripts install locally via `uv add`, never globally.

## Project directory layout (research-spark)

```text
<workspace>/<idea-slug>/
├── _state.yaml
├── idea_canvas.md
├── project_log.md
├── proposal_draft.md        # concept note, written after Stage 9
├── artifacts/
│   ├── 01_primitives.md
│   └── ... 09_review.md
└── code/                    # emerges only if the prototype track runs
    ├── pyproject.toml
    ├── src/<slug>/
    └── tests/
```

## Installation

```bash
/plugin marketplace add imewei/MyClaude
/plugin install research-suite@scientific-computing-workflows
```

After installation, restart Claude Code for changes to take effect.

## Design notes

- **Four tracks, one plugin.** `scientific-review` evaluates *other people's* work;
  `research-spark` refines *your own* idea into a scoped project; `research-proposal`
  turns a settled question into a full proposal; `research-practice`
  covers the broader research lifecycle (design, reproduce, assess, write, synthesize).
  All four require the same mental discipline — adversarial critique, explicit
  falsifiability, artifact-gated handoffs.
- **Two agents, two commands, two workflow skills.** The `research-expert` agent handles multi-step
  research delegations; `research-spark-orchestrator` drives the pipeline (9-stage pipeline + optional theory and
  prototype tracks).
  Paper reproduction (`/paper-implement`, `/replicate`) is
  command-driven for explicit invocation; `/lit-review` and `/research-proposal` are workflow skills — everything else is skill-driven. The
  old
  `/paper-review` command was removed because `scientific-review` auto-triggers on
  "review this paper" phrasings and produces a strictly better deliverable (.docx
  with journal-specific adaptation, Six-Lens analysis, Confidential Comments to
  Editor).
- **Phase-aligned sub-skills under `research-practice`.** Each methodology sub-skill
  owns one phase (design / evaluate / reproduce / write / synthesize) with explicit
  scope boundaries. See each skill's "Scope boundary" section to understand why the
  splits are drawn where they are.
- **Sub-agent fan-out.** The adversarial stages (Stage 4 Pass B, Stage 5, Stage 9 reviewer
  perspectives) run in fresh sub-agents that see only the artifacts. A sub-agent cannot spawn sub-agents, so
  the `research-spark` skill dispatches them from the main session, and the `research-spark-orchestrator` agent
  asks its parent to do so. Don't confuse it with
  the `research-spark` skill, which is the entry point that triggers it.
- **Style enforcement.** Every emitted markdown passes
  `../_research-commons/scripts/style_lint.py`: no em dashes, no banned vocabulary
  (*innovative, state-of-the-art, transformative, novel, groundbreaking*, etc.),
  quantified language preferred.
- **Trust the model, explain the why.** The skills lean on theory of mind rather
  than rigid MUSTs; they explain *why* a step matters so Claude can apply judgment
  at the edges.
- **Moved from science-suite (2026-04-18).** The `research-expert` agent and 5
  methodology skills originated in `science-suite`. They moved here because peer
  review / methodology / writing are *evaluative* research activities, whereas
  `science-suite` focuses on *computational* work (JAX, Julia, simulations, ML).

## Hooks (4 events)

| Event | Purpose |
|-------|---------|
| SessionStart | Report the research-spark stage from `_state.yaml` when a workspace is present |
| PostToolUse | Completeness check on `scientific-review` deliverables (`reviews/*.md`, `*.docx`) after Write or Bash |
| SubagentStop | Verify stage artifacts when `research-spark-orchestrator` stops, and send it back once if one is missing |
| TaskCompleted | Log completed tasks to `.research-log.jsonl` inside a research-spark workspace |

## Integration / Workflow

The `research-spark-orchestrator` names the specialist a track needs, and the main session dispatches it:
prototype-track JAX
implementation → `jax-pro` (science-suite); SciML/DifferentialEquations.jl → `julia-pro` (science-suite);
bifurcation/chaos in the theory track → `nonlinear-dynamics-expert` (science-suite); correlation functions / Langevin /
critical phenomena → `statistical-physicist` (science-suite); MD or Monte Carlo prototypes in the prototype track →
`simulation-expert` (science-suite). Off-pipeline methodology questions route to `research-expert` (this suite). See
`docs/integration-map.rst` for the full delegation graph.

## License

MIT — see repository root.
