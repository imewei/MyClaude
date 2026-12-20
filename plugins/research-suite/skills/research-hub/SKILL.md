---
name: research-hub
description: >-
  Router for research methodology questions that no dedicated skill owns, such as designing a study before data collection (power analysis, sample size, DoE, pre-registration, replicate
  specimens, protocol order), judging whether an existing paper or grant is trustworthy without writing a referee report (CONSORT/STROBE, p-hacking, HARKing), planning how to turn a published
  paper into code, structuring a manuscript or report (IMRaD), and PRISMA systematic reviews, meta-analysis or GRADE. Triggers include "how should I design this study", "is this paper
  trustworthy", "help me write this up". Also the fallback when a research request is ambiguous. Go direct for a referee report (scientific-review), the user's own idea, experiment, result,
  notes or plan (research-spark: "design a memory-formation experiment", "is my in situ XPCS result a real memory effect or just aging, drift or beam damage", "turn these rheology and
  scattering notes into a research question", "poke holes in my beamtime plan"), a topic literature scan (lit-review: "scan the literature on physical learning in soft matter"), to implement a
  paper's method (/paper-implement) or to check its reported numbers (/replicate). Numerical analysis of rheology, scattering or relaxation data belongs to the science-suite hubs.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` targets below
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them — except the registered
> `research-suite:scientific-review`, `research-suite:research-spark` and `research-suite:lit-review`, which load normally. Load a slash-only one by
> reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Research Suite (research-hub)

Meta-router. Identifies the user's research task and delegates to the correct specialist skill.

## Expert Agents

- **`research-expert`**: Methodology, literature synthesis, scientific communication.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/research-expert.md`
- **`research-spark-orchestrator`**: Artifact-gated pipeline from sparse notes to a research concept note — 9-stage pipeline + optional theory and prototype tracks.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/research-spark-orchestrator.md`

## Hub Skills

- [**scientific-review**](../scientific-review/SKILL.md) — Formal peer review of *other people's* manuscripts; produces a .docx referee report with Confidential Comments to Editor.
- [**research-spark**](../research-spark/SKILL.md) — Nine-stage artifact-gated pipeline (decompose → map → candidates → literature → ranking → argument → architecture → evidence → adversarial review) that turns *your own* sparse notes into a research concept note. Single entry for the whole pipeline or any one stage.
- [**lit-review**](../lit-review/SKILL.md) — Structured literature review of a topic: claims, synthesis, gaps.
- [**research-practice**](../research-practice/SKILL.md) — Methodology hub: study design, paper reproduction, quality assessment, scientific writing, evidence synthesis.

## Routing Decision Tree

```
Whose manuscript / whose idea?
|
+-- Reviewing SOMEONE ELSE's paper → referee report needed?
|   --> research-suite:scientific-review
|
+-- Developing YOUR OWN research idea into a fundable plan?
|   --> research-suite:research-spark
|       (also your own result, notes or beamtime plan from soft-matter work:
|        memory, aging, physical learning, rheology, in situ SAXS/WAXS/GISAXS/XPCS;
|        see "Soft-matter and beamtime prompts")
|
+-- Methodology help (design, reproduce, evaluate, write, synthesize)?
|   --> research-suite:research-practice
|       |
|       +-- Design a study before data collection      → research-suite:research-methodology
|       +-- Evaluate an existing paper / grant         → research-suite:research-quality-assessment
|       +-- Plan a paper reproduction (to run it: /paper-implement or /replicate) → research-suite:research-paper-implementation
|       +-- Draft a manuscript / report / poster       → research-suite:scientific-communication
|       +-- Systematic review / meta-analysis / GRADE  → research-suite:evidence-synthesis
|       +-- Keep or check a beamtime / experiment log  → research-suite:beamtime-experiment-log
|
+-- Literature review / survey of a topic?
|   --> research-suite:lit-review
|
+-- Catch up on journal feeds / new papers digest?
|   --> user-invoked only: tell the user to run /research-suite:daily-research-journal
|
+-- None of the above / concern is ambiguous?
    --> Delegate to research-expert for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Routing Table

| Trigger | Skill |
|---|---|
| Peer review, referee report, review someone's paper, journal submission; critique manuscript or assess preprint when the deliverable is a referee-style review; novelty, statistical-claim or data-integrity checks when they are part of a formal referee report (to audit an existing paper without a referee report, use `research-quality-assessment` via `research-practice`) | `research-suite:scientific-review` |
| Refine my idea, fundable plan, research spark pipeline, continue project, resume stage, back to X work, redo stage N, premortem the plan, novelty or literature check on my idea, rank my ideas, specific aims, minimum viable evidence; design an experiment for my own memory, aging or learning claim, "is my result real", beamtime or run plan, rheology or scattering notes into a question | `research-suite:research-spark` |
| Study design, planning a paper reproduction (to run one: `/paper-implement` or `/replicate`), write manuscript, evidence synthesis, beamtime or experiment log (pre-run record, scan log, dose bookkeeping), "is this trustworthy", CONSORT, STROBE, PRISMA, p-hacking, HARKing, power analysis, IMRaD, GRADE, meta-analysis | `research-suite:research-practice` |
| Literature review or survey of a topic, "what does the literature say on X", annotated bibliography | `research-suite:lit-review` |
| Catch up on journal feeds, new-papers digest | user-invoked only: tell the user to run `/research-suite:daily-research-journal` |

## Soft-matter and beamtime prompts

Use this table when the work concerns memory formation, history-dependent response, physical learning, aging, polymer networks or in situ synchrotron scattering. Own-versus-others decides the route: the user's own result, notes or plan go to `research-suite:research-spark`, which holds the claim, controls and adversarial-review stages. Someone else's published paper goes to `research-suite:research-practice` (evaluate) or `research-suite:scientific-review` (referee report).

| Prompt | Route | Entry |
|---|---|---|
| "design a memory-formation experiment for a polymer network" | `research-suite:research-spark` | Claim first (read-out, controls, falsifiers), then the minimum evidence: controls, baselines, pilot, replicate specimens. Power, sample size, randomisation and blocking: `research-suite:research-practice`, design branch. |
| "is my in situ XPCS result a real memory effect", "is this aging or drift", "could it be beam damage" | `research-suite:research-spark` | Restate the result as a falsifiable claim with its alternatives (aging, drift, damage, run order, specimen spread), then attack it. Numerical checks (stationarity, two-time analysis, relaxation fits): `science-suite:science-hub`. |
| "scan the literature on physical learning in soft matter" | `research-suite:lit-review` | Topic scan. A novelty check on the user's own idea goes to `research-suite:research-spark`. |
| "poke holes in my beamtime plan" | `research-suite:research-spark` | Adversarial review and premortem. With no workspace, research-spark takes the plan as the user's own statement, critiques it and logs the skipped stages (its jump rule 3); the formal review file needs the earlier artifacts. |
| "turn these rheology and scattering notes into a research question" | `research-suite:research-spark` | Start from the notes (decompose, map, candidate ideas); the question follows the literature check. |

## Workflow Commands

For an end-to-end run rather than reference material, use the matching command:

- `/lit-review`: structured literature review (claims, evidence synthesis, gaps)
- `/paper-implement`: implement a paper's core method in JAX or Julia
- `/replicate`: reproduce a paper's reported numbers within tolerance
- `/research-suite:daily-research-journal`: journal-feed catch-up into Obsidian. User-invoked only: tell the user to run it, do not start it.

## Checklist

- [ ] Confirm whose work is in focus: *other people's manuscript* → `research-suite:scientific-review`; *user's own idea* → `research-suite:research-spark`.
- [ ] If the user is mid-pipeline in `research-suite:research-spark`, resume at the correct stage rather than restarting.
- [ ] For `research-suite:research-practice`, identify the lifecycle phase (design / evaluate / reproduce / write / synthesize) before loading a sub-skill.
- [ ] For the user's own result, plan or notes from soft-matter work, go to `research-suite:research-spark`; hand numerical analysis to `science-suite:science-hub`.
- [ ] Never route to `_research-commons` directly — it is an internal shared resource, not a user-facing skill.
- [ ] For any figures or visualization needs, defer to the `science-suite:ml-and-data-science` hub, which routes to `scientific-visualization`.
