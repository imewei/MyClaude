---
name: research-hub
description: "Use when a research methodology question has no dedicated skill: designing a study before data collection (power analysis, sample size, DoE, pre-registration, replicate specimens, protocol order), judging whether a paper or grant is trustworthy without writing a referee report (CONSORT/STROBE, p-hacking, HARKing), planning how to turn a paper into code, structuring a manuscript (IMRaD), PRISMA systematic reviews, meta-analysis or GRADE. For a sample size or a statistical test on its own use statistical-analysis. Also the fallback when a research request is ambiguous. Go direct for a referee report (scientific-review), the user's own idea, experiment, result, notes or plan (research-spark: \"design a memory-formation experiment\", \"is my in situ XPCS result a real memory effect or just aging, drift or beam damage\", \"poke holes in my beamtime plan\"), a topic literature scan (lit-review), implementing a paper (/paper-implement) or checking its numbers (/replicate). Numerical analysis of rheology, scattering or relaxation data belongs to the science-suite hubs."
---

> **Loading a routing target.** `research-suite:*` sub-skill targets below are slash-only (`disable-model-invocation: true`), so
> the Skill tool will not fire them, except the registered `research-suite:scientific-review`, `research-suite:research-spark`,
> `research-suite:research-proposal` and `research-suite:lit-review`, which load normally, as do the `science-suite:*` and `dev-suite:*` targets named here. Load a slash-only one by
> reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Read the sub-skill the tree selects before looking for inputs or answering.** This hub routes; the method, and which inputs it needs, are in the sub-skill.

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
- [**research-proposal**](../research-proposal/SKILL.md) — Full proposal text (PhD proposal, thesis opening report, grant narrative, facility time), in English or Chinese, with references fetched from DOI records and an optional physics review by the science-suite agents.
- [**lit-review**](../lit-review/SKILL.md) — Structured literature review of a topic: claims, synthesis, gaps.
- [**research-practice**](../research-practice/SKILL.md) — Methodology hub: study design, paper reproduction, quality assessment, scientific writing, evidence synthesis.

## Routing Decision Tree

```text
Whose manuscript / whose idea?
|
+-- Reviewing SOMEONE ELSE's paper → referee report needed / peer review / submission or preprint / novelty and statistical-claim check?
|   --> research-suite:scientific-review
|
+-- Developing YOUR OWN research idea into a fundable plan / continue or redo a stage / rank ideas / specific aims / novelty / premortem / "is this result real"?
|   --> research-suite:research-spark
|       (also your own result, notes or beamtime plan from soft-matter work:
|        memory, aging, physical learning, rheology, in situ SAXS/WAXS/GISAXS/XPCS;
|        see "Soft-matter and beamtime prompts")
|
+-- Writing or finishing a FULL PROPOSAL of your own / PhD proposal / research plan / grant narrative / beamtime or computing-time proposal / 开题报告?
|   --> research-suite:research-proposal
|       (question or hypothesis still open, or only aims wanted: research-spark first; it takes over that workspace)
|
+-- Methodology help (design, reproduce, evaluate, write, synthesize)?
|   --> research-suite:research-practice
|       |
|       +-- Design a study before data collection (groups, controls, randomisation, pre-registration)      → research-suite:research-methodology
|       +-- Only a number is needed: sample size, power, smallest detectable effect, or which test      → science-suite:statistical-analysis (if that suite is not installed: research-suite:research-methodology)
|       +-- Evaluate an existing paper / grant / CONSORT / STROBE / p-hacking / HARKing         → research-suite:research-quality-assessment
|       +-- Plan a paper reproduction (to run it: /paper-implement or /replicate) → research-suite:research-paper-implementation
|       +-- Draft a manuscript / report / poster / IMRaD       → research-suite:scientific-communication
|       +-- Systematic review / meta-analysis / GRADE / PRISMA  → research-suite:evidence-synthesis
|       +-- Keep or check a beamtime / experiment log / pre-run record / dose bookkeeping  → research-suite:beamtime-experiment-log
|
+-- Literature review / survey of a topic / "what does the literature say" / annotated bibliography?
|   --> research-suite:lit-review
|
+-- Catch up on journal feeds / new papers digest?
|   --> user-invoked only: tell the user to run /research-suite:daily-research-journal
|
+-- None of the above / concern is ambiguous?
    --> Delegate to research-expert for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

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
- `/research-proposal`: full proposal, from scope to checked references
- `/paper-implement`: implement a paper's core method in JAX or Julia
- `/replicate`: reproduce a paper's reported numbers within tolerance
- `/research-suite:daily-research-journal`: journal-feed catch-up into Obsidian. User-invoked only: tell the user to run it, do not start it.

## Other Suites

When the work moves past this suite, invoke the target below. If that suite is not installed, say so and continue with what is here.

| The work becomes | Go to |
|---|---|
| A model, simulation or numerical analysis (rheology, scattering, relaxation) | `science-suite:science-hub` |
| A statistical test, interval, power or sample size to compute | `science-suite:statistical-analysis` |
| A prototype to turn into maintained, validated code | `dev-suite:eng-feature-dev` |
| Tests or reference docs for that code | `/dev-suite:test-generate`, `dev-suite:docs` |

## Checklist

- [ ] Confirm whose work is in focus: *other people's manuscript* → `research-suite:scientific-review`; *user's own idea* → `research-suite:research-spark`; *a full proposal to write* → `research-suite:research-proposal`.
- [ ] If the user is mid-pipeline in `research-suite:research-spark`, resume at the correct stage rather than restarting.
- [ ] For `research-suite:research-practice`, identify the lifecycle phase (design / evaluate / reproduce / write / synthesize) before loading a sub-skill.
- [ ] For the user's own result, plan or notes from soft-matter work, go to `research-suite:research-spark`; hand numerical analysis to `science-suite:science-hub`.
- [ ] Never route to `_research-commons` directly — it is an internal shared resource, not a user-facing skill.
- [ ] For any figures or visualization needs, defer to the `science-suite:ml-and-data-science` hub, which routes to `scientific-visualization`.
