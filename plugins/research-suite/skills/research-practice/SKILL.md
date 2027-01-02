---
name: research-practice
disable-model-invocation: true
description: Meta-orchestrator for the research lifecycle. Routes to specialized skills for *designing* experiments (power analysis, DoE, hypothesis planning), *evaluating* existing work (CONSORT/STROBE/PRISMA, red-flag detection), *reproducing* published papers, *writing* manuscripts (IMRaD, reports), and *synthesizing* literature (PRISMA, meta-analysis, GRADE). This skill should be used when the user asks any open-ended methodology question — "how should I design this study", "is this paper trustworthy", "reproduce this result", "help me write this up", "what does the literature say on X", "design a memory or aging study", "plan a beamtime run", "report a relaxation or XPCS result" — and the task is neither a structured artifact-gated pipeline (use `research-spark`) nor a formal journal peer review (use `scientific-review`).
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Read the sub-skill the tree selects before looking for inputs or answering.** This hub routes; the method, and which inputs it needs, are in the sub-skill.

# Research Practice

Orchestrator for the research lifecycle. Routes problems to the appropriate specialized skill based on the phase of work.

## Expert Agent

- **`research-expert`**: Specialist for research methodology, literature synthesis, and scientific communication.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/research-expert.md`
  - *Capabilities*: Study design, paper implementation, quality assessment, scientific writing, evidence synthesis.

## Phase-aligned sub-skills

Each sub-skill owns one phase of research. The boundaries are deliberate — see each skill's "Scope boundary" section for the specific contract.

### [Research Methodology](../research-methodology/SKILL.md) — *design phase*
Hypothesis formulation, power analysis, sample-size justification, ablation planning, statistical-test selection, pre-registration. Used *before* data collection.

### [Beamtime and Experiment Log](../beamtime-experiment-log/SKILL.md) — *run phase*
Pre-run record, per-scan entries, post-run reconciliation and a not-recorded policy for beamtime and in situ logs, with a checker script.
### [Research Quality Assessment](../research-quality-assessment/SKILL.md) — *evaluate phase*
Score methodology against CONSORT/STROBE/PRISMA guidelines, detect red flags (p-hacking, HARKing, selective reporting, circular analysis), check reproducibility. Used on *existing* manuscripts, preprints, or grant proposals.

### [Research Paper Implementation](../research-paper-implementation/SKILL.md) — *reproduce phase*
Translate a published paper's methods section into runnable code. Recover missing hyperparameters, map notation to variables, validate against reported benchmarks.

### [Scientific Communication](../scientific-communication/SKILL.md) — *write-up phase*
IMRaD structure, technical reports. Load `_research-commons/templates/abstract.md` for abstracts.

### [Evidence Synthesis](../evidence-synthesis/SKILL.md) — *synthesize phase*
PRISMA systematic reviews, meta-analysis (effect-size pooling, heterogeneity via I²/Q), GRADE evidence grading.

## Related skills in this suite

Two stand-alone workflows sit *outside* this hub's routing because they are complete pipelines, not single-phase specialists:

- **`scientific-review`** — peer-review workflow for reviewing *other people's* manuscripts. Produces a .docx referee report with Confidential Comments to Editor. Use this instead of research-quality-assessment when the deliverable is a journal peer-review report.
- **`research-spark` pipeline** — artifact-gated development of your own sparse research notes into a literature-informed concept note: nine stages (decompose → relationship map → candidate ideas → two-pass literature → ranking → argument → architecture → minimum viable evidence → adversarial review), with optional theory and prototype tracks only on explicit request. Use this instead of research-methodology when you want structured handoffs with state tracked in `_state.yaml`.

### Phase ↔ research-spark stage mapping

When the user is already inside an active research-spark project, the pipeline stage supersedes this hub's generic sub-skill — the stage version enforces tighter artifact contracts.

| Phase (this hub) | research-spark Stage |
|------------------|----------------------|
| Design (research-methodology) | Stage 8 — `experiment-designer` (claim-to-evidence matrix and design table; DoE, capability margin and pre-registered metrics only in its optional Detailed plan, on a separate request) |
| Reproduce (research-paper-implementation) | Optional prototype track (entered from Stage 8, unnumbered) — `numerical-prototype` (when the target is the user's own formalism, not another paper) |
| Synthesize (evidence-synthesis) | Stages 4-5 — `landscape-scanner` (three-layer scan + Reviewer 2 pass, not PRISMA) |
| Write up (scientific-communication) | Concept note after Stage 9 — `research-spark` assembles it with `_research-commons/templates/proposal_assembly.md` once `workspace_check.py` exits 0; `heilmeier.md` beside it gives the abstract |
| Evaluate (research-quality-assessment) | Stage 9 — `premortem-critique` (internal red-team of *your* plan, not audit of someone else's) |

## Figures

Publication-quality scientific visualization is provided by `scientific-visualization` in `science-suite` (cross-suite because it also serves ML and physics workflows). When figures matter, invoke the `science-suite:ml-and-data-science` hub, which routes to it (a sibling suite's file cannot be read by path).

## Routing Decision Tree

```text
What is the task category?
|
+-- Writing a journal peer-review report (.docx)?
|   --> (out of hub) research-suite:scientific-review
|
+-- Refining a rough idea into a fundable plan with artifact handoffs?
|   --> (out of hub) research-suite:research-spark
|
+-- Writing, restructuring or checking the user's OWN proposal?
|   --> (out of hub) research-suite:research-proposal
|
+-- Designing an experiment before data collection?
|   --> research-suite:research-methodology (to compute a sample size or a test: science-suite:statistical-analysis)
|
+-- Keeping or checking a beamtime or experiment log?
|   --> research-suite:beamtime-experiment-log
|
+-- Evaluating existing work (a manuscript or preprint, someone else's grant)?
|   +-- Need a scored rubric / red-flag audit?    --> research-suite:research-quality-assessment
|   +-- Need a journal peer-review .docx?         --> research-suite:scientific-review
|
+-- Translating a published paper into code?
|   --> research-suite:research-paper-implementation
|
+-- Drafting a manuscript / report?
|   --> research-suite:scientific-communication
|
+-- Systematic review / meta-analysis / GRADE evidence grading?
|   --> research-suite:evidence-synthesis
|
+-- None of the above / concern is ambiguous?
    --> Delegate to research-expert for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Worked domain notes: soft matter and history-dependent materials

For polymer-network, nanocomposite, memory, aging, physical-learning, rheology and in situ scattering questions, `references/soft-matter-routing.md` maps each request to the skill and the note that hold the detail, and to the science-suite hub for the physics (`science-suite:statistical-physics`, `science-suite:continuum-mechanics-and-rheology`, `science-suite:bayesian-inference`). In this domain the specimen is the unit of replication, protocol order is a confound, and memory and learning claims need a read-out and controls that are separate from the training protocol.

## Checklist

- [ ] For paper implementation, read the methods section *and* appendix fully before writing code — critical details often live in the appendix.
- [ ] For quality assessment, check sample-size justification and multiple-comparison handling *before* commenting on effect sizes.
- [ ] For manuscript drafting, align terminology with the target journal's conventions and run `_research-commons/scripts/style_lint.py` before finalizing.
- [ ] For evidence synthesis, pre-register the inclusion and exclusion criteria on OSF or PROSPERO.
- [ ] For study design, identify the null and alternative hypotheses, the effect size of interest, and the kill criterion before running power analysis. For history-dependent materials also name the unit of replication, the control for ordinary aging and the read-out distinct from the training protocol.
