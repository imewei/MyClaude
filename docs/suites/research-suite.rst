Research Suite
==============

Scientific research workflows: peer review, idea-to-plan refinement, and methodology orchestration. Four complementary tracks — ``scientific-review`` (manuscripts from other authors → .docx referee report), ``research-spark`` (own sparse notes → research concept note, 9-stage pipeline + optional theory and prototype tracks), ``research-proposal`` (full proposals in English or Chinese, with references fetched from DOI records), and ``research-practice`` (general methodology hub).

**Version:** 4.3.2 | **2 Agents** | **2 Registered Commands** | **6 Registered Skills → 15 Sub-skills** | **4 Hook Events**

Created in v3.4.0 by extracting ``research-expert`` plus 5 methodology skills from ``science-suite`` and adding the research-spark pipeline (new orchestrator + 7 stage-specialist skills + ``_research-commons`` resource hub).

Agents
------

.. agent:: research-expert
   :description: Unified specialist for research methodology, evidence synthesis (PRISMA/GRADE), statistical-rigor assessment, IMRaD structuring, paper-to-code reproduction, and publication-quality visualization. For one-off methodology tasks, not pipeline-driven work.
   :model: opus
   :version: 4.3.2

.. agent:: research-spark-orchestrator
   :description: Autonomous driver for the research-spark refinement pipeline (9-stage pipeline to a research concept note + optional theory and prototype tracks). Owns ``_state.yaml``, enforces the artifact contract, asks the parent session to dispatch fresh artifact-only reviewers for Stage 4 Pass B, Stage 5 and Stage 9 (a sub-agent cannot spawn sub-agents).
   :model: opus
   :version: 4.3.2

Commands
--------

Two slash commands (``paper-implement``, ``replicate``) and two workflow skills (``lit-review``, a skill since v4.1.0,
and ``research-proposal``, new in v4.3.0), all typed the same way:

.. command:: lit-review
   :description: Literature review of a topic: search, claim extraction, synthesis and gaps. PRISMA flow and GRADE only with ``--scope broad``.

.. command:: research-proposal
   :description: Full research proposal in English or Chinese. References are checked against DOI records, and the science-suite agents can review the physics. ``brief.md`` must name the drafting mode, ``full`` or ``assist``.

.. command:: paper-implement
   :description: Implement a paper's core method in JAX or Julia, and by default a minimal experiment.

.. command:: replicate
   :description: Replicate a paper's reported numbers: each claim passes or fails within ``--tolerance``, ending in a report.

The legacy ``/paper-review`` command was removed in v3.4.0 because ``scientific-review`` produces a strictly better ``.docx`` deliverable (journal-adapted Six-Lens analysis with Confidential Comments to Editor).

Stand-alone Workflows
---------------------

The registered ``research-hub`` skill is the entry router: it sends a request to ``scientific-review``, ``research-spark``, ``research-proposal``, ``lit-review``, the methodology skills below, or ``statistical-analysis`` (science-suite) when only a sample size or a test is needed.

Top-level skills that are complete workflows, not hubs or stage specialists:

Skill: scientific-review
^^^^^^^^^^^^^^^^^^^^^^^^

Peer review of a single manuscript (PDF / DOCX / pasted text) through six lenses: domain expertise, methodological rigor, critical thinking, results and data presentation, writing quality, and ethical integrity. Produces a downloadable ``.docx`` referee report (markdown fallback if ``python-docx`` is unavailable). If the user names a target journal, performs a live web search for that journal's reviewer guidelines before structuring the output.

Skill: daily-research-journal
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Slash-only (``/research-suite:daily-research-journal [setup | preview | catchup | status | review]``). Catches up on journal RSS feeds in NetNewsWire, screens new articles against 40 research topics, and files evidence-graded paper notes plus a dated digest into an Obsidian vault. It needs two things this marketplace does not ship: the `netnewswire-mcp <https://github.com/imewei/netnewswire-mcp>`_ server (macOS, with NetNewsWire running) and the `claude-obsidian <https://github.com/AgriciDaniel/claude-obsidian>`_ plugin, whose engine makes every write into the vault as one inspected transaction.

- A helper (``scripts/drj.py``, standard library only, Python 3.11 or newer) does the repeatable work: one retrieval per approved feed, repair of records the server's AppleScript bridge breaks, topic matching with word-boundary acronyms, deduplication against the vault's source ledger, a read budget, and the transaction bundle.
- Evidence levels decide what may be written: a metadata-only record goes to a reading queue and gets no paper note.
- ``setup`` records the vault path, engine location and feed allowlist in ``~/.config/daily-research-journal/``; nothing personal is stored in the plugin. ``preview`` writes nothing into the vault; ``catchup`` applies only after the user approves the inspected plan and, if ``mark_read`` is on, marks the articles it screened as read in NetNewsWire.
- Checked offline by ``scripts/drj_selftest.py`` (fake NetNewsWire server, stub engine) and against the real engine when ``DRJ_TEST_ENGINE`` names a claude-obsidian checkout. Retrieval, screening and reading have been run against a live NetNewsWire.

Skill: _research-commons
^^^^^^^^^^^^^^^^^^^^^^^^

Shared assets for the research-spark skill stack — not a standalone workflow. Other skills reference files here for writing style (``style/writing_constraints.md`` with banned-vocabulary list), code architecture rules (``code_architecture/jax_first_rules.md``, plus ``code_architecture/julia_first_rules.md`` when the prototype track picks Julia), shared templates (``templates/heilmeier.md``, ``templates/reviewer2_persona.md``, ``templates/abstract.md``, ``templates/onepage.md``, ``templates/project_log.md``, ``templates/hostile_self_audit.md``, ``templates/proposal_assembly.md``), and utility scripts (``scripts/style_lint.py``, ``scripts/formalism_code_reconcile.py``, ``scripts/concept_extractor.py``, ``scripts/latex_sanity.py``, ``scripts/artifact_diff.py``).

research-spark Pipeline (9-stage pipeline + optional theory and prototype tracks)
---------------------------------------------------------------------------------

Pipeline orchestrator plus seven specialist skills covering nine stages. Each stage writes one canonical artifact at a canonical path; the next stage consumes it as authoritative input. State lives in ``_state.yaml`` (``schema: 2``) at the project root. The nine stages expand the idea space before narrowing it (decompose, relationship map, competing candidate ideas, two-pass literature, ranking, argument, architecture, minimum viable evidence, adversarial review) and end in a 2-3 page concept note; the pipeline's job is done there. Theory and prototype are optional unnumbered tracks, entered only on explicit request.

Hub: research-spark
^^^^^^^^^^^^^^^^^^^

Only registered entry point for the idea pipeline; the specialists below are sub-skills it loads on demand. A plain-language request (a novelty check, a ranking, the aims, a premortem) jumps straight to the stage that fits. Detects current stage from ``_state.yaml`` + user cue, loads the right stage specialist, enforces canonical paths, preserves prior-stage artifacts when a completed stage is re-entered, tracks the top uncertainty, and logs override of time boxes and gates.

- ``spark-articulator`` — **Stages 1-3.** Raw notes decomposed into eight knowledge-primitive categories with epistemic status, a typed relationship map, and 5-10 competing candidate idea cards from ten intellectual operations. No literature search; no premature convergence. Writes ``01_primitives.md``, ``02_map.md``, ``03_candidates.md``.
- ``landscape-scanner`` — **Stages 4-5.** Two-pass literature investigation (orientation, then adversarial novelty search with gap types and a why-consequential line), honest ``UNVERIFIED: search unavailable`` rather than citing from memory, then weighted ranking with hard-rejection criteria. Writes ``04_landscape.md``, ``05_selection.md``.
- ``falsifiable-claim`` — **Stages 6-7.** Seven-component scientific argument with a central insight, then the research architecture: central claim (hypothesis with ``Refuted if``, or proposition with explicit failure conditions), three aims, dependency check, Fermi feasibility screen. Writes ``06_argument.md``, ``07_architecture.md``.
- ``theory-scaffold`` — **Optional track** (called from Stage 7). Stepwise derivation protocol → LaTeX formalism. Blocks multi-step symbolic leaps, identifies governing dimensionless groups, checks known limits. Writes ``T1_theory.md`` and ``T2_formalism.tex``.
- ``numerical-prototype`` — **Optional track** (called from Stage 8 as the pilot). JAX or Julia solver (chosen per physical system) + three validation passes (analytic-limit recovery, synthetic benchmark, convergence study) → concrete predicted observable. Writes ``T3_prototype.md`` and ``code/``.
- ``experiment-designer`` — **Stage 8.** Minimum Viable Evidence: claim-to-evidence matrix, design table (controls tied to the alternative each rules out), pilot. Optional detailed plan mode keeps the instrument capability map (3x margin rule), DoE matrix, power analysis and risk register. Writes ``08_evidence.md``.
- ``premortem-critique`` — **Stage 9.** Eight reviewer perspectives with fatal / major / minor severity, loop-backs into earlier artifacts, premortem failure narrative with early signals, kill switch, bottleneck route. Writes ``09_review.md``.

research-practice Hub (methodology)
-----------------------------------

For free-form methodology questions that are neither structured pipelines nor peer reviews. The user's own proposal goes to ``research-proposal``.

Hub: research-practice (6 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Meta-orchestrator for the research lifecycle. Routes to the appropriate phase-aligned specialist.

- ``research-methodology`` — **Design phase.** Hypothesis formulation, power analysis, sample-size justification, ablation planning, statistical-test selection *before* data collection. ``statistical-analysis`` (science-suite) computes the sample size or the test.
- ``research-quality-assessment`` — **Evaluate phase.** Score existing work against CONSORT/STROBE/PRISMA/MOOSE, detect red flags (p-hacking, HARKing, selective reporting, circular analysis). Not a .docx deliverable — use ``scientific-review`` for that.
- ``research-paper-implementation`` — **Reproduce phase.** Translate a published paper's methods + appendix into runnable code.
- ``scientific-communication`` — **Write-up phase.** IMRaD structure, abstracts (see ``_research-commons/templates/abstract.md``), technical reports.
- ``evidence-synthesis`` — **Synthesize phase.** PRISMA systematic reviews, meta-analysis (effect-size pooling, I^2/Q heterogeneity), GRADE evidence grading.
- ``beamtime-experiment-log`` — **Run phase.** Pre-run record, per-scan entries and post-run reconciliation for beamtime and experiment series, with a stdlib checker (``scripts/check_log.py``).

Phase to research-spark stage mapping
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When the user is inside an active research-spark project, the pipeline stage supersedes the generic methodology sub-skill — the stage version enforces tighter artifact contracts.

+-------------------------------+----------------------------------------------------+
| research-practice phase       | research-spark stage                               |
+===============================+====================================================+
| Design (research-methodology) | Stage 8: experiment-designer                       |
+-------------------------------+----------------------------------------------------+
| Reproduce (paper-impl)        | Prototype track: numerical-prototype               |
+-------------------------------+----------------------------------------------------+
| Synthesize (evidence-synth)   | Stages 4-5: landscape-scanner                      |
+-------------------------------+----------------------------------------------------+
| Write-up (sci-comm)           | Concept note assembly after Stage 9                |
+-------------------------------+----------------------------------------------------+
| Evaluate (quality-assessment) | Stage 9: premortem-critique                        |
+-------------------------------+----------------------------------------------------+

Adversarial patterns worth knowing
-----------------------------------

These exist because they catch failures the non-adversarial workflow misses.

- **Adversarial novelty search** (Stage 4, Pass B). For 3 to 5 candidates, search for evidence that the idea is already done, rests on a false assumption or is infeasible.
- **Eight-perspective review** (Stage 9). Domain expert, novelty skeptic, theorist, methodologist, statistician, feasibility, funding and impact reviewers grade each objection fatal, major or minor; fatal flaws loop back to the earlier artifact.
- **Stepwise derivation protocol** (theory track). One conceptual step per invocation, with a verification pass (dimensional check, limit check, sanity argument) before the next step. Blocks multi-step symbolic leaps.
- **Instrument capability margin** (Stage 8, detailed plan mode). For each measurable quantity, compute the margin between predicted signal and instrument capability on each axis. Margin < 3x → high-risk measurement requiring explicit mitigation.

Style enforcement
-----------------

Every emitted markdown artifact passes ``_research-commons/scripts/style_lint.py``: no em dashes, no banned vocabulary (*innovative, state-of-the-art, transformative, novel, groundbreaking, cutting-edge*), quantified language preferred.

Cross-suite delegation
----------------------

The ``research-spark-orchestrator`` names the science-suite specialist a track needs, and the main session dispatches it:

+-------------------------------+--------------------------------------------------------------------+
| Delegate to (suite)           | When                                                               |
+===============================+====================================================================+
| ``jax-pro`` (science-suite)   | Prototype-track JAX implementation details (JIT, vmap, integrator) |
+-------------------------------+--------------------------------------------------------------------+
| ``julia-pro`` (science-suite) | Prototype-track SciML/DifferentialEquations.jl, SINDy, stiff-ODE   |
+-------------------------------+--------------------------------------------------------------------+
| ``nonlinear-dynamics-expert`` | Theory track involving bifurcation, chaos, pattern formation       |
| (science-suite)               |                                                                    |
+-------------------------------+--------------------------------------------------------------------+
| ``statistical-physicist``     | Theory track for correlation functions, Langevin/Fokker-Planck,    |
| (science-suite)               | critical phenomena                                                 |
+-------------------------------+--------------------------------------------------------------------+
| ``simulation-expert``         | Prototype track when the prototype is MD or Monte Carlo            |
| (science-suite)               |                                                                    |
+-------------------------------+--------------------------------------------------------------------+

Hooks
-----

4 hook events (``hooks/hooks.json``):

- ``SessionStart`` — Report the research-spark stage in progress (``current_stage`` in ``_state.yaml``)
- ``PostToolUse`` — Completeness check on ``scientific-review`` deliverables (``reviews/*.md`` / ``*.docx``) after Write or Bash
- ``SubagentStop`` — Verify stage artifacts when ``research-spark-orchestrator`` stops and send it back once if one is missing; silent for other agents
- ``TaskCompleted`` — Log research tasks to ``.research-log.jsonl`` (audit trail) and prompt stage-artifact commit before advancing

Beyond these, adversarial patterns and style linting remain enforced inside skill workflows (``_research-commons/scripts/style_lint.py``), so they run deterministically without depending on CLI event schemas.

Requirements
------------

**scientific-review**
   ``python-docx`` for .docx generation (markdown fallback), ``pandoc`` for DOCX ingestion, ``pdftotext`` / ``pypdf`` / ``pymupdf`` for PDF.

**research-spark stack**
   Python 3.12+, ``uv`` for dependency resolution. Stage-specific: ``sympy`` (theory-scaffold), ``scipy`` + ``pyyaml`` (experiment-designer), ``jax`` + ``jaxlib`` or a Julia environment (``@sciml``/``@bayes``/``@pinn``, ``Project.toml`` + ``Manifest.toml``) for numerical-prototype, ``pdflatex`` (latex_compile_check.sh). All scripts install locally via ``uv add``, never globally.

Project directory layout (research-spark)
------------------------------------------

.. code-block:: text

   <workspace>/<idea-slug>/
   |-- _state.yaml
   |-- idea_canvas.md
   |-- project_log.md
   |-- proposal_draft.md        # concept note, after workspace_check.py exits 0
   |-- artifacts/
   |   |-- 01_primitives.md
   |   `-- ... 09_review.md
   `-- code/                    # only if the prototype track runs
       |-- pyproject.toml
       |-- src/<slug>/
       `-- tests/
