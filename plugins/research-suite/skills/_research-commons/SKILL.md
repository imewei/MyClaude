---
name: _research-commons
disable-model-invocation: true
description: Internal-only resource directory for the research-spark skill stack. Do not select this skill directly for user prompts. Load it only when another research-spark skill (spark-articulator, landscape-scanner, falsifiable-claim, theory-scaffold, numerical-prototype, experiment-designer, premortem-critique) explicitly references its files for writing style, code architecture rules, shared templates, or utility scripts.
---

# research-commons

Shared assets for the research-spark skill stack. Not a standalone workflow.

## Contents

- `style/`: writing conventions enforced across all emitted artifacts
  - `writing_constraints.md`: banned vocabulary, em-dash prohibition, quantified-over-qualitative preference
  - `citation_style.md`: APS PRL-style conventions
  - `figure_standards.md`: font, size, colormap conventions

- `code_architecture/`: conventions every code-emitting skill must follow
  - `jax_first_rules.md`: no Python loops in physics cores, vmap/jit discipline, PRNGkey handling
  - `env_conventions.md`: Python 3.12+, uv, pyproject.toml layout
  - `testing_conventions.md`: pytest, property-based tests for invariants
  - `repo_layout.md`: standard directory structure matching homodyne/heterodyne/RheoJax
  - `julia_first_rules.md`: Julia counterpart to the four files above (env choice, type stability, package layout, testing, juliacall bridge), used when the numerical-prototype track picks Julia over JAX

- `templates/`: cross-cutting templates used by more than one skill
  - `reviewer2_persona.md`: adversarial-reviewer prompts, one per Stage 9 perspective plus a novelty-skeptic prompt for Stage 4 Pass B
  - `heilmeier.md`: seven-question catechism (plain-language skeleton of the concept note abstract)
  - `onepage.md`: one-page summary format (optional end step of Stage 9, premortem-critique)
  - `abstract.md`: shared abstract structure with length variants (used anywhere an abstract is written)
  - `project_log.md`: orchestrator's log format
  - `hostile_self_audit.md`: Stage 9 procedure (eight reviewer perspectives, severity rubric, loop-back rule, kill switch, bottleneck route)
  - `proposal_assembly.md`: reverse-order assembly of the 2-3 page concept note `proposal_draft.md`, plus the two-day sprint time budget (core checkpoint)
  - `idea_canvas.md`: the single living canvas (sections A-I) every stage updates

- `scripts/`: utilities invoked by multiple skills
  - `style_lint.py`: flags banned vocabulary and em dashes in emitted markdown
  - `uncertainty.py`: checks the shared `## Weakest assumption` block every Stage 4-9 artifact ends with
  - `latex_sanity.py`: LaTeX compilation and undefined-reference check
  - `artifact_diff.py`: compares iterations of an artifact across stages
  - `concept_extractor.py`: extracts key concepts from the Stage 1 or 3 artifact to seed the Stage 4 literature queries
  - `formalism_code_reconcile.py`: checks symbol correspondence between T2_formalism.tex and prototype-track code

## How other skills use this directory

Skills reference files here with `../_research-commons/` relative paths from their own SKILL.md:
```text
../_research-commons/style/writing_constraints.md
../_research-commons/code_architecture/jax_first_rules.md
../_research-commons/scripts/style_lint.py
```

(When this stack was developed against `~/.claude/skills/`, the references were flat `_research-commons/...`; the `../` prefix is the plugin-layout equivalent.)

Every code-emitting skill (theory-scaffold, numerical-prototype) loads `code_architecture/` before writing any code. Every markdown-emitting skill runs `scripts/style_lint.py` against its output before finalizing.
