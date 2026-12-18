# Quick Reference Cheatsheet

**3 Suites** | **27 Agents** | **13 Registered Commands** | **46 Registered Skills** (routing to 176 sub-skills; 222 SKILL.md on disk)
**Version:** 4.1.0

---

## The Hub Architecture

MyClaude v4.1.0 uses a **hub-skill architecture**: skills are organized into hub skills (meta-orchestrators) that route to specialized sub-skills. Only hubs are declared in `plugin.json`; sub-skills are discovered through hub routing trees.

```
plugin.json → hub skill → routing decision tree → sub-skill
```

---

## Suite Overview

### 1. Dev Suite (`dev-suite`)

**Purpose:** Full-stack engineering, infrastructure, CI/CD, quality, and debugging.

| Component | Count | Details |
|-----------|-------|---------|
| Agents | 12 | 2 opus, 8 sonnet, 2 haiku (6 original + 6 `/review-pr` fan-out agents adopted from `ecc`) |
| Commands | 9 registered | `/double-check`, `/modernize`, `/run-all-tests`, `/smart-debug`, `/test-generate`, `/workflow-automate`, `/review-pr`, `/commit`, `/refactor-clean` |
| Skills | 26 registered → 34 sub | docs (`/docs`), eng-feature-dev (`/eng-feature-dev`), fix-commit-errors (`/fix-commit-errors`, user-invoked), dev-hub, two-brain-tui, two-brain-gui, three-brain-tui, three-brain-gui, three-brain-flow, two-brain-flow, herdr-plan, herdr-build, herdr-review, herdr-tui-plan, herdr-tui-build, herdr-tui-review, jev-skill-router, git-branch (`/git-branch`: finish/clean/rollback/worktree), code-review (`/code-review`), architecture-and-infra, backend-patterns, ci-cd-pipelines, data-and-security, dev-workflows (includes `config-gc`, adopted from `ecc`), observability-and-sre, testing-and-quality |
| Hooks | 7 events | SessionStart, UserPromptSubmit, PostToolUse, SubagentStop, TaskCompleted, SessionEnd, StopFailure |

### 2. Research Suite (`research-suite`)

**Purpose:** Peer review, research-spark pipeline (9-stage pipeline + optional theory and prototype tracks), and methodology orchestration.

| Component | Count | Details |
|-----------|-------|---------|
| Agents | 2 | research-expert (opus), research-spark-orchestrator (opus) |
| Commands | 2 registered | `/paper-implement`, `/replicate` |
| Skills | 5 registered → 14 sub | lit-review (`/lit-review`), research-hub, research-spark, scientific-review, daily-research-journal (slash-only) (the seven spark stage skills and research-practice are sub-skills reached through their hubs) |
| Hooks | 4 events | SessionStart (artifact-resume), PostToolUse (scientific-review deliverable check), SubagentStop (research-spark artifact check), TaskCompleted (audit log) |

### 3. Science Suite (`science-suite`)

**Purpose:** HPC, physics simulations, ML/DL, Julia, JAX, and nonlinear dynamics.

| Component | Count | Details |
|-----------|-------|---------|
| Agents | 13 | 4 opus, 9 sonnet |
| Commands | 2 registered | `/analyze-data`, `/run-experiment` |
| Skills | 23 registered → 128 sub | md-sim (`/md-sim`), benchmark (`/benchmark`), science-hub, advanced-simulations, bayesian-inference, continuum-mechanics-and-rheology, deep-learning, deep-learning-hub, jax-computing, julia-language, julia-ml-and-dl, llm-and-ai, machine-learning, ml-and-data-science, ml-deployment, nonlinear-dynamics, parallel-computing, research-and-domains, sciml-and-diffeq, simulation-and-hpc, statistical-physics, statistical-physics-hub, time-series-analysis |
| Hooks | 5 events | SessionStart, UserPromptSubmit, PostToolUse, SessionEnd, SubagentStop |

**Total hook events across all suites:** 16

---

## Common Workflows

### Engineering Feature Development
1. `@software-architect` — design the system
2. `/eng-feature-dev` — implement the core logic
3. `/test-generate` — create tests
4. `/double-check` — validate before submitting

### Scientific Simulation
1. `@simulation-expert` — design the simulation
2. `@jax-pro` or `@julia-pro` — implement numerical kernels
3. `@research-expert` — analyze and visualize results

### Research (idea to plan)
1. `@research-spark-orchestrator` — drive the pipeline
2. Nine stages emit `01_primitives.md` → `09_review.md` into `artifacts/`, then, once `research-spark/scripts/workspace_check.py <workspace>` exits 0, a 2-3 page `proposal_draft.md` concept note; theory and prototype are optional tracks (`T1_theory.md`, `T2_formalism.tex`, `T3_prototype.md`) on request
3. `SubagentStop` hook verifies each stage artifact before advancing

### Peer Review (manuscript to .docx)
1. Skill auto-triggers on "review this paper" phrasings
2. `scientific-review` produces a journal-adapted Six-Lens referee report
3. Output: `.docx` (with `python-docx`) or markdown fallback

---

## Model Tier Quick Reference

| Tier | Count | Use Case | Agents |
|------|-------|----------|--------|
| **opus** | 8 | Architect: research, planning, review/audit, theory | software-architect, quality-specialist, research-expert, research-spark-orchestrator, continuum-mechanics-engineer, neural-network-master, nonlinear-dynamics-expert, statistical-physicist |
| **sonnet** | 17 | Contractor: code edits, implementation, debugging | app-developer, automation-engineer, sre-expert, jax-pro, julia-pro, julia-implementer, pinn-engineer, ml-expert, julia-ml-hpc, python-pro, sci-workflow-engineer, simulation-expert, code-reviewer, pr-test-analyzer, silent-failure-hunter, type-design-analyzer, code-simplifier |
| **haiku** | 2 | Mechanical doc generation and comment checks | documentation-expert, comment-analyzer |

---

## Installation

```bash
# Add the marketplace
/plugin marketplace add imewei/MyClaude

# Install suites
/plugin install dev-suite@scientific-computing-workflows
/plugin install research-suite@scientific-computing-workflows
/plugin install science-suite@scientific-computing-workflows
```

---

## Resources

- [Agent Reference](agents.md) — All 27 agents with model tiers and delegation patterns
- [Commands Reference](commands.md) — 13 registered commands
- [Integration Map](../integration-map.rst) — Suite dependencies, MCP server roles, skill coverage
- [Glossary](../glossary.rst) — Hub Skill, Sub-Skill, Routing Decision Tree
- [GitHub Repository](https://github.com/imewei/MyClaude)

*Generated from v4.1.0 validated marketplace data.*
