# Command Reference

**13 Registered Commands** | **10 Workflow Skills** | **Version:** 4.3.0

Every command file is declared in its suite's `plugin.json` and typed as a `/slash-command`.

---

## Registered Commands

### Dev Suite (`dev-suite`) — 9 Commands

| Command | Description |
|---------|-------------|
| `/double-check` | Final check of finished work against its requirements: lint, types, tests and a security scan, plus a manual review in standard and enterprise modes |
| `/modernize` | Migrate a legacy codebase or framework: assess first, then migrate incrementally (strangler fig or branch by abstraction) |
| `/run-all-tests` | Find the root cause of each test failure; with `--fix`, repair and rerun up to a capped number of iterations; to write scientific tests use `/test-generate` |
| `/smart-debug` | Debug numerical and scientific code: NaN/inf, JAX tracer errors, shape mismatches, Julia type instability, unstable solvers |
| `/test-generate` | Write tests for numerical code: analytic-solution precision, invariants, JAX transforms, Julia type stability |
| `/workflow-automate` | Automated CI/CD workflow generation for GitHub Actions and GitLab CI |
| `/review-pr` | Multi-agent PR review: 6-agent parallel fan-out, report-only, PR-scoped (adopted from `ecc`); for a single pass use `/code-review` |
| `/commit` | Analyzed, quality-scored, atomic git commits with conventional commit format (restored from v3.4.1) |
| `/refactor-clean` | Code refactoring toward SOLID principles and reduced code smell, standalone or path-scoped (restored from v3.4.1) |

### Research Suite (`research-suite`) — 2 Commands

| Command | Description |
|---------|-------------|
| `/paper-implement` | Implement a paper's core method in JAX or Julia, and by default a minimal experiment (`--section` selects one part) |
| `/replicate` | Replicate a paper's reported numbers: each claim passes or fails within `--tolerance`, ending in a report |

### Science Suite (`science-suite`) — 2 Commands

| Command | Description |
|---------|-------------|
| `/analyze-data` | Compare groups or test a hypothesis: picks the statistical test, checks assumptions, reports effect sizes and plots the result |
| `/run-experiment` | Design and run a reproducible experiment with controls, seeds, logging and analysis |

## Workflow Skills

Typed the same way as commands, but each lives in a skill directory so it can carry reference files or scripts.
`/research-proposal` and `/statistical-analysis` are new in v4.3.0; the others were commands until v4.1.0.

| Skill | Suite | Description |
|-------|-------|-------------|
| `/docs` | `dev-suite` | Unified documentation management — generate, update, and sync |
| `/eng-feature-dev` | `dev-suite` | Scientific feature development across science-suite and research-suite agents |
| `/fix-commit-errors` | `dev-suite` | Diagnose and fix CI/CD failures by analyzing logs and rerunning workflows. User-invoked only |
| `/git-branch` | `dev-suite` | Finish, clean up or roll back a branch, or manage Git worktrees |
| `/code-review` | `dev-suite` | Single-pass review of local changes or a GitHub PR |
| `/lit-review` | `research-suite` | Literature review of a topic: search, claim extraction, synthesis and gaps; PRISMA flow and GRADE only with `--scope broad` |
| `/research-proposal` | `research-suite` | Full research proposal (PhD, 开题报告, grant, facility time) with references checked against DOI records and an optional science-suite review |
| `/md-sim` | `science-suite` | Molecular dynamics simulation setup, running, and trajectory analysis |
| `/benchmark` | `science-suite` | Scientific code benchmarking across backends and hardware targets |
| `/statistical-analysis` | `science-suite` | Group comparisons, trends, equivalence and sample size from research data, with the write-up |

`/commit` is still a command but is user-invoked only (`disable-model-invocation: true`), as are `/analyze-data` and `/fix-commit-errors`.

---

## Depth Flags

Six commands take a flag that sets how much they do:

| Command | Flags |
|---------|-------|
| `/commit` | `--quick` |
| `/double-check` | `--quick`, `--standard`, `--enterprise` |
| `/modernize` | `--mode quick`, `--mode standard`, `--mode deep` |
| `/refactor-clean` | `--quick`, `--comprehensive` |
| `/smart-debug` | `--quick-triage`, `--standard-debug`, `--deep-rca` |
| `/workflow-automate` | `--mode=quick-start`, `--mode=standard`, `--mode=enterprise` |

---

## Hub Skill Routing

Commands often invoke hub skills, which route to specialized sub-skills automatically. For example, `/smart-debug` may trigger the `debugging-toolkit` sub-skill through the `dev-workflows` hub. See the suite reference docs for full hub → sub-skill mappings.

---

## Resources

- [Agent Reference](agents.md)
- [Quick Reference Cheatsheet](cheatsheet.md)
- [Integration Map](../integration-map.rst) — Suite dependencies and MCP server roles
- [Glossary](../glossary.rst) — Key terms (Hub Skill, Sub-Skill, Routing Decision Tree)

*Generated from v4.3.0 validated marketplace data.*
