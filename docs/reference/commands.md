# Command Reference

**13 Registered Commands** | **6 Workflow Skills** | **0 Skill-Invoked Commands** | **Version:** 4.2.0

Commands fall into two categories:
- **Registered commands** are declared in `plugin.json` and available as user-facing `/slash-commands`.
- **Skill-invoked commands** exist on disk but are not registered in manifests — they are triggered by skills, not directly by users.

---

## Registered Commands

### Dev Suite (`dev-suite`) — 9 Commands

| Command | Description |
|---------|-------------|
| `/double-check` | Multi-dimensional validation with automated testing and security scanning |
| `/modernize` | Legacy code migration using Strangler Fig pattern |
| `/run-all-tests` | Iteratively run and fix all tests until zero failures; to write scientific tests use `/test-generate` |
| `/smart-debug` | Intelligent debugging with multi-mode execution and automated RCA |
| `/test-generate` | Generate comprehensive test suites with scientific computing support |
| `/workflow-automate` | Automated CI/CD workflow generation for GitHub Actions and GitLab CI |
| `/review-pr` | Multi-agent PR review: 6-agent parallel fan-out, report-only, PR-scoped (adopted from `ecc`); for a single pass use `/code-review` |
| `/commit` | Analyzed, quality-scored, atomic git commits with conventional commit format (restored from v3.4.1) |
| `/refactor-clean` | Code refactoring toward SOLID principles and reduced code smell, standalone or path-scoped (restored from v3.4.1) |

### Research Suite (`research-suite`) — 2 Commands

| Command | Description |
|---------|-------------|
| `/paper-implement` | Reproduce a research paper end-to-end: theory → code → validation |
| `/replicate` | Computational replication of published experiments with deviation analysis |

### Science Suite (`science-suite`) — 2 Commands

| Command | Description |
|---------|-------------|
| `/analyze-data` | Analyze data files with statistical tests, visualization, and reporting |
| `/run-experiment` | Design and execute computational experiments with hypothesis tracking |

## Workflow Skills

Typed the same way as commands, but each lives in a skill directory so it can carry reference files or scripts.
Converted from commands in v4.1.0, alongside `/git-branch` and `/code-review`.

| Skill | Suite | Description |
|-------|-------|-------------|
| `/docs` | `dev-suite` | Unified documentation management — generate, update, and sync |
| `/eng-feature-dev` | `dev-suite` | Scientific feature development across science-suite and research-suite agents |
| `/fix-commit-errors` | `dev-suite` | Diagnose and fix CI/CD failures by analyzing logs and rerunning workflows. User-invoked only |
| `/lit-review` | `research-suite` | Systematic literature review with PRISMA-compliant search and evidence synthesis |
| `/md-sim` | `science-suite` | Molecular dynamics simulation setup, running, and trajectory analysis |
| `/benchmark` | `science-suite` | Scientific code benchmarking across backends and hardware targets |

`/commit` is still a command but is user-invoked only (`disable-model-invocation: true`), as is `/fix-commit-errors`.

---

## Skill-Invoked Commands

These commands exist on disk and are triggered by skills during workflows. They are **not** available as direct `/slash-commands`.

### Dev Suite — 0 Skill-Invoked

No unregistered command files on disk. All 9 dev-suite commands are registered slash commands. `/git-branch` and `/code-review` are skills since v4.1.0: they are typed the same way, and load one reference file per action or mode.

### Science Suite — 0 Skill-Invoked

No unregistered command files on disk. `analyze-data` and `run-experiment` were registered in v4.0.0; both remain registered slash commands; `md-sim` and `benchmark` are workflow skills.

### Research Suite — 0 Skill-Invoked

No unregistered command files on disk. Both research-suite commands are registered slash commands (see above); everything else (`scientific-review`, the `research-spark` pipeline, `research-practice` hub) is skill-driven.

---

## Execution Modes

Most commands support three execution modes via `--mode=<mode>`:

| Mode | Scope | Description |
|------|-------|-------------|
| **quick** | Fast | Syntax checking, basic scaffolding |
| **standard** | Full | Complete implementation with testing |
| **comprehensive** | Deep | Advanced features, compliance, CI/CD |

---

## Hub Skill Routing

Commands often invoke hub skills, which route to specialized sub-skills automatically. For example, `/smart-debug` may trigger the `debugging-toolkit` sub-skill through the `dev-workflows` hub. See the suite reference docs for full hub → sub-skill mappings.

---

## Resources

- [Agent Reference](agents.md)
- [Quick Reference Cheatsheet](cheatsheet.md)
- [Integration Map](../integration-map.rst) — Suite dependencies and MCP server roles
- [Glossary](../glossary.rst) — Key terms (Hub Skill, Sub-Skill, Routing Decision Tree)

*Generated from v4.2.0 validated marketplace data.*
