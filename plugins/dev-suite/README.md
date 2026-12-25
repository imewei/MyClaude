# Dev Suite

Unified software development lifecycle suite covering architecture, implementation, CI/CD,
testing, debugging, and deployment. Merges engineering, infrastructure, and quality into one
suite for zero-friction cross-concern agent delegation.

## Overview

Dev Suite covers the complete software development lifecycle with 12 specialized agents
(2 opus, 8 sonnet, 2 haiku), 9 registered slash commands, and 21 registered skills (hubs and workflow skills) routing to
34 sub-skills. From architecture design through CI/CD to production debugging, every
engineering workflow is covered. An agent names the next agent and the main session dispatches it:
software-architect points to quality-specialist for security audits, sre-expert to
automation-engineer for pipeline fixes. Six of the twelve agents (`code-reviewer`,
`comment-analyzer`, `pr-test-analyzer`, `silent-failure-hunter`, `type-design-analyzer`,
`code-simplifier`) run as `/review-pr`'s parallel fan-out passes, not standalone (except `code-simplifier`, also used by
`/refactor-clean`).

## Quick Start / Usage Examples

```bash
# Scientific feature development with guided phases
/eng-feature-dev build neural-ode-parameter-estimation --framework jax

# Run all tests and fix failures (without --fix it only reports)
/run-all-tests --fix

# Validate before shipping (10-dimension check)
/double-check --deep --security

# Ask the architect to design a system
@software-architect "Design a microservice for payment processing"
```

## Features

- **Architecture & Design**: Scalable backend systems, microservices, REST/GraphQL/gRPC APIs,
  and modernization planning.
- **Full-Stack Implementation**: Web, iOS, Android (React, Next.js, Flutter),
  systems programming (C/C++/Rust/Go), and CLI tools.
- **CI/CD & DevOps**: GitHub Actions, GitLab CI, Kubernetes, Terraform, and multi-cloud (AWS/Azure/GCP) infrastructure.
- **Testing & Quality**: Comprehensive test automation, code review, security auditing, and E2E testing with Playwright.
- **Debugging**: AI-assisted root cause analysis, log correlation, memory profiling, and production incident resolution.
- **Observability**: Prometheus, Grafana, distributed tracing, SLO/SLI monitoring, and incident response.
- **Documentation**: Technical writing, API docs, tutorials, and architecture documentation.

## Agents

| Agent | Model | Specialization |
|-------|-------|----------------|
| `software-architect` | opus | Backend systems, microservices, API design |
| `app-developer` | sonnet | Web/mobile apps, React, Next.js, Flutter |
| `automation-engineer` | sonnet | CI/CD pipelines, GitHub Actions, Git workflows |
| `sre-expert` | sonnet | Reliability, observability, SLO/SLI, incidents |
| `quality-specialist` | opus | Code review, security audit, test automation |
| `documentation-expert` | haiku | Technical docs, manuals, tutorials |
| `code-reviewer` | sonnet | `/review-pr` fan-out: full CRITICAL→LOW checklist pass |
| `comment-analyzer` | haiku | `/review-pr` fan-out: comment accuracy and rot |
| `pr-test-analyzer` | sonnet | `/review-pr` fan-out: PR test coverage quality |
| `silent-failure-hunter` | sonnet | `/review-pr` fan-out: swallowed errors, bad fallbacks |
| `type-design-analyzer` | sonnet | `/review-pr` fan-out: illegal-state-unrepresentable types |
| `code-simplifier` | sonnet | `/review-pr` fan-out, or standalone via `/refactor-clean` |

## Commands (9 registered)

| Command | Description |
|---------|-------------|
| `/commit` | Analyzed, quality-scored, atomic git commits |
| `/double-check` | Final check of finished work: lint, types, tests, security scan |
| `/modernize` | Legacy modernization and migration planning |
| `/refactor-clean` | Refactor code toward SOLID principles and reduced code smell |
| `/review-pr` | Multi-agent PR review: 6-agent parallel fan-out, report-only |
| `/run-all-tests` | Diagnose test failures; with `--fix`, repair and rerun until green or capped |
| `/smart-debug` | Debug numerical and scientific code (NaN, JAX tracing, Julia type stability) |
| `/test-generate` | Write tests for numerical and scientific code |
| `/workflow-automate` | Automate repeatable engineering workflows |

## Skills (21 registered → 34 sub-skills)

`/git-branch` (finish, clean, rollback, worktree) and `/code-review` (local diff or PR) are
skills: typed like commands, each loads one reference file per action or mode. So are `/docs`
(documentation generation and sync), `/eng-feature-dev` (scientific feature development) and
`/fix-commit-errors` (fix failing GitHub Actions runs; user-invoked only).

Covers the complete SDLC:

- **Architecture**: API design, auth patterns, microservices, monorepo management, GraphQL
- **Data & Storage**: Database patterns (ORMs, migrations), caching (Redis), search (Elasticsearch)
- **Implementation**: TypeScript, Python, async patterns, SQL optimization, error handling, WebSocket
- **Infrastructure**: Git workflows, GitHub Actions, GitLab CI, Prometheus, Grafana,
  secrets management, Docker/K8s, cloud providers (AWS/GCP/Azure), message queues
- **Quality**: Code review, debugging toolkit, test automation, E2E testing, validation,
  accessibility (WCAG), mobile testing
- **Documentation**: Standards and best practices
- **Plan, build, review with several agents**: `herdr-plan` (spec and plan with superpowers, reviewed until ready),
  `herdr-build` (the plan built task by task, each task reviewed until every agent confirms) and `herdr-review`
  (review, verification, debugging, cross-analysis); `herdr-tui-plan`, `herdr-tui-build` and `herdr-tui-review`
  are the same under the Herdr TUI. Claude leads and Codex reviews; `agy` and `omp` join only when the prompt names them
- **Skill routing**: `jev-skill-router` (asks TypeSafe Jev which installed skill fits a task,
  if any; advisory, needs a `TYPESAFE_API_KEY`)
- **Agent routing**: `jev-agent-router` (asks TypeSafe Jev which installed subagent should take a task or
  subtask, if any; imports the skill router's engine, same key)

## Hooks (6 events)

| Event | Purpose |
|-------|---------|
| SessionStart | Auto-detect project stack (language, framework, test runner) |
| UserPromptSubmit | Hint the matching hub skill when the prompt matches its domain (not on unrelated prompts) |
| PostToolUse | Auto-lint suggestions after Write/Edit (Python, JS/TS) |
| TaskCompleted | Remind to validate, and suggest a commit when changes are uncommitted |
| SessionEnd | Persist structured progress summary for next session |
| Stop | Block one premature stop while this session leads a Herdr run that owes a move |

(`ExecutionError` was removed in v3.4.0 — not supported by the CC v2.1.126 CLI event schema.)

## Integration / Workflow

An agent cannot start another one; it names the next agent and the main session dispatches it. `software-architect`
points to `quality-specialist` for security audits, `sre-expert` to `automation-engineer` for pipeline fixes, and
`quality-specialist` to `documentation-expert` for documentation. Outside the suite, `app-developer` and
`software-architect` name `ml-expert` (science-suite), and `quality-specialist` names `research-expert` (research-suite).
See `docs/integration-map.rst` for the full delegation graph.

## Installation

```bash
# Add the marketplace
/plugin marketplace add imewei/MyClaude

# Install the suite
/plugin install dev-suite@scientific-computing-workflows
```

After installation, restart Claude Code for changes to take effect.

## License

MIT License
