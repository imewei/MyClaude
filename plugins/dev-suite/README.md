# Dev Suite

Unified software development lifecycle suite covering architecture, implementation, CI/CD,
testing, debugging, and deployment. Merges engineering, infrastructure, and quality into one
suite for zero-friction cross-concern agent delegation.

## Overview

Dev Suite covers the complete software development lifecycle with 12 specialized agents
(2 opus, 8 sonnet, 2 haiku), 14 registered slash commands, and 12 hub skills routing to
36 sub-skills. From architecture design through CI/CD to production debugging, every
engineering workflow is covered. Agents delegate across specializations automatically —
software-architect delegates to quality-specialist for security audits, sre-expert hands
off to automation-engineer for pipeline fixes. Six of the twelve agents (`code-reviewer`,
`comment-analyzer`, `pr-test-analyzer`, `silent-failure-hunter`, `type-design-analyzer`,
`code-simplifier`) run only as `/review-pr`'s parallel fan-out passes, not standalone.

## Quick Start / Usage Examples

```bash
# End-to-end feature development with guided phases
/eng-feature-dev "Add user authentication with OAuth2"

# Run all tests and auto-fix failures
/run-all-tests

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

## Commands (14 registered)

| Command | Description |
|---------|-------------|
| `/code-review` | Single-pass review of local diffs or a PR, can publish via `gh pr review` |
| `/commit` | Analyzed, quality-scored, atomic git commits |
| `/docs` | Documentation generation and sync |
| `/double-check` | Multi-dimensional validation (security, perf, a11y) |
| `/eng-feature-dev` | End-to-end guided feature development |
| `/fix-commit-errors` | Auto-fix GitHub Actions failures |
| `/git-branch` | Full branch lifecycle: `finish` (review, commit, push, merge, sync, cleanup — default), `clean` (merged/stale sweep), `rollback` (reset/revert), `worktree` (add/list/remove/prune/migrate) |
| `/modernize` | Legacy modernization and migration planning |
| `/refactor-clean` | Refactor code toward SOLID principles and reduced code smell |
| `/review-pr` | Multi-agent PR review: 6-agent parallel fan-out, report-only |
| `/run-all-tests` | Iterative test-and-fix until green |
| `/smart-debug` | Intelligent debugging with multi-mode RCA |
| `/test-generate` | Generate comprehensive test suites |
| `/workflow-automate` | Automate repeatable engineering workflows |

## Skills (12 hubs → 36 sub-skills)

Covers the complete SDLC:

- **Architecture**: API design, auth patterns, microservices, monorepo management, GraphQL
- **Data & Storage**: Database patterns (ORMs, migrations), caching (Redis), search (Elasticsearch)
- **Implementation**: TypeScript, Python, async patterns, SQL optimization, error handling, WebSocket
- **Infrastructure**: Git workflows, GitHub Actions, GitLab CI, Prometheus, Grafana,
  secrets management, Docker/K8s, cloud providers (AWS/GCP/Azure), message queues
- **Quality**: Code review, debugging toolkit, test automation, E2E testing, validation,
  accessibility (WCAG), mobile testing
- **Documentation**: Standards and best practices
- **Multi-agent review**: `three-brain-tui` (Herdr TUI on supercomputers: Codex + OMP) and
  `three-brain-gui` (Herdr GUI on a laptop or desktop: Codex + Antigravity)
- **Multi-agent delivery**: `herdr-flow` (Herdr GUI: reviewed plan, worktree build, bounded
  review by Codex plus agy or OMP, draft PR)
- **Skill routing**: `jev-skill-router` (asks TypeSafe Jev which installed skill fits a task,
  if any; advisory, needs a `TYPESAFE_API_KEY`)

## Hooks (7 events)

| Event | Purpose |
|-------|---------|
| SessionStart | Auto-detect project stack (language, framework, test runner) |
| UserPromptSubmit | Hint the matching hub skill when the prompt matches its domain (not on unrelated prompts) |
| PostToolUse | Auto-lint suggestions after Write/Edit (Python, JS/TS) |
| SubagentStop | Collect results from quality-specialist |
| TaskCompleted | Trigger validation checks and suggest git commit |
| SessionEnd | Persist structured progress summary for next session |
| StopFailure | Capture context when /stop fails mid-operation |

(`ExecutionError` was removed in v3.4.0 — not supported by the CC v2.1.126 CLI event schema.)

## Integration / Workflow

Dev Suite agents delegate across specializations automatically: `software-architect` delegates
to `quality-specialist` for security audits, `sre-expert` hands off to `automation-engineer` for
pipeline fixes, `quality-specialist` coordinates with `documentation-expert` on documentation quality.
Cross-suite, dev-suite delegates *out* to `science-suite` when ML/DL/physics expertise is needed.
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
