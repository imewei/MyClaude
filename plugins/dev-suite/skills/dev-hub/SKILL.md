---
name: dev-hub
description: Use when a software-development request spans several areas or no more specific dev-suite skill clearly fits. The fallback router for backend APIs, architecture and containers, tests and code review, CI/CD, observability and incidents, databases, caching, auth and secrets, Git workflow, documentation, debugging, Airflow, and web or mobile app UI. When one hub, /docs, eng-feature-dev or a herdr-* skill clearly fits, use that directly.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Open the target the tree selects before looking for inputs or answering.** This hub routes; the method, and which inputs it needs, are in the target. Invoke the hub or skill it names with the Skill tool, then follow that hub's own tree.

# Dev Suite (dev-hub)

Top-level entry point consolidating all dev-suite hub skills into a single router.

## Expert Agents

- **`app-developer`** — Full-stack application development: React/Next.js web, Flutter/React Native/Swift/Kotlin mobile, performance & accessibility
- **`automation-engineer`** — CI/CD pipeline architecture: GitHub Actions/GitLab CI, git workflow automation, release engineering, build optimization
- **`documentation-expert`** — Technical documentation architecture: API references, ADRs, tutorials, docs-as-code (Diátaxis framework)
- **`quality-specialist`** — Code quality & scientific-computing validation: numerical precision/reproducibility audits (JAX/Julia), plus OWASP security review and test strategy design
- **`software-architect`** — System and backend architecture: service boundaries, REST/GraphQL/gRPC API strategy, technical governance
- **`sre-expert`** — Site reliability engineering: observability (metrics/logs/traces), SLOs/error budgets, incident response, capacity engineering

## Hub Skills

- [backend-patterns](../backend-patterns/SKILL.md) — Async Python/FastAPI services for scientific workflows, REST, message queues
- [architecture-and-infra](../architecture-and-infra/SKILL.md) — System design, microservices, clean architecture, Terraform/K8s
- [testing-and-quality](../testing-and-quality/SKILL.md) — TDD, test automation, e2e testing, code quality
- [ci-cd-pipelines](../ci-cd-pipelines/SKILL.md) — GitHub Actions, GitLab CI, deployment pipelines
- [observability-and-sre](../observability-and-sre/SKILL.md) — Prometheus, Grafana, SLOs, distributed tracing, incident response
- [data-and-security](../data-and-security/SKILL.md) — Databases, SQL optimization, secrets management, auth patterns
- [dev-workflows](../dev-workflows/SKILL.md) — Git workflow, documentation, debugging, Airflow pipelines
- [jev-skill-router](../jev-skill-router/SKILL.md) — Pick which installed skill fits a task, if any, by asking TypeSafe Jev to rank the catalog; advisory, with no-skill and unsure outcomes
- [jev-agent-router](../jev-agent-router/SKILL.md) — Pick which installed subagent should take a task or subtask, if any, by asking TypeSafe Jev to rank the agents; advisory, with no-agent and unsure outcomes
- [herdr-plan](../herdr-plan/SKILL.md) — Herdr GUI: brainstorm a spec and write a plan with superpowers, reviewed by Codex (plus agy or OMP when named) until ready, then a PR
- [herdr-build](../herdr-build/SKILL.md) — Herdr GUI: build a plan task by task, each task reviewed, debugged and fixed until every agent confirms, then a draft PR
- [herdr-review](../herdr-review/SKILL.md) — Herdr GUI: review, verify, debug or cross-analyse a change with Codex (plus agy or OMP when named), each reviewing independently
- [herdr-tui-plan](../herdr-tui-plan/SKILL.md) — the same as herdr-plan under the Herdr TUI on supercomputers
- [herdr-tui-build](../herdr-tui-build/SKILL.md) — the same as herdr-build under the Herdr TUI on supercomputers
- [herdr-tui-review](../herdr-tui-review/SKILL.md) — the same as herdr-review under the Herdr TUI on supercomputers

Herdr GUI means `HC_TERMINAL_ID` is set and `HERDR_ENV` is not; Herdr TUI means `HERDR_ENV=1`.

## Routing Decision Tree

```
What is the primary concern?
|
+-- Server-side REST or GraphQL API (FastAPI) / async service / message queue / error handling?
|   --> dev-suite:backend-patterns
|
+-- System design / microservices / monorepo / CLI tool / containers / K8s / Terraform?
|   --> dev-suite:architecture-and-infra
|
+-- Tests (pytest, Playwright, Cypress) / quality gates / coverage / code or PR review / pre-release validation?
|   --> dev-suite:testing-and-quality
|
+-- Build pipelines / deployment automation / SAST / security scanning / CI failure / flaky CI test?
|   --> dev-suite:ci-cd-pipelines
|
+-- Metrics / dashboards / tracing / alerting / SLOs / incidents / on-call?
|   --> dev-suite:observability-and-sre
|
+-- Database / SQL / caching / search / secrets / auth?
|   --> dev-suite:data-and-security
|
+-- Git workflow / documentation standards / debugging / Airflow / Claude Code config cleanup (stale skills, hooks)?
|   --> dev-suite:dev-workflows
|
+-- Plan or build a scientific-computing feature (JAX, Julia SciML, neural ODE)?
|   --> dev-suite:eng-feature-dev
|
+-- Generate or update docs for a module or a project?
|   --> dev-suite:docs
|
+-- Write a spec and plan and have them reviewed until ready (herdr plan, plan with codex review)?
|   End to end: herdr-plan, then herdr-build on its plan
|   --> dev-suite:herdr-plan (Herdr GUI)
|   --> dev-suite:herdr-tui-plan (Herdr TUI)
|
+-- Implement a plan task by task with a review after each task (herdr build)?
|   --> dev-suite:herdr-build (Herdr GUI)
|   --> dev-suite:herdr-tui-build (Herdr TUI)
|
+-- Second agent on a review, verification or hard bug (second opinion, ask codex, ask omp, ask agy, cross-check, use all three)?
|   --> dev-suite:herdr-review (Herdr GUI)
|   --> dev-suite:herdr-tui-review (Herdr TUI)
|
+-- Unsure which installed skill fits a task, or asked to route skills with Jev?
|   Triggers: which skill should I use, route to a skill, pick a skill with Jev
|   --> dev-suite:jev-skill-router
|
+-- Unsure which subagent should take a task or one part of a plan, or asked to route agents with Jev?
|   Triggers: which agent should handle this, which subagent, route to an agent, pick a subagent with Jev, delegate this subtask
|   --> dev-suite:jev-agent-router
|
+-- Web or mobile app UI (React, Next.js, Flutter, React Native, Swift, Kotlin)?
|   --> Delegate to the app-developer agent (no hub covers this)
|
+-- None of the above / concern is ambiguous or spans multiple areas?
    --> Delegate to software-architect for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Workflow Commands

For an end-to-end run rather than reference material, use the matching command:

- `/eng-feature-dev`: scientific feature development across science-suite and research-suite agents

## Other Suites

When the work moves past this suite, invoke the target below. If that suite is not installed, say so and continue with what is here.

| The work becomes | Go to |
|---|---|
| A numerical method, model, simulation or data analysis | `science-suite:science-hub` |
| A paper to implement, or its numbers to check | `/research-suite:paper-implement`, `/research-suite:replicate` |
| Study design, literature or a manuscript | `research-suite:research-hub` |

## Checklist

- [ ] Identify the domain (backend / frontend / infra / data / quality / ops) before routing
- [ ] Check if the task spans multiple hubs — if so, start with `architecture-and-infra` for design then delegate
- [ ] Confirm the target language/framework so the correct sub-skill is activated
- [ ] Verify security considerations are addressed (secrets, auth, input validation)
- [ ] Ensure tests are planned or updated whenever implementation changes
- [ ] Confirm observability hooks (logs, metrics, traces) are in scope for production changes
- [ ] Check CI/CD pipeline is updated when new build steps or env vars are introduced
- [ ] For second opinions, high-risk paths or repeated failures, use `dev-suite:herdr-review` in Herdr GUI and `dev-suite:herdr-tui-review` in Herdr TUI
