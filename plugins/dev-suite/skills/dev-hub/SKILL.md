---
name: dev-hub
description: >-
  Top-level router for software development lifecycle topics, with a dedicated track for scientific-computing code quality. Use for: FastAPI/asyncio backend services; full-stack web/mobile app development; system architecture (microservices/containers/cloud/CLI tools/Terraform/K8s); test automation/TDD/E2E/coverage/code review; numerical-precision and reproducibility validation for JAX/Julia scientific codebases; GitHub Actions/GitLab CI/deployment pipelines/security scanning/CI errors; Prometheus/Grafana/distributed tracing/SLOs/monitoring/observability/incident response; database schema/SQL optimization/caching/search/authentication/secrets management; Git workflow/technical documentation/Airflow data pipelines/scientific-computing debugging; cross-model review, verification, debugging and cross-analysis by Codex plus OMP or agy (Codex alone on request) in Herdr TUI or Herdr GUI (second opinion, ask codex, cross-check); the herdr-plan, herdr-build and herdr-review skills (herdr-tui-* under the TUI) for a reviewed spec and plan, a task-by-task build with review after each task, and standalone review, verification and debugging with Codex plus any of agy or OMP the user names.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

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
- [two-brain-tui](../two-brain-tui/SKILL.md) — Claude leads; Codex audits read-only in a Herdr TUI pane on supercomputers (review, verify, debug, cross-analysis)
- [three-brain-tui](../three-brain-tui/SKILL.md) — Claude leads; Codex and OMP audit read-only in Herdr TUI panes on supercomputers (review, verify, debug, cross-analysis)
- [three-brain-gui](../three-brain-gui/SKILL.md) — Claude leads; Codex and Antigravity (agy) audit read-only in Herdr GUI terminals on a laptop or desktop (same four modes)
- [jev-skill-router](../jev-skill-router/SKILL.md) — Pick which installed skill fits a task, if any, by asking TypeSafe Jev to rank the catalog; advisory, with no-skill and unsure outcomes
- [herdr-plan](../herdr-plan/SKILL.md) — Herdr GUI: brainstorm a spec and write a plan with superpowers, reviewed by Codex (plus agy or OMP when named) until ready, then a PR
- [herdr-build](../herdr-build/SKILL.md) — Herdr GUI: build a plan task by task, each task reviewed, debugged and fixed until every agent confirms, then a draft PR
- [herdr-review](../herdr-review/SKILL.md) — Herdr GUI: review, verify, debug or cross-analyse a change with Codex (plus agy or OMP when named), each reviewing independently
- [herdr-tui-plan](../herdr-tui-plan/SKILL.md) — the same as herdr-plan under the Herdr TUI on supercomputers
- [herdr-tui-build](../herdr-tui-build/SKILL.md) — the same as herdr-build under the Herdr TUI on supercomputers
- [herdr-tui-review](../herdr-tui-review/SKILL.md) — the same as herdr-review under the Herdr TUI on supercomputers
- [two-brain-flow](../two-brain-flow/SKILL.md) — Plan-to-PR delivery in Herdr GUI with Claude and Codex only: Codex-reviewed plan, worktree build, review rounds by a read-only Codex, draft pull request
- [three-brain-flow](../three-brain-flow/SKILL.md) — Plan-to-PR delivery in Herdr GUI: cross-model reviewed plan, worktree build, bounded review by Codex plus agy or OMP, draft pull request
- [two-brain-gui](../two-brain-gui/SKILL.md) — Claude leads; Codex audits read-only in a Herdr GUI terminal on a laptop or desktop (same four modes)

## Routing Decision Tree

```
What is the primary concern?
|
+-- Server-side API / async service / messaging?
|   --> dev-suite:backend-patterns
|
+-- System design / infra / cloud / containers?
|   --> dev-suite:architecture-and-infra
|
+-- Tests / quality gates / coverage / PR review / pre-release validation?
|   --> dev-suite:testing-and-quality
|
+-- Build pipelines / deployment automation / SAST / security scanning / CI failure / flaky CI test?
|   --> dev-suite:ci-cd-pipelines
|
+-- Metrics / alerting / SLOs / incidents?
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
+-- Second agent on a review, verification, or hard bug (Herdr TUI)?
|   Triggers: second opinion, ask codex, ask omp, cross-check, "use all three"
|   --> dev-suite:three-brain-tui (Codex + OMP)
|
+-- The same, in Herdr GUI (HC_TERMINAL_ID set, HERDR_ENV unset)?
|   Triggers: second opinion, ask codex, ask agy, ask antigravity, cross-check, "use all three"
|   --> dev-suite:three-brain-gui (Codex + agy)
|
+-- Codex alone asked for (two-brain, codex only, just codex)?
|   --> dev-suite:two-brain-tui (Herdr TUI)
|   --> dev-suite:two-brain-gui (Herdr GUI)
|
+-- Take a change from plan to draft PR with cross-model review (Herdr GUI)?
|   Triggers: three-brain flow, herdr flow, multi-agent workflow, plan-build-review-ship
|   --> dev-suite:three-brain-flow (Codex plus agy or OMP)
|   --> dev-suite:two-brain-flow (Claude and Codex only)
|
+-- Write a spec and plan and have them reviewed until ready (herdr plan, plan with codex review)?
|   --> dev-suite:herdr-plan (Herdr GUI)
|   --> dev-suite:herdr-tui-plan (Herdr TUI)
|
+-- Implement a plan task by task with a review after each task (herdr build)?
|   --> dev-suite:herdr-build (Herdr GUI)
|   --> dev-suite:herdr-tui-build (Herdr TUI)
|
+-- Review, verify or debug an existing change with Codex, plus agy or OMP when named (herdr review)?
|   --> dev-suite:herdr-review (Herdr GUI)
|   --> dev-suite:herdr-tui-review (Herdr TUI)
|
+-- Unsure which installed skill fits a task, or asked to route skills with Jev?
|   Triggers: which skill should I use, route to a skill, pick a skill with Jev
|   --> dev-suite:jev-skill-router
|
+-- Web or mobile app UI (React, Next.js, Flutter, React Native, Swift, Kotlin)?
|   --> Delegate to the app-developer agent (no hub covers this)
|
+-- None of the above / concern is ambiguous or spans multiple areas?
    --> Delegate to software-architect for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Routing Table

| Trigger | Hub skill |
|---|---|
| REST/GraphQL API design (FastAPI services included), message queues, error handling | dev-suite:backend-patterns |
| Microservices, Terraform, K8s, clean arch | dev-suite:architecture-and-infra |
| TDD, pytest, Playwright, Cypress, coverage, PR review, code review, pre-release validation | dev-suite:testing-and-quality |
| GitHub Actions, GitLab CI, deploy pipeline, SAST, Snyk, Trivy, SBOM, secrets scan, CI failure, flaky CI test, build error | dev-suite:ci-cd-pipelines |
| Prometheus, Grafana, tracing, SLOs, oncall | dev-suite:observability-and-sre |
| SQL, database design, migrations, Redis, caching, Elasticsearch, secrets, JWT, OAuth, RBAC, Vault | dev-suite:data-and-security |
| Git branching, documentation standards, debugging, Airflow, config cleanup | dev-suite:dev-workflows |
| Generate or update docs for a module or project | dev-suite:docs |
| Plan or build a scientific-computing feature | dev-suite:eng-feature-dev |
| Which skill fits, route this to a skill, suggest a skill, Jev skill routing | dev-suite:jev-skill-router |
| Three-brain flow, herdr flow, plan-build-review-ship, multi-agent workflow from request to draft PR (Herdr GUI, `HC_TERMINAL_ID` set and `HERDR_ENV` unset) | dev-suite:three-brain-flow |
| Two-brain flow, plan-build-review-ship with Claude and Codex only, no agy or OMP (Herdr GUI) | dev-suite:two-brain-flow |
| Herdr plan, write the spec and plan with codex review, brainstorm and plan, review until ready to implement (Herdr GUI) | dev-suite:herdr-plan |
| Herdr build, implement the plan task by task, review each task, debug and fix until confirmed, draft PR (Herdr GUI) | dev-suite:herdr-build |
| Herdr review, review or verify or debug this change with codex, add agy or omp (Herdr GUI) | dev-suite:herdr-review |
| Herdr TUI plan, spec and plan with codex review on a cluster (Herdr TUI, `HERDR_ENV=1`) | dev-suite:herdr-tui-plan |
| Herdr TUI build, implement the plan task by task with review after each task on a cluster (Herdr TUI) | dev-suite:herdr-tui-build |
| Herdr TUI review, review or verify or debug this change with codex, add agy or omp (Herdr TUI) | dev-suite:herdr-tui-review |
| Second opinion, ask codex, ask omp, cross-check, use all three, multi-agent review, adversarial verification, cross-analysis (Herdr TUI, `HERDR_ENV=1`) | dev-suite:three-brain-tui |
| Second opinion, ask codex, ask agy, cross-check, use all three, multi-agent review, adversarial verification, cross-analysis (Herdr GUI, `HC_TERMINAL_ID` set and `HERDR_ENV` unset) | dev-suite:three-brain-gui |
| Two-brain, codex only, just codex (Herdr TUI) | dev-suite:two-brain-tui |
| Two-brain, codex only, just codex (Herdr GUI) | dev-suite:two-brain-gui |

## Workflow Commands

For an end-to-end run rather than reference material, use the matching command:

- `/eng-feature-dev`: scientific feature development across science-suite and research-suite agents

## Checklist

- [ ] Identify the domain (backend / frontend / infra / data / quality / ops) before routing
- [ ] Check if the task spans multiple hubs — if so, start with `architecture-and-infra` for design then delegate
- [ ] Confirm the target language/framework so the correct sub-skill is activated
- [ ] Verify security considerations are addressed (secrets, auth, input validation)
- [ ] Ensure tests are planned or updated whenever implementation changes
- [ ] Confirm observability hooks (logs, metrics, traces) are in scope for production changes
- [ ] Check CI/CD pipeline is updated when new build steps or env vars are introduced
- [ ] For second opinions, high-risk paths or repeated failures, use `dev-suite:three-brain-tui` in Herdr TUI and `dev-suite:three-brain-gui` in Herdr GUI (`two-brain-*` when Codex alone is asked for)
