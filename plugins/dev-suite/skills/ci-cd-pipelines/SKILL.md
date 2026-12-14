---
name: ci-cd-pipelines
description: Meta-orchestrator for CI/CD pipeline design. Routes to GitHub Actions, GitLab CI, pipeline design, security scanning, and error resolution skills. Use when setting up GitHub Actions, GitLab CI, designing deployment pipelines, adding security scanning, or resolving CI/CD errors. For Julia package CI use julia-implementer.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` targets below
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them. Load one by
> reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` — Claude Code
> substitutes that variable with this plugin's install directory. A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# CI/CD Pipelines

Orchestrator for continuous integration and delivery pipeline design. Routes to the appropriate specialized skill based on the platform, pipeline stage, or failure mode.

## Expert Agent

- **`automation-engineer`**: Specialist for pipeline architecture, deployment automation, and CI/CD reliability.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/automation-engineer.md`
  - *Capabilities*: Workflow design, parallelization, caching strategies, security gates, and iterative failure resolution.

## Core Skills

### [GitHub Actions Templates](../github-actions-templates/SKILL.md)
Reusable workflows, composite actions, matrix builds, and GitHub-hosted runner optimization.

### [GitLab CI Patterns](../gitlab-ci-patterns/SKILL.md)
`.gitlab-ci.yml` structure, DAG pipelines, GitLab runners, and artifact management.

### [Deployment Pipeline Design](../deployment-pipeline-design/SKILL.md)
Blue/green, canary, and rolling deployments with rollback strategies.

### [Security CI Template](../security-ci-template/SKILL.md)
SAST, dependency scanning, secrets detection, and SBOM generation in CI pipelines.

### [CI Error Patterns](../fix-commit-errors/references/error-patterns.md)
Systematic diagnosis of CI/CD pipeline failures, flaky CI tests, and build environment issues. Scoped to pipeline-level errors — for runtime application debugging, see `debugging-toolkit`.

## Routing Decision Tree

```
What is the CI/CD concern?
|
+-- GitHub Actions workflow / composite action?
|   --> dev-suite:github-actions-templates
|
+-- GitLab CI YAML / DAG / runner config?
|   --> dev-suite:gitlab-ci-patterns
|
+-- Deployment strategy / rollback / promotion?
|   --> dev-suite:deployment-pipeline-design
|
+-- SAST / dependency scan / secrets detection?
|   --> dev-suite:security-ci-template
|
+-- Pipeline failure / flaky test / build error?
|   --> read ../fix-commit-errors/references/error-patterns.md (the /fix-commit-errors workflow itself is user-invoked)
|
+-- None of the above / concern is ambiguous or spans multiple areas?
    --> Delegate to automation-engineer for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Routing Table

| Trigger                               | Sub-skill                      |
|---------------------------------------|--------------------------------|
| .github/workflows, actions, matrix    | dev-suite:github-actions-templates       |
| .gitlab-ci.yml, stages, needs, DAG    | dev-suite:gitlab-ci-patterns             |
| Blue/green, canary, rollback, deploy  | dev-suite:deployment-pipeline-design     |
| SAST, Snyk, Trivy, SBOM, secrets scan | dev-suite:security-ci-template           |
| CI pipeline error, flaky CI, timeout  | Read `${CLAUDE_PLUGIN_ROOT}/skills/fix-commit-errors/references/error-patterns.md` only (not a sub-skill; do not load that folder's SKILL.md) |

## Workflow Commands

For an end-to-end run rather than reference material, use the matching command:

- `/workflow-automate`: generate GitHub Actions or GitLab CI workflows
- `/fix-commit-errors`: diagnose and fix a failing GitHub Actions run. User-invoked only (it commits and pushes): tell the user to run it.

## Checklist

- [ ] Identify the CI platform (GitHub Actions vs GitLab CI) before templating
- [ ] Confirm deployment strategy matches the rollback tolerance of the service
- [ ] Verify security scanning gates block merges on critical findings
- [ ] Check that pipeline caching keys are deterministic and not over-broad
- [ ] Validate secrets are injected via environment variables, never hardcoded
- [ ] Ensure failed pipelines produce actionable log output for rapid diagnosis
