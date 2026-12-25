---
name: workflow-automate
description: Use when asked to set up or extend CI/CD for a repo. Scans existing workflows and manual steps, then generates GitHub Actions or GitLab CI files (test, release, security scan). For a failing GitHub Actions run, tell the user to run /fix-commit-errors; for a failing GitLab job use the ci-cd-pipelines skill.
argument-hint: "[--mode=quick-start|standard|enterprise] [--platform=github|gitlab|both] [--environment=dev,staging,prod] [--security-level=basic|standard|high] [--compliance=none|soc2|hipaa|pci]"
allowed-tools: [Read, Write, Edit, Bash, Grep, Glob, Task]
---

# Workflow Automation

Routes to `automation-engineer` via `dev-suite:ci-cd-pipelines` → `github-actions-templates` or `gitlab-ci-patterns`, by platform.
Both sub-skills are slash-only, so the Skill tool will not load them: read `${CLAUDE_PLUGIN_ROOT}/skills/github-actions-templates/SKILL.md`
for GitHub, `${CLAUDE_PLUGIN_ROOT}/skills/gitlab-ci-patterns/SKILL.md` for GitLab, and both when the target is both.

$ARGUMENTS

Defaults: `--platform` from the `origin` remote and the CI files already there; `--mode=quick-start`, or `standard` when the user asks for
releases or security scans. Generate only what the project can use: a library with no server needs no deploy, monitoring or
Terraform job. Extend an existing workflow instead of adding a second one that does the same.

## Mode Coverage

| Feature | Quick | Standard | Enterprise |
|---------|-------|----------|------------|
| Analysis + GitHub/GitLab* | ✅ | ✅ | ✅ |
| Release automation | - | ✅ | ✅ |
| Security scanning | - | ✅ | ✅ |
| Monitoring + orchestration | - | ✅ | ✅ |
| Terraform IaC + compliance | - | - | ✅ |

*Quick: Select one platform

## 1. Analysis

Detect existing workflows (`.github/workflows/*.yml`, `.gitlab-ci.yml`), manual processes (scripts, README), automation
opportunities

## 2. GitHub Actions

**Pipeline:** quality → test → build → deploy → verify

- Quality: Lint, type check, security audit
- Test: Unit + integration, matrix (OS × versions)
- Build: Multi-environment, artifacts
- Deploy: ECS/K8s, environment gates
- Verify: Smoke tests, E2E, performance
- Features: Caching, Trivy scanning, notifications

## 3. Release Automation

Use the release tool the repo already has. Otherwise match the ecosystem: semantic-release for npm, trusted publishing (OIDC) for PyPI, TagBot for Julia.

## 4. GitLab CI

**Stages:** quality → test → build → deploy

- Matrix testing: `parallel: matrix`
- Artifacts: `expire_in: 1 week`
- Environments: staging/production with approval

## 5. Terraform IaC (Enterprise)

fmt → init → validate → plan → apply (main only). PR comments, S3 remote state

## 6. Security

Trivy (vulnerabilities), Snyk (dependencies), OWASP, SonarCloud, Semgrep (SAST), Gitleaks (secrets). Run: push, PR,
weekly

## 7. Monitoring

Prometheus + Grafana + Alertmanager (Helm). Custom dashboards, alerts

## 8. Dependency Updates

Renovate: Auto-merge minor/patch, dev deps, `@types/*`. Vulnerability auto-merge. Schedule: 10pm+ weekdays, max 3 PRs

## 9. Orchestration

Parallel (independent tasks), Sequential (deploy→tests), Retry (transient failures), Conditional (env-specific)

## 10. Check before reporting

Run `actionlint` on GitHub workflows, or `glab ci lint` on GitLab CI. If the tool is missing, parse the YAML and say it was not
linted. Run each command the workflow calls locally where that is safe. List the secrets, variables and environments the user must
create. Do not commit, push or deploy.

## Usage

```bash
/workflow-automate --mode=quick-start --platform=github
/workflow-automate --mode=standard --security-level=high
/workflow-automate --mode=enterprise --compliance=soc2
```

**Options:** `--platform=github|gitlab|both`, `--environment=dev,staging,prod`, `--security-level=basic|standard|high`,
`--compliance=none|soc2|hipaa|pci`

## Deliverables

- Quick: Single workflow, basic security, guide
- Standard: + Release automation, security scanning, monitoring, pre-commit hooks
- Enterprise: + Terraform IaC, compliance validation, auto-docs, dependency automation

## Success

The files pass the linter, every command they call exists in the project, and the user has the list of secrets and settings to create. Whether the pipeline passes is known only after it runs: say so.
