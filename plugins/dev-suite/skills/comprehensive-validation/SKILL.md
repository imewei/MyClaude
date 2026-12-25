---
name: comprehensive-validation
disable-model-invocation: true
description: Reference patterns for multi-dimensional validation including OWASP Top 10 scanning, test coverage targets (>80%), WCAG 2.1 AA checks, and deployment readiness criteria. Provides domain knowledge for the /double-check command. Use when validating before deployment, running security scans, checking test coverage, or preparing deployment readiness reports.
---

# Comprehensive Validation

## Expert Agent

For multi-dimensional validation, security scanning, and deployment readiness checks, delegate to:

- **`quality-specialist`**: Enforces coding standards, security audits (OWASP Top 10), and comprehensive quality gates.
  - *Location*: `../../agents/quality-specialist.md`

Systematic validation across 10 critical dimensions before production deployment.

---

## Validation Dimensions

| Dimension | What to Check | Tool/Method |
|-----------|---------------|-------------|
| Requirements | All requirements addressed | Review task description |
| Functional | Happy path, edge cases, errors | Project test runner (pytest, jest, ...) |
| Code Quality | Linting, formatting, complexity | ruff / eslint / clippy |
| Security | OWASP, deps, secrets | pip-audit / npm audit, bandit / semgrep, gitleaks |
| Performance | N+1, caching, profiling | cProfile, `node --prof` |
| Accessibility | WCAG 2.1 AA compliance | pa11y, axe-core |
| Testing | >80% coverage, edge cases | pytest-cov / jest --coverage |
| Breaking Changes | API compatibility, migrations | Manual review |
| Operations | Logging, metrics, health checks | Manual review |
| Documentation | README, API docs, runbooks | Manual review |

---

## Automated Checks

Use the project's own commands; no bundled scripts. Examples for a Python project:

### Lint, Format, Type-Check

```bash
ruff check . && ruff format --check . && mypy .
```

### Security Scanner

- [owasp-top-10.md](references/owasp-top-10.md): read when a review or scan must cover the OWASP Top 10 (2025), with the check or manual question per category.

```bash
# Dependency vulnerabilities (npm audit / cargo audit for other stacks)
pip-audit
# SAST
bandit -r src/        # or: semgrep scan --metrics=off --config p/default --error
# Secret detection
gitleaks git --redact  # scans git history; use `gitleaks dir . --redact` for the working tree only
```

### Test Runner

```bash
# Run tests with coverage and enforce a minimum
pytest --cov --cov-fail-under=80

# Other stacks: jest --coverage, cargo test, go test ./...
```

### Performance Profiler

```bash
# Profile Python script
python -m cProfile -s cumtime script.py | head -30

# JavaScript: node --prof script.js
```

### Accessibility Checker

```bash
# Check WCAG compliance (use the project's installed pa11y; ask before installing it)
pa11y http://localhost:3000 --standard WCAG2AA

# Alternative: axe-core
```

---

## Validation Workflow

### Rapid Validation (15 min)

```bash
# Run lint, type-check, tests, security scans (commands above) and the project's own build command

# Review: Security critical/high? Tests passing? Coverage >80%? Build OK?
```

### Comprehensive Validation (1-2 hours)

| Phase | Duration | Actions |
|-------|----------|---------|
| Automated | 15 min | Automated checks above |
| Manual Review | 45 min | Code quality, security deep-dive, project docs |
| Documentation | 20 min | Fill the Report Template below |
| Sign-Off | 5 min | Approve / Approve with conditions / Reject |

---

## Validation Checklist

### Security

- [ ] No secrets in code (run gitleaks)
- [ ] Input validation implemented
- [ ] SQL/XSS/Command injection prevented
- [ ] Auth/authz enforced
- [ ] Dependencies up to date

### Performance

- [ ] No N+1 queries
- [ ] Database indexes verified
- [ ] Caching appropriate
- [ ] Resource cleanup implemented

### Testing

- [ ] Unit tests >80% coverage
- [ ] Integration tests for API/DB
- [ ] E2E tests for critical flows
- [ ] Edge cases tested

### Operations

- [ ] No hardcoded config
- [ ] Secrets in vault/env
- [ ] Logging at appropriate levels
- [ ] Metrics instrumented
- [ ] Health check endpoint
- [ ] Graceful shutdown

### Production Readiness

- [ ] Resilience: Timeouts, retries, and graceful shutdown implemented
- [ ] Observability: RED metrics instrumented and dashboards available
- [ ] Documentation: README, API specs, and runbooks are up to date

---

## Parallel Validation

| Task | Parallel Strategy | Implementation |
|------|-------------------|----------------|
| **Tests** | Sharding/Splitting | `pytest -n auto`, `cargo test -jN` |
| **Linting** | Per-file concurrency | `xargs -P 4 pylint`, `ruff` (native) |
| **Security** | Async scanning | Run SAST/SCA tools in parallel jobs |
| **CI/CD** | Matrix Builds | Run validation across OS/Versions concurrently |

## CI/CD Integration

```yaml
# .github/workflows/validate.yml
name: Comprehensive Validation
on: [push, pull_request]

jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with: { python-version: '3.12' }
      - run: pip install -e . ruff mypy pytest pytest-cov
      - run: ruff check . && mypy . && pytest --cov --cov-fail-under=80
```

### Pre-commit Hook

```bash
#!/bin/bash
# Fail the hook if either lint or tests fail
ruff check . || { echo "Validation failed"; exit 1; }  # check-only: --fix would test a working copy Git does not commit
pytest || { echo "Validation failed"; exit 1; }
```

---

## Reference Topics

OWASP is covered in [owasp-top-10.md](references/owasp-top-10.md). For the other topics use the checklists above and the project's own docs.

| Topic | When to Consult |
|-------|-----------------|
| Security deep-dive | Auth code, input handling, crypto |
| Performance optimization | Slow operations, caching, load testing |
| Testing best practices | Writing tests, improving coverage |
| Production readiness | Health checks, logging, deployment |
| Accessibility standards | WCAG compliance, ARIA patterns |
| Breaking-changes guide | API changes, migrations, versioning |

---

## Report Template

```markdown
# Validation Report

## Executive Summary
- Status: [Pass / Fail / Pass with Conditions]
- Critical Issues: [count]
- Recommendations: [summary]

## Findings by Dimension
[For each of 10 dimensions: Pass / Issues / Fail]

## Critical Issues (Must Fix)
1. [Issue, File:Line, Severity, Recommendation]

## Sign-Off
- Reviewer: [Name]
- Date: [Date]
- Approval: [Approved / Approved with Conditions / Rejected]
```

---

## Severity Classification

| Severity | Criteria | Action |
|----------|----------|--------|
| Critical | Security vuln, data loss, outage | Block deployment |
| High | Major bug, performance issue | Fix before deploy |
| Medium | Minor bug, code smell | Fix soon |
| Low | Enhancement, style | Track for later |
