---
name: security-ci-template
disable-model-invocation: true
description: Security scanning and lock file validation templates for CI/CD pipelines. Use when implementing SAST/DAST scanning, dependency vulnerability checks, lock file validation, or automated security gates in GitHub Actions or GitLab CI.
---

# Security CI Template

## Expert Agent

For security scanning integration in CI/CD pipelines and supply chain security, delegate to:

- **`automation-engineer`**: Integrates SAST/DAST scanning, dependency checks, and security gates into pipelines.
  - *Location*: `../../agents/automation-engineer.md`

Security scanning and lock file validation for CI/CD pipelines.

- [dast-zap.md](references/dast-zap.md): read when scanning a running web app or API (DAST) with OWASP ZAP, including authenticated scans and gating the build on findings.

---

## Security Tool Selection

| Category | Tools | Use Case |
|----------|-------|----------|
| Dependency Scan | pip-audit, Snyk, npm audit | Vulnerability detection |
| SAST | Bandit, Semgrep, CodeQL | Static code analysis |
| Container | Trivy, Anchore | Image vulnerabilities |
| Secrets | TruffleHog, GitGuardian | Credential detection |
| IaC | Checkov, Trivy (`trivy config`) | Infrastructure security |

---

## GitHub Actions Templates

### Dependency + SAST Scanning

```yaml
name: Security Scan
on: [push, pull_request]

jobs:
  security:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7

      - name: Security Scan
        run: |
          pip install pip-audit bandit semgrep
          rc=0  # run every scanner, then fail if any found something
          pip-audit -r requirements.txt || rc=1
          bandit -r . -f json -o bandit-report.json || rc=1
          semgrep scan --metrics=off --config p/default --error . || rc=1
          exit $rc

      - uses: actions/upload-artifact@v7
        if: always()
        with:
          name: security-reports
          path: bandit-report.json
```

### Lock File Validation

```yaml
- name: Validate Lock Files
  run: |
    pip install poetry
    poetry check --lock  # Poetry 2 removed `poetry lock --check`
```

---

## GitLab CI Template

```yaml
security_scan:
  stage: test
  image: python:3.12
  script:
    - pip install pip-audit bandit
    - rc=0; pip-audit -r requirements.txt || rc=1; bandit -r . -ll -f json -o bandit-report.json || rc=1; exit $rc
  artifacts:
    when: always
    paths: [bandit-report.json]  # Bandit JSON is not the GitLab SAST schema; use the Security/SAST template for reports: sast
```

---

## Lock File Validation

| Language | Lock File | Validation Command |
|----------|-----------|-------------------|
| Python (Poetry) | `poetry.lock` | `poetry check --lock` |
| Python (pip-tools) | `requirements.txt` | `pip-compile requirements.in && git diff --exit-code requirements.txt` |
| Julia | `Manifest.toml` | `Pkg.resolve(); git diff --exit-code` |
| Node.js | `package-lock.json` | `npm ci --dry-run` |
| Rust | `Cargo.lock` | `cargo check --locked` |

---

## Severity Thresholds

| Severity | Action | Configuration |
|----------|--------|---------------|
| CRITICAL | Block merge | `trivy fs --severity CRITICAL --exit-code 1 .` |
| HIGH | Block merge | `trivy fs --severity HIGH --exit-code 1 .` |
| MEDIUM | Warn | `allow_failure: true` |
| LOW | Log only | Informational |

---

## Best Practices

| Practice | Implementation |
|----------|----------------|
| Fail on high severity | Block PRs with critical/high vulns |
| Scan every PR | Shift-left security |
| Cache dependencies | Speed up CI runs |
| Pin tool versions | Reproducible scans |
| Mask secrets | `::add-mask::` in logs |
| Document suppressions | Track false positives |

---

## Parallel Scanning Strategies

| Scan Type | Parallel Implementation |
|-----------|-------------------------|
| **Matrix Strategy** | Run scans for different subdirectories in parallel |
| **Tool Splitting** | Run SAST, SCA, and Secret detection as separate parallel jobs |
| **Sharding** | Split large repos into chunks for SAST analysis |
| **Async Reports** | Upload artifacts immediately, aggregate later |

---

## Common Pitfalls

| Pitfall | Solution |
|---------|----------|
| Ignoring warnings | Review all findings systematically |
| Outdated tools | Update security scanners quarterly |
| No lock validation | Add lock file checks to CI |
| Secrets in code | Use secret stores, not env files |
| Allow_failure everywhere | Reserve for low severity only |

---

## Checklist

- [ ] Dependency scanning enabled (pip-audit/Snyk)
- [ ] SAST scanning configured (Bandit/Semgrep)
- [ ] Lock file validation in CI
- [ ] Severity thresholds set
- [ ] Artifacts uploaded for review
- [ ] Secret scanning active
- [ ] Regular tool updates scheduled

---

**Version**: 1.0.5
