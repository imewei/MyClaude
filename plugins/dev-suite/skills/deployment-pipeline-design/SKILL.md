---
name: deployment-pipeline-design
disable-model-invocation: true
description: Design multi-stage CI/CD pipelines with approval gates, security checks, and progressive delivery (rolling, blue-green, canary, feature flags). Use when architecting deployment workflows, implementing GitOps, or establishing multi-environment promotion strategies.
---

# Deployment Pipeline Design

## Expert Agent

For multi-stage CI/CD pipeline architecture, progressive delivery, and deployment strategies, delegate to:

- **`automation-engineer`**: Designs efficient CI/CD pipelines with approval gates, caching, and release automation.
  - *Location*: `../../agents/automation-engineer.md`

Multi-stage CI/CD architecture with approval gates and deployment strategies.

- [gitops.md](references/gitops.md): read when implementing GitOps with Argo CD or Flux, or when the cluster is reconciled from Git (rollback and hotfix rules change).
- [environment-promotion.md](references/environment-promotion.md): read when promoting one image digest through dev, staging and production, or gating what may reach production.

---

## Pipeline Stages

```text
Build → Test → Staging → Approve → Production → Verify
```

| Stage | Purpose | Actions |
|-------|---------|---------|
| Build | Compile, containerize | Docker build, push |
| Test | Validate | Unit, integration, security scan |
| Staging | Pre-prod validation | Deploy, E2E tests |
| Approve | Gate | Manual/automated approval |
| Production | Release | Canary/blue-green deploy |
| Verify | Confirm | Health checks, metrics |

## Parallelization Strategy

| Strategy | Benefit |
|----------|---------|
| **Fan-out/Fan-in** | Run independent tests/scans in parallel stages |
| **Matrix Deployment** | Deploy to multiple regions concurrently |
| **Test Sharding** | Split E2E tests across parallel runners |
| **Asset Builds** | Build frontend/backend/mobile artifacts in parallel |

---

## Deployment Strategies

| Strategy | Rollback | Downtime | Best For |
|----------|----------|----------|----------|
| Rolling | Minutes | Zero | Most applications |
| Blue-Green | Instant | Zero | High-risk deploys |
| Canary | Gradual | Zero | Traffic-based testing |
| Feature Flags | Instant | Zero | A/B testing |

### Rolling

```yaml
apiVersion: apps/v1
kind: Deployment
spec:
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxSurge: 2
      maxUnavailable: 1
```

### Canary (Argo Rollouts)

```yaml
apiVersion: argoproj.io/v1alpha1
kind: Rollout
spec:
  strategy:
    canary:
      steps:
      - setWeight: 10
      - pause: {duration: 5m}
      - setWeight: 50
      - pause: {duration: 5m}
      - setWeight: 100
```

### Blue-Green

```bash
kubectl apply -f green-deployment.yaml
# Test green environment
# Cutover: point the Service selector at the green Pods (labelling the Service itself does not move traffic)
kubectl patch service my-app -p '{"spec":{"selector":{"app":"my-app","version":"green"}}}'
# Rollback: same patch with "version":"blue"
```

---

## Approval Gates

### GitHub Actions Environment

```yaml
deploy-production:
  needs: staging
  runs-on: ubuntu-latest
  environment:
    name: production   # no gate until an admin adds required reviewers (Free/Pro/Team: public repos only)
    url: https://app.example.com
  steps:
    - uses: actions/checkout@v7
    - run: kubectl apply -f k8s/production/
```

### GitLab Manual Approval

```yaml
deploy:production:
  script: kubectl apply -f k8s/production/
  environment: production   # protect this environment to restrict who may run the job
  rules:
    - if: $CI_COMMIT_BRANCH == "main"
      when: manual          # a `when: delayed` job runs automatically when the timer expires; it is not an approval
      allow_failure: false  # makes the pipeline wait for the manual job
```

### Azure Multi-Approver

```yaml
- deployment: Deploy
  environment:
    name: production
  strategy:
    runOnce:
      preDeploy:
        pool: server   # ManualValidation runs only on the server pool
        steps:
        - task: ManualValidation@1
          inputs:
            notifyUsers: 'team-leads@example.com'   # mail only
            approvers: '[MyProject]\Team Leads'     # if unset, anyone who can queue the build may approve
            allowApproversToApproveTheirOwnRuns: false
```

---

## Complete Pipeline Example

A minimal push pipeline that deploys by tag. To deploy by digest, follow [environment-promotion.md](references/environment-promotion.md).

```yaml
name: Production Pipeline
on:
  push:
    branches: [main]

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      # illustrative: docker login to your registry first and use the registry-qualified image name (here and below), or the push fails
      - run: docker build -t myapp:${{ github.sha }} .
      - run: docker push myapp:${{ github.sha }}

  test:
    needs: build
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - run: make test
      # first pull the image the build job pushed and install Trivy (or use aquasecurity/trivy-action)
      - run: trivy image myapp:${{ github.sha }}

  deploy-staging:
    needs: test
    runs-on: ubuntu-latest
    environment: staging
    steps:
      - uses: actions/checkout@v7
      # authenticate to the staging cluster and set the kube context here
      - run: kubectl apply -f k8s/staging/
      - run: kubectl set image deployment/my-app my-app=myapp:${{ github.sha }}
      - run: kubectl rollout status deployment/my-app --timeout=5m

  deploy-production:
    needs: deploy-staging
    runs-on: ubuntu-latest
    environment: production   # add required reviewers to this environment, or nothing waits for approval
    steps:
      - uses: actions/checkout@v7
      # authenticate to the production cluster and set the kube context here
      - run: kubectl apply -f k8s/production/
      - run: kubectl set image deployment/my-app my-app=myapp:${{ github.sha }}
      - run: kubectl rollout status deployment/my-app --timeout=5m

  verify:
    needs: deploy-production
    runs-on: ubuntu-latest
    steps:
      - run: curl -f https://app.example.com/health
```

---

## Rollback

The `kubectl` commands below apply to push-based pipelines. Under GitOps the controller reverts them; see [gitops.md](references/gitops.md).

### Automated

```yaml
- name: Health check
  id: health
  run: curl -sf https://app.example.com/health || exit 1

- name: Rollback on failure
  if: failure()
  run: kubectl rollout undo deployment/my-app
```

### Manual

```bash
kubectl rollout history deployment/my-app
kubectl rollout undo deployment/my-app --to-revision=3
```

---

## Metrics (DORA)

| Metric | Target |
|--------|--------|
| Deployment Frequency | Daily+ |
| Lead Time | < 1 hour |
| Change Failure Rate | < 15% |
| MTTR | < 1 hour |

---

## Best Practices

| Practice | Implementation |
|----------|----------------|
| Fail fast | Quick tests first |
| Parallel jobs | Independent stages concurrent |
| Caching | Reuse dependencies |
| Environment parity | Consistent configs |
| Secrets management | Use Vault/AWS Secrets |

---

## Common Pitfalls

| Pitfall | Solution |
|---------|----------|
| No rollback plan | Automate rollback on failure |
| Manual deployments | Full automation with gates |
| Inconsistent environments | Infrastructure as code |
| Skipping staging | Always deploy to staging first |

---

## Checklist

- [ ] Multi-stage pipeline defined
- [ ] Approval gates for production
- [ ] Deployment strategy selected (rolling/canary/blue-green)
- [ ] Automated rollback configured
- [ ] Health checks after deployment
- [ ] DORA metrics tracked

---

**Version**: 1.0.5
