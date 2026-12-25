---
name: github-actions-templates
disable-model-invocation: true
description: Create production GitHub Actions workflows for testing, building, and deploying. Use when setting up CI pipelines, Docker builds, Kubernetes deployments, matrix builds, security scans, or reusable workflows.
---

# GitHub Actions Templates

## Expert Agent

For GitHub Actions workflow design, CI/CD pipeline optimization, and build automation, delegate to:

- **`automation-engineer`**: Masters GitHub Actions, GitLab CI, and delivery pipeline architecture.
  - *Location*: `../../agents/automation-engineer.md`

Production-ready workflow patterns for CI/CD automation.

---

## Workflow Patterns

| Pattern | Trigger | Use Case |
|---------|---------|----------|
| Test | push, PR | Automated testing, linting |
| Build & Push | push tags | Docker images to registry |
| Deploy | push main | Kubernetes, cloud platforms |
| Matrix | push, PR | Multi-version testing |
| Security | push, PR | Vulnerability scanning |
| Reusable | workflow_call | Organization standards |

## Parallelization

| Pattern | Implementation | Benefit |
|---------|----------------|---------|
| **Matrix Strategy** | `strategy: matrix: { version: [18, 20] }` | Test multiple envs concurrently |
| **Parallel Jobs** | Define jobs without `needs` | Run independent tasks simultaneously |
| **Test Sharding** | `--shard=${{ matrix.shard }}/${{ strategy.job-total }}` | Split large test suites |
| **Fan-out/Fan-in** | Setup job → Parallel jobs → Aggregate job | Complex workflow orchestration |

---

## Test Workflow

```yaml
name: Test
on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        node-version: [18.x, 20.x]
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-node@v7
        with:
          node-version: ${{ matrix.node-version }}
          cache: 'npm'
      - run: npm ci
      - run: npm run lint
      - run: npm test -- --coverage  # test runner must emit coverage/lcov.info (Jest default reporters include lcov)
      - uses: codecov/codecov-action@v7
        with:
          files: ./coverage/lcov.info
          # uploads coverage data to codecov.io; add token: ${{ secrets.CODECOV_TOKEN }} except for fork PRs or orgs that turned token auth off
```

---

## Docker Build & Push

```yaml
name: Build and Push
on:
  push:
    branches: [main]
    tags: ['v*']

env:
  REGISTRY: ghcr.io
  IMAGE_NAME: ${{ github.repository }}

jobs:
  build:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    steps:
      - uses: actions/checkout@v7
      - uses: docker/login-action@v4
        with:
          registry: ${{ env.REGISTRY }}
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      - uses: docker/metadata-action@v6
        id: meta
        with:
          images: ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}
          tags: |
            type=semver,pattern={{version}}
            type=ref,event=branch
      - uses: docker/setup-buildx-action@v4  # type=gha cache needs this builder
      - uses: docker/build-push-action@v7
        with:
          push: true
          tags: ${{ steps.meta.outputs.tags }}
          cache-from: type=gha
          cache-to: type=gha,mode=max
```

---

## Kubernetes Deployment

```yaml
name: Deploy to K8s
on:
  push:
    branches: [main]

jobs:
  deploy:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      id-token: write  # OIDC: short-lived credentials, no stored AWS keys
    steps:
      - uses: actions/checkout@v7
      - uses: aws-actions/configure-aws-credentials@v6
        with:
          role-to-assume: arn:aws:iam::123456789012:role/github-deploy
          aws-region: us-west-2
      - run: aws eks update-kubeconfig --name cluster --region us-west-2
      - run: |
          kubectl apply -f k8s/
          kubectl rollout status deployment/my-app -n production
```

---

## Security Scanning

```yaml
name: Security Scan
on: [push, pull_request]

jobs:
  security:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      security-events: write  # required to upload SARIF
    steps:
      - uses: actions/checkout@v7
      - uses: aquasecurity/trivy-action@ed142fd0673e97e23eac54620cfb913e5ce36c25  # v0.36.0
        with:
          scan-type: 'fs'
          format: 'sarif'
          output: 'trivy-results.sarif'
      - uses: github/codeql-action/upload-sarif@v4
        with:
          sarif_file: 'trivy-results.sarif'
```

---

## Reusable Workflow

```yaml
# .github/workflows/reusable-test.yml
name: Reusable Test
on:
  workflow_call:
    inputs:
      node-version:
        required: true
        type: string
    secrets:
      NPM_TOKEN:
        required: true

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-node@v7
        with:
          node-version: ${{ inputs.node-version }}
          registry-url: 'https://registry.npmjs.org'
      - run: npm ci && npm test
        env:
          NODE_AUTH_TOKEN: ${{ secrets.NPM_TOKEN }}
```

**Usage**:
```yaml
jobs:
  call-test:
    uses: ./.github/workflows/reusable-test.yml
    with:
      node-version: '20.x'
    secrets:
      NPM_TOKEN: ${{ secrets.NPM_TOKEN }}
```

---

## Production Deploy with Approval

Environment-gate skeleton: the `echo` step is a placeholder; replace it with the real deploy and verification commands.

```yaml
jobs:
  deploy:
    runs-on: ubuntu-latest
    environment:
      name: production
      url: https://app.example.com
    steps:
      - uses: actions/checkout@v7
      - run: echo "Deploying..."
      - uses: slackapi/slack-github-action@v4
        if: success()
        with:
          webhook: ${{ secrets.SLACK_WEBHOOK }}
          webhook-type: incoming-webhook
          payload: |
            text: "Deployed to production"
```

---

## Best Practices

| Practice | Implementation |
|----------|----------------|
| Pin versions | Never @latest or @master; a full commit SHA is safest, since tags can be moved |
| Cache dependencies | `cache: 'npm'` in setup actions |
| Use secrets | Never hardcode credentials |
| Set permissions | Minimal required permissions |
| Matrix builds | Test multiple versions |
| Reusable workflows | Organization standards |
| Approval gates | Use environments for prod |

---

## Common Pitfalls

| Pitfall | Solution |
|---------|----------|
| @latest actions | Pin to specific versions |
| No caching | Use built-in cache options |
| Secrets in logs | Use `::add-mask::` |
| Missing permissions | Explicitly set `permissions:` |

---

## Checklist

- [ ] Actions pinned to specific versions
- [ ] Dependencies cached
- [ ] Secrets properly managed
- [ ] Permissions explicitly set
- [ ] Matrix builds for multi-version
- [ ] Security scanning enabled
- [ ] Production uses environments
- [ ] Notifications configured

---

**Version**: 1.0.5
