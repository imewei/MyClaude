---
name: gitlab-ci-patterns
disable-model-invocation: true
description: Build GitLab CI/CD pipelines with multi-stage workflows, caching, Docker builds, Kubernetes deployments, and security scanning. Use when creating .gitlab-ci.yml pipelines, setting up runners, implementing Terraform/IaC, or configuring GitOps workflows.
---

# GitLab CI Patterns

## Expert Agent

For GitLab CI/CD pipeline design, multi-stage workflows, and runner configuration, delegate to:

- **`automation-engineer`**: Masters GitLab CI, GitHub Actions, and delivery pipeline optimization.
  - *Location*: `../../agents/automation-engineer.md`

Production-ready GitLab CI/CD pipeline patterns and automation.

- [runners.md](references/runners.md): read when registering or configuring runners, choosing an executor, autoscaling, caching across runners, or building images without privileged mode.
- [gitops-agent.md](references/gitops-agent.md): read when deploying to Kubernetes through the GitLab agent, with Flux or from CI jobs.

---

## Pipeline Stages

| Stage | Purpose | Jobs |
|-------|---------|------|
| build | Compile, containerize | npm build, docker build |
| test | Validate | unit, integration, lint |
| deploy | Release | staging, production |

---

## Basic Pipeline

```yaml
stages: [build, test, deploy]

variables:
  DOCKER_TLS_CERTDIR: "/certs"

build:
  stage: build
  image: node:20
  script:
    - npm ci --cache .npm && npm run build
  artifacts:
    paths: [dist/]
  cache:
    key: ${CI_COMMIT_REF_SLUG}
    paths: [.npm/]  # npm ci deletes node_modules, so cache the download cache

test:
  stage: test
  image: node:20
  script:
    - npm ci && npm run lint && npm test

deploy:
  stage: deploy
  script: kubectl apply -f k8s/
  rules:
    - if: $CI_COMMIT_BRANCH == "main"
      when: manual
  environment:
    name: production
    url: https://app.example.com
```

## Parallelization

| Feature | Usage | Benefit |
|---------|-------|---------|
| `parallel: matrix` | Run job multiple times with different variables | Multi-version testing |
| `parallel: int` | Split job into N instances | Sharding tests |
| `needs: []` | Start immediately (DAG) | Faster pipeline start |

```yaml
test:matrix:
  image: node:$NODE_VERSION
  script: npm test
  parallel:
    matrix:
      - NODE_VERSION: [18, 20]
```

---

## Docker Build

Docker-in-Docker needs a privileged runner; see [runners.md](references/runners.md) for the risk and rootless alternatives.

```yaml
build-docker:
  stage: build
  image: docker:24
  services: [docker:24-dind]
  before_script:
    - echo "$CI_REGISTRY_PASSWORD" | docker login -u "$CI_REGISTRY_USER" --password-stdin "$CI_REGISTRY"
  script:
    - docker build -t $CI_REGISTRY_IMAGE:$CI_COMMIT_SHA .
    - docker push $CI_REGISTRY_IMAGE:$CI_COMMIT_SHA
  rules:
    - if: $CI_COMMIT_BRANCH == "main" || $CI_COMMIT_TAG
```

---

## Multi-Environment Deployment

This template needs a long-lived cluster token in CI variables. Prefer the agent for Kubernetes: [gitops-agent.md](references/gitops-agent.md).

```yaml
.deploy_template: &deploy_template
  image: { name: "alpine/kubectl:1.38.0", entrypoint: [""] }  # its kubectl entrypoint would swallow the script
  before_script:
    - kubectl config set-cluster k8s --server="$KUBE_URL"
    - kubectl config set-credentials admin --token="$KUBE_TOKEN"
    - kubectl config set-context default --cluster=k8s --user=admin
    - kubectl config use-context default

deploy:staging:
  <<: *deploy_template
  stage: deploy
  script: kubectl apply -f k8s/ -n staging
  environment: { name: staging }
  rules:
    - if: $CI_COMMIT_BRANCH == "develop"

deploy:production:
  <<: *deploy_template
  stage: deploy
  script: kubectl apply -f k8s/ -n production
  environment: { name: production }
  rules:
    - if: $CI_COMMIT_BRANCH == "main"
      when: manual
```

---

## Terraform Pipeline

```yaml
stages: [validate, plan, apply]

validate:
  stage: validate
  image: { name: "hashicorp/terraform:1.6", entrypoint: [""] }
  script:
    - terraform init -backend=false
    - terraform validate && terraform fmt -check

plan:
  stage: plan
  image: { name: "hashicorp/terraform:1.6", entrypoint: [""] }
  script: terraform init && terraform plan -out=tfplan
  artifacts:
    paths: [tfplan]

apply:
  stage: apply
  image: { name: "hashicorp/terraform:1.6", entrypoint: [""] }
  script: terraform init -input=false && terraform apply -input=false tfplan
  dependencies: [plan]
  rules:
    - if: $CI_COMMIT_BRANCH == "main"
      when: manual
```

---

## Security Scanning

```yaml
include:
  - template: Security/SAST.gitlab-ci.yml
  - template: Security/Dependency-Scanning.gitlab-ci.yml
  - template: Security/Container-Scanning.gitlab-ci.yml

variables:
  CS_IMAGE: $CI_REGISTRY_IMAGE:$CI_COMMIT_SHA  # the image Container Scanning checks

trivy-scan:
  stage: test
  image:
    name: aquasec/trivy:0.77.0
    entrypoint: [""]  # the image's trivy entrypoint would swallow the script
  variables: { TRIVY_USERNAME: $CI_REGISTRY_USER, TRIVY_PASSWORD: $CI_REGISTRY_PASSWORD }
  script: trivy image --exit-code 1 --severity HIGH,CRITICAL $CI_REGISTRY_IMAGE:$CI_COMMIT_SHA
```

---

## Caching Strategies

| Strategy | Key | Use Case |
|----------|-----|----------|
| Branch-based | `${CI_COMMIT_REF_SLUG}` | Dependencies per branch |
| Global | `global-cache` | Shared across branches |
| Job-specific | `job-name-cache` | Isolated per job |

```yaml
cache:
  key: ${CI_COMMIT_REF_SLUG}
  paths: [.npm/, .cache/]
  policy: pull-push
```

---

## Dynamic Child Pipelines

```yaml
generate-pipeline:
  stage: build
  script: python generate_pipeline.py > child-pipeline.yml  # your own generator script; it must print valid pipeline YAML
  artifacts:
    paths: [child-pipeline.yml]

trigger-child:
  stage: deploy
  trigger:
    include:
      - artifact: child-pipeline.yml
        job: generate-pipeline
    strategy: depend
```

---

## Best Practices

| Practice | Implementation |
|----------|----------------|
| Specific image tags | `node:24` not `node:latest` |
| Cache dependencies | Reduce install time |
| Artifacts for builds | Pass between stages |
| Manual production gates | `when: manual` |
| Environments for tracking | Link to URLs |
| Security scanning | Include templates |
| CI/CD variables | Masked for secrets |

---

## Checklist

- [ ] Stages defined (build, test, deploy)
- [ ] Caching configured for dependencies
- [ ] Artifacts for build outputs
- [ ] Manual approval for production
- [ ] Environments with URLs
- [ ] Security scanning enabled
- [ ] Secrets in masked variables
- [ ] Image tags pinned

---

**Version**: 1.0.5
