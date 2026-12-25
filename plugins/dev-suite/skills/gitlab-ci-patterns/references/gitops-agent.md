# GitOps with the GitLab agent for Kubernetes

The agent (`agentk`) dials out to GitLab, so the cluster needs no inbound access and CI needs no stored kubeconfig. It offers two workflows.

| Workflow | How | Pick when |
|----------|-----|-----------|
| GitOps with Flux (pull) | Flux in the cluster fetches manifests; the agent adds immediate reconciliation and dashboards | New deployments; this is what GitLab recommends |
| CI/CD access (push) | A job runs `kubectl` or `helm` through the agent | Pipeline-driven processes, or migrating existing deploy jobs |

The agent's own pull-based sync (`gitops.manifest_projects` in its config) was deprecated in GitLab 16.2 and is gone from the agent's config schema. The certificate-based cluster integration is also deprecated. Do not write either.

## Install

Create `.gitlab/agents/<name>/config.yaml` on the default branch (it may be empty), register the agent (Operate > Kubernetes clusters), then install with the Helm command GitLab prints. The chart's default service account is `cluster-admin`; supply a narrower one for production. With Flux already bootstrapped (`flux bootstrap gitlab --deploy-token-auth`), `glab cluster agent bootstrap --manifest-path clusters/production production` does the registration and install through Git.

## CI/CD access

Only needed for other projects to use the agent, or to restrict its own.

```yaml
# .gitlab/agents/production/config.yaml
ci_access:
  projects:
    - id: example-group/web
      environments: [production]
      protected_branches_only: true
      default_namespace: web-production
      access_as:           # Premium and Ultimate
        ci_job: {}
```

Without `environments` and `protected_branches_only`, any job on any branch of an authorized project gets the agent's permissions. With `access_as.ci_job`, bind rights to the impersonated group, `gitlab:project_env:<project-id>:<environment-slug>`:

```yaml
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: gitlab-deploy
  namespace: web-production
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: ClusterRole
  name: edit
subjects:
  - apiGroup: rbac.authorization.k8s.io
    kind: Group
    name: "gitlab:project_env:150:production"
```

```yaml
deploy:production:
  stage: deploy
  image:
    name: alpine/k8s:1.34.1
    entrypoint: [""]
  script:
    - kubectl config use-context example-group/cluster-config:production   # <agent project path>:<agent name>
    - kubectl apply -f k8s/
    - kubectl rollout status deployment/web --timeout=5m
  environment:
    name: production
  resource_group: production      # one production deploy at a time
  rules:
    - if: $CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH
      when: manual
```

This replaces `KUBE_URL` and `KUBE_TOKEN` variables. "context does not exist" means the project is not listed under `ci_access`, or the environment or branch filter excluded the job (`kubectl config get-contexts` shows what it was given).

## Flux from the GitLab registry

GitLab recommends shipping manifests as an OCI artifact rather than letting Flux poll Git: immutable, scannable, and the config repo's commits do not by themselves deploy.

```yaml
publish:manifests:
  stage: deploy
  image:
    name: ghcr.io/fluxcd/flux-cli:v2.10.2
    entrypoint: [""]
  script:
    - flux push artifact "oci://$CI_REGISTRY_IMAGE/manifests:$CI_COMMIT_SHORT_SHA"
      --path=k8s --source="$CI_PROJECT_URL" --revision="$CI_COMMIT_REF_NAME@sha1:$CI_COMMIT_SHA"
      --creds="$CI_REGISTRY_USER:$CI_REGISTRY_PASSWORD"
    - flux tag artifact "oci://$CI_REGISTRY_IMAGE/manifests:$CI_COMMIT_SHORT_SHA" --tag=production
      --creds="$CI_REGISTRY_USER:$CI_REGISTRY_PASSWORD"
  rules:
    - if: $CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH
```

In the cluster, pull with a deploy token that has only `read_registry` (`flux create secret oci`):

```yaml
apiVersion: source.toolkit.fluxcd.io/v1
kind: OCIRepository
metadata:
  name: web-manifests
  namespace: web-production
spec:
  interval: 1m
  url: oci://registry.gitlab.example.com/example-group/web/manifests
  ref:
    tag: production       # or digest: sha256:... for promotion by pull request
  secretRef:
    name: web-registry-read
---
apiVersion: kustomize.toolkit.fluxcd.io/v1
kind: Kustomization
metadata:
  name: web
  namespace: web-production
spec:
  serviceAccountName: web-deployer
  sourceRef:
    kind: OCIRepository
    name: web-manifests
  path: ./
  interval: 10m
  prune: true
  wait: true
```

Flux sync policy, rollback, secrets and promotion rules are in the `deployment-pipeline-design` skill. To move the tag back, run `flux tag artifact` on the earlier artifact.
