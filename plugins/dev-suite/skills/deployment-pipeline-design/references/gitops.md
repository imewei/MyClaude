# GitOps with Argo CD or Flux

Manifests validated against the CRD schemas of Argo CD 3.6 and Flux 2.10; kustomize 5.8. Sync behaviour below is from the official docs.

## Pick one

| Choose | When |
|--------|------|
| Argo CD | Application teams need a UI, live diffs and SSO/RBAC per project; one control plane deploys to many clusters |
| Flux | Each cluster reconciles itself with no UI or central API; you want real Helm releases, built-in SOPS decryption, or OCI artifacts as the source |
| Neither | One small service and the pipeline can reach the cluster safely; a push deploy job is less to operate |

Argo CD renders Helm charts with `helm template`, so `helm list` shows nothing and `lookup` returns empty. Flux performs real Helm installs through `HelmRelease`.

## Repository layout

Keep source code and deployed state in separate repositories. A deploy is then a commit nobody can mistake for a code change, CI for the app needs no cluster credentials, and production write access can be narrower than code access.

```text
web/                       # app repo: source, Dockerfile, build workflow
web-config/                # config repo: the only thing the cluster reads
  apps/web/base/           # deployment.yaml, service.yaml, kustomization.yaml
  apps/web/overlays/
    dev/kustomization.yaml
    staging/kustomization.yaml
    production/kustomization.yaml
  clusters/<cluster>/      # Argo CD Applications or Flux Kustomizations
```

Use one directory per environment on one branch. Branch-per-environment turns every promotion into a merge that drags unrelated differences along.

```yaml
# apps/web/overlays/production/kustomization.yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
namespace: web-production
resources:
  - ../../base
images:
  - name: ghcr.io/example-org/web      # must match the image name written in base
    digest: sha256:0000000000000000000000000000000000000000000000000000000000000000
```

Leave `replicas` out of the base when an HPA owns it; otherwise every sync fights the autoscaler.

## Argo CD

The built-in `default` project allows any repo, any destination and any kind, so define one per team.

```yaml
apiVersion: argoproj.io/v1alpha1
kind: AppProject
metadata:
  name: web
  namespace: argocd
spec:
  sourceRepos:
    - https://git.example.com/platform/web-config.git
  destinations:
    - server: https://kubernetes.default.svc
      namespace: web-production
  clusterResourceWhitelist:          # cluster-scoped kinds are denied unless listed
    - group: ""
      kind: Namespace
      name: web-production           # needed by CreateNamespace=true below
---
apiVersion: argoproj.io/v1alpha1
kind: Application
metadata:
  name: web-production
  namespace: argocd
  finalizers:
    - resources-finalizer.argocd.argoproj.io   # deleting the app deletes its workloads; drop to orphan them
spec:
  project: web
  source:
    repoURL: https://git.example.com/platform/web-config.git
    targetRevision: main
    path: apps/web/overlays/production
  destination:
    server: https://kubernetes.default.svc
    namespace: web-production
  syncPolicy:
    automated:
      prune: true          # default false: objects removed from Git stay running
      selfHeal: true       # default false: live edits stay until the next Git change
      allowEmpty: false    # refuse to prune everything if the render comes out empty
    syncOptions:
      - CreateNamespace=true
      - PruneLast=true
    retry:
      limit: 5
      backoff:
        duration: 10s
        factor: 2
        maxDuration: 3m
```

Git is polled every 120s plus up to 60s of jitter; add a webhook for faster syncs. A failed sync is not retried for the same commit unless `retry` is set.

## Flux

The controllers apply as cluster-admin unless `serviceAccountName` is set, so anyone who can merge to the path can create anything.

```yaml
apiVersion: source.toolkit.fluxcd.io/v1
kind: GitRepository
metadata:
  name: web-config
  namespace: web-production
spec:
  interval: 1m
  url: https://git.example.com/platform/web-config.git
  ref:
    branch: main
  secretRef:
    name: web-config-auth
---
apiVersion: kustomize.toolkit.fluxcd.io/v1
kind: Kustomization
metadata:
  name: web-production
  namespace: web-production       # Flux does not create it; bootstrap it first
spec:
  serviceAccountName: web-deployer   # needs a RoleBinding in this namespace
  sourceRef:
    kind: GitRepository
    name: web-config
  path: ./apps/web/overlays/production
  interval: 10m          # how often drift is corrected
  retryInterval: 1m
  timeout: 5m
  prune: true            # required field; false leaves removed objects running
  wait: true             # Ready only when the workloads are healthy
```

## What sync policy does to a manual hotfix

| Setting | `kubectl edit`, `set image` or `rollout undo` in the cluster |
|---------|--------------------------------------------------------------|
| Argo CD automated, `selfHeal: true` | Reverted within seconds |
| Argo CD automated, `selfHeal: false` | Shows OutOfSync and survives until the next commit syncs, then is overwritten |
| Flux Kustomization | Reverted at the next reconcile (`interval`) |

Break glass by pausing reconciliation first, then put the fix in Git before resuming:

```bash
argocd app set web-production --sync-policy none   # an app-of-apps or ApplicationSet parent will revert this
flux suspend kustomization web-production -n web-production
flux resume kustomization web-production -n web-production
```

## Rollback

Git is the source of truth, so rollback is `git revert` of the promotion commit, merged like any other change. Argo CD refuses `argocd app rollback` while automated sync is on. A revert does not undo database migrations or delete data, so keep schema changes backward compatible for one release.

## Prune safety

A moved directory, a renamed object or a bad overlay edit is a delete instruction. Protect state:

```yaml
metadata:
  annotations:
    argocd.argoproj.io/sync-options: Prune=false,Delete=false
    kustomize.toolkit.fluxcd.io/prune: disabled
```

## Secrets

Never commit plain `Secret` manifests; base64 is not encryption. Commit a reference (External Secrets Operator, see the `secrets-management` skill) or ciphertext (SOPS with Flux `spec.decryption`, or Sealed Secrets). Argo CD recommends resolving secrets in the destination cluster, not with manifest-rendering plugins, which cache plaintext in its Redis.

## When it does not sync

```bash
argocd app get web-production && argocd app diff web-production
flux get kustomizations -A && flux events --for Kustomization/web-production -n web-production
```

A field that is always OutOfSync is usually written by a controller or webhook. Remove it from Git, or list it under `spec.ignoreDifferences` with the `RespectIgnoreDifferences=true` sync option.
