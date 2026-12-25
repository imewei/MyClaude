# Multi-environment promotion

Build an image once, then move its digest from environment to environment. Rebuilding per environment ships bytes nobody tested. Tags can be re-pointed; a digest cannot. The config repo layout is in [gitops.md](gitops.md).

## Build once (app repo)

```yaml
name: build
on:
  push:
    branches: [main]
permissions:
  contents: read
  packages: write
  id-token: write
  attestations: write   # private repos need GitHub Enterprise Cloud for attestations
jobs:
  build:
    runs-on: ubuntu-latest
    env:
      IMAGE: ghcr.io/example-org/web   # must be lowercase
    steps:
      - uses: actions/checkout@v7
      - uses: docker/login-action@v4
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      - uses: docker/setup-buildx-action@v4
      - id: push
        uses: docker/build-push-action@v7
        with:
          context: .
          push: true
          tags: ${{ env.IMAGE }}:${{ github.sha }}
      - uses: actions/attest@v4   # build provenance bound to the digest
        with:
          subject-name: ${{ env.IMAGE }}
          subject-digest: ${{ steps.push.outputs.digest }}
          push-to-registry: true
```

Then set that digest in the dev overlay: `kustomize edit set image ghcr.io/example-org/web@<digest>`.

## Promote by pull request (config repo)

`scripts/promote.sh staging production`, commit on a branch, open a PR. The PR diff is one digest, its approval is the gate, and `git revert` is the rollback.

```bash
#!/usr/bin/env bash
# scripts/promote.sh <from-env> <to-env>, run at the root of the config repo
set -euo pipefail
image=ghcr.io/example-org/web
ref=$(kustomize build "apps/web/overlays/$1" | grep -oE "$image@sha256:[0-9a-f]{64}" | sort -u || true)
if [ -z "$ref" ] || [ "$(wc -l <<<"$ref")" -ne 1 ]; then
  echo "expected exactly one digest of $image in $1" >&2
  exit 1
fi
cd "apps/web/overlays/$2"
kustomize edit set image "$ref"
```

Open the PR with a GitHub App token (`actions/create-github-app-token@v3`). A PR opened with `GITHUB_TOKEN` does not trigger other workflows, so its required checks never run.

## Stop an untested digest reaching production

Branch protection alone lets an approver merge any string. Make this a required check. It compares with what is **already merged**, so one PR cannot put a new digest in staging and production together. A digest production ran before stays allowed, so reverts pass.

```bash
#!/usr/bin/env bash
# scripts/verify-promotion.sh <base-ref>, needs full history
set -euo pipefail
base=$1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git archive "$base" apps | tar -x -C "$tmp"
images() {
  kustomize build "$1" |
    sed -nE "s/^[[:space:]]*(- )?image:[[:space:]]*[\"']?([^\"'[:space:]]+).*/\2/p" | sort -u
}
prod=$(images apps/web/overlays/production)
staged=$(images "$tmp/apps/web/overlays/staging")
history=$(git log -p --format= "$base" -- apps/web/overlays/production)
[ -n "$prod" ] || { echo "no images rendered for production" >&2; exit 1; }
rc=0
for ref in $prod; do
  if ! [[ $ref =~ @sha256:[0-9a-f]{64}$ ]]; then
    echo "not pinned by digest: $ref" >&2
    rc=1
  elif ! grep -qxF -- "$ref" <<<"$staged" && ! grep -qE "^\+.*${ref##*@}" <<<"$history"; then
    echo "not on staging in $base: $ref" >&2
    rc=1
  fi
done
exit $rc
```

```yaml
name: verify-promotion
on:
  pull_request:          # no paths filter: a required check that is skipped by paths never reports
permissions:
  contents: read
jobs:
  verify-promotion:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with:
          fetch-depth: 0
      - env:
          BASE_SHA: ${{ github.event.pull_request.base.sha }}
        run: scripts/verify-promotion.sh "$BASE_SHA"   # kustomize: install it or use a pinned image
```

The PR can edit the check itself, so require code-owner review for `/scripts/`, `/.github/` and `/apps/web/overlays/production/`.

## "On staging" is not "passed staging"

Merged to the staging overlay only proves intent. After the sync, the staging verification job must:

1. Wait until the running digest is the promoted one (`argocd app wait`, `flux get kustomization`, or a version endpoint). Otherwise smoke tests pass against the previous release.
2. Run smoke and end-to-end tests.
3. Attest the result with `actions/attest@v4` (`subject-name`, `subject-digest`, a custom `predicate-type` and `predicate`, `push-to-registry: true`).

The production check then also requires that attestation, pinned to the workflow allowed to issue it:

```bash
gh attestation verify "oci://ghcr.io/example-org/web@sha256:<digest>" \
  --repo example-org/web-config \
  --predicate-type https://example.com/attestations/staging-verified/v1 \
  --signer-workflow example-org/web-config/.github/workflows/verify-staging.yml
```

## Gates by environment

| Move | Gate |
|------|------|
| build -> dev | Unit tests, image scan; automatic |
| dev -> staging | Integration tests on dev; automatic PR, auto-merge allowed |
| staging -> production | Staging attestation, code-owner approval, the check above |

A Git-side gate does not stop someone with cluster access. Enforce signatures or attestations at admission too (Kyverno or Sigstore policy-controller), and keep human `kubectl` write access to production for break-glass only.
