# DAST with ZAP

Tested with `ghcr.io/zaproxy/zaproxy` 2.17.1. The old `owasp/zap2docker-*` images are gone.

## Which scan

| Script | Does | Run against |
|--------|------|-------------|
| `zap-baseline.py` | Spider plus passive rules; no attack payloads | Every PR |
| `zap-full-scan.py` | Spider plus **active attacks** | Throwaway instance, nightly |
| `zap-api-scan.py -f openapi\|soap\|graphql` | Imports the definition, then **active attacks** (`-S` skips them) | Throwaway instance; the choice for APIs, which a spider cannot discover |

The API scan's default policy is small and has **no cross-site scripting rules**, yet its log still prints `PASS` for them: tested against an endpoint with reflected XSS, it passed. Passing a config file (`-c`, or `rules_file_name` in the action) switches to the full default policy minus `IGNORE` entries, and the same XSS is reported.

Active scans submit forms, write and delete data, and can take a service down. Never point them at production or a shared environment: start the service inside the job with seeded disposable data, and hard-code or allow-list the target so a variable cannot redirect the scan. Even the baseline spider follows links, so a `GET /delete` or `/logout` will be requested.

## Rules file and exit codes

| Exit | Meaning |
|------|---------|
| 0 | No WARN or FAIL (or only WARNs with `-I`) |
| 1 | At least one FAIL |
| 2 | WARNs, no FAIL |
| 3 | Scan did not run: unreachable target, bad rules file |

Every rule is WARN unless the file says otherwise. Generate the full list with `-g rules.tsv`, then keep the lines you change. Columns are **tab** separated and all three are required; spaces give exit 3.

```text
10010	FAIL	Cookie No HttpOnly Flag
10038	FAIL	CSP header not set
10202	IGNORE	CSRF: SameSite=Strict and token header, tracked in SEC-12
10021	OUTOFSCOPE	http://app:8000/static/.*
```

With `-I`, only FAIL rules break the build. That is the usable gate: promote rules to FAIL as the backlog clears.

Rule IDs set the level per finding type. To gate on **risk** instead, read the JSON report (`riskcode` 3 is High):

```bash
jq -e '[.site[].alerts[] | select((.riskcode | tonumber) >= 3)] | length == 0' report.json
```

## GitHub Actions

```yaml
name: dast
on: [pull_request]
permissions:
  contents: read
jobs:
  zap-baseline:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - name: Start the service under test
        run: |
          docker build -t app .
          docker run -d --name app -p 127.0.0.1:8000:8000 app
          curl --fail --retry 30 --retry-delay 2 --retry-all-errors http://localhost:8000/
      - uses: zaproxy/action-baseline@v0.15.0
        with:
          target: http://localhost:8000
          rules_file_name: .zap/rules.tsv
          cmd_options: '-I'
          fail_action: true            # default false: the step passes whatever ZAP finds
          allow_issue_writing: false   # default true needs issues: write and opens an issue
          artifact_name: zap-baseline
```

`zaproxy/action-full-scan@v0.13.0` and `zaproxy/action-api-scan@v0.10.0` (adds `format`) take the same inputs. The action runs ZAP with host networking, so `localhost` reaches the service. These actions have no `v0` tag; pin the release or its commit SHA.

## GitLab CI

GitLab's own DAST template is Ultimate only and uses its browser analyzer, not ZAP. To run ZAP on any tier:

```yaml
dast:zap-baseline:
  stage: test
  image:
    name: ghcr.io/zaproxy/zaproxy:2.17.1
    entrypoint: [""]
  services:
    - name: $CI_REGISTRY_IMAGE:$CI_COMMIT_SHA   # built and pushed by an earlier job
      alias: app
  script:
    - mkdir -p /zap/wrk && cp .zap/rules.tsv /zap/wrk/   # -c, -r, -J resolve inside /zap/wrk
    - rc=0
    - zap-baseline.py -t http://app:8000 -c rules.tsv -r report.html -J report.json -I || rc=$?
    - cp /zap/wrk/report.html /zap/wrk/report.json . || true
    - exit $rc
  artifacts:
    when: always
    paths: [report.html, report.json]
```

## Authenticated scans

An unauthenticated scan of an app behind a login tests only the login page, and passes.

For bearer or API-key auth, set environment variables; ZAP adds the header to its requests. The GitHub actions forward them into the container.

```yaml
env:
  ZAP_AUTH_HEADER: Authorization                   # default
  ZAP_AUTH_HEADER_VALUE: Bearer ${{ env.TEST_TOKEN }}  # short-lived, minted for a seeded test user
  ZAP_AUTH_HEADER_SITE: localhost                  # send it only to the target
```

Mint the token in an earlier step, `::add-mask::` it, and prove it works with one request before scanning. Then check the application log or report for protected URLs.

For form or session login, use the Automation Framework: a context with `authentication` and a `verification` indicator, so a failed login is detected.

## Automation Framework

One plan file, any CI: `zap.sh -cmd -autorun /zap/wrk/plan.yaml`. `exitStatus` gates on risk level directly (exit 1 at `errorLevel`, 2 at `warnLevel`).

```yaml
env:
  contexts:
    - name: app
      urls: ["http://app:8000"]
  parameters:
    failOnError: true
    progressToStdout: true
jobs:
  - type: spider
    parameters:
      maxDuration: 2
  - type: passiveScan-wait
  - type: report
    parameters:
      template: traditional-json
      reportDir: /zap/wrk
      reportFile: af.json
  - type: exitStatus
    parameters:
      errorLevel: High
      warnLevel: Medium
```

## False positives

1. Confirm by hand from the report's request and evidence.
2. Narrow the suppression: `OUTOFSCOPE` for one URL pattern (or an `alertFilter` job in a plan) before `IGNORE` for a whole rule.
3. Write the reason and ticket in the third column, and require code-owner review of the rules file.
4. For real, unfixed issues use a progress file (`-p`), which labels them in the report as in progress rather than hiding them.
