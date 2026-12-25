# OWASP Top 10:2025 checks

The 2025 edition is the current final one (<https://owasp.org/Top10/2025/>). Against 2021: SSRF is now inside A01,
A03 widened from vulnerable components to the supply chain, A10 is new, and most numbers moved. Report findings with
the year (`A05:2025`).

A clean scan means the tools found no known pattern. They cannot judge who should be allowed to do what (A01), whether
the design is sound (A06), or whether anyone would notice an attack (A09). Those need a person with the questions
below; report them as not assessed rather than passed when nobody answered.

## Scanners (run from the service root)

```bash
uvx bandit -q -r . -x ./.venv,./tests                              # Python patterns
uvx semgrep scan --metrics=off --error \
    --config p/python --config p/flask --config p/jwt .           # match the rulesets to the stack
uvx pip-audit -r requirements.txt                                  # uv project: uv audit; Node: npm audit
uvx ruff check --select S110,BLE001 .                              # swallowed exceptions
gitleaks dir . --redact                                            # working tree; `gitleaks git` for history
docker run --rm --network host ghcr.io/zaproxy/zaproxy:stable \
    zap-baseline.py -t http://localhost:8000                       # passive scan of a running local instance
```

Each exits non-zero on findings (ZAP: 1 failures, 2 warnings only). Semgrep downloads its rules from the registry.
`uv audit` was still marked experimental in uv 0.14. Run ZAP only against systems you are authorized to test; the
baseline scan is passive and crawls little of a JSON API, so give it real URLs or use `zap-api-scan.py` with the
OpenAPI file. `--network host` reaches `localhost` on Linux; on Docker Desktop target `host.docker.internal`.

## One check per category

| Category | Tool finds | Ask (no tool answers it) |
|----------|------------|--------------------------|
| A01 Broken Access Control | semgrep `ssrf-requests`, `ssrf-injection-requests` (SSRF only) | Does each handler check that this user owns this object? Run the two-user test below |
| A02 Security Misconfiguration | ZAP: missing CSP header, `Server` version leak; bandit B201 (Flask debug) | Are default accounts, debug routes and permissive CORS gone in the deployed config? |
| A03 Software Supply Chain Failures | `pip-audit`, `uv audit`, `npm audit` (known advisories) | Are installs locked, actions pinned to SHAs, and who can publish what CI runs? |
| A04 Cryptographic Failures | bandit B324 (MD5, SHA-1), B501 (`verify=False`) | What sensitive data is stored or sent, and is each path encrypted with managed keys? |
| A05 Injection | bandit B608, B602; semgrep `sql-injection-db-cursor-execute` | Are identifiers (sort column, table) from input checked against an allow list? |
| A06 Insecure Design | none | Which abuse cases were considered: replay, negative amounts, skipping a step, no rate or quota limit? |
| A07 Authentication Failures | semgrep `unverified-jwt-decode`; gitleaks (hard-coded credentials) | Is there lockout or rate limiting, MFA for privileged users, and does logout revoke the token? |
| A08 Software or Data Integrity Failures | bandit B301 (pickle), B506 (`yaml.load`) | Are webhooks, updates and artifacts verified by signature before use? |
| A09 Security Logging and Alerting Failures | none worth relying on | Fail a login five times: is it logged without the password, and does anything alert? |
| A10 Mishandling of Exceptional Conditions | ruff S110, BLE001; bandit B110 | When the auth or policy service throws or times out, is the request denied? Are partial writes rolled back? |

Two-user test for A01, the most common category and the one scanners miss. `TOKEN_B` belongs to a second user and
`ID_OF_A` to the first; anything but 403 or 404 is a finding. Repeat for update and delete, and keep it as an
integration test:

```bash
curl -s -o /dev/null -w '%{http_code}\n' -H "Authorization: Bearer $TOKEN_B" "$BASE/invoices/$ID_OF_A"
```

## Where the fixes and the CI jobs live

- Login, sessions, JWT verification, RBAC and ownership checks:
  [auth-implementation-patterns](../../auth-implementation-patterns/SKILL.md).
- Running these scanners in CI with severity thresholds:
  [security-ci-template](../../security-ci-template/SKILL.md).
