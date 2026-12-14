# Iterative Error Resolution for CI/CD

Diagnostic reference: error categories, what each fix does, and the knowledge-base format. It is safe to read during
ordinary CI triage. Use it to diagnose and explain; it gives no instruction to run anything.

## Expert Agent

For CI/CD error diagnosis and pipeline troubleshooting, delegate to:

- **`automation-engineer`**: Debugs pipeline failures by matching logs against the categories below.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/automation-engineer.md`

---

## Error Categories

| Category | Examples | Typical remedy (the engine implements only the Fix Patterns below) |
|----------|----------|--------------|
| Dependency | npm ERESOLVE, pip conflicts | Version relaxation, flags |
| Build | TypeScript errors, ESLint | Auto-fix, type corrections |
| Test | Jest failures, pytest | Snapshot update, assertions |
| Runtime | OOM, timeout | Resource limits, retries |
| Network | ETIMEDOUT, ENOTFOUND | Retry logic, fallback |

---

## Fix Patterns

These are what `engine.py`'s `fix_*` methods actually do — not runnable
snippets, since every one of these has a safety detail a naive `sed`/`jq`
one-liner gets wrong (silently removing a real dependency on a registry
outage, lowering a deliberately-raised timeout, corrupting YAML). Do not
hand-reimplement these as one-liners.

| Error type | What the engine does | Why it's not simpler |
|---|---|---|
| `npm_eresolve` | Appends `--legacy-peer-deps` to `npm install`/`npm ci`, only in workflow files that contain `npm install` and do not already carry the flag (a file with only `npm ci` is left unchanged) | Masks the conflict rather than resolving it — treated as a stopgap, not a fix |
| `npm_404` | **Never auto-removes.** Listed under manual review by error type and reason; the plan does not print the package name | A 404 is also what a registry outage or private-scope auth failure looks like |
| `python_import` | Installs from a closed module→package allowlist (`cv2`→`opencv-python`, `PIL`→`Pillow`, `sklearn`→`scikit-learn`) and appends to `requirements.txt` with a dedup check | An unmapped module name goes to a human — a well-formed name from CI log text is not evidence it's the real package |
| `eslint_error` | Runs `npx eslint . --fix`, reads the real exit code (0=success, 1=partial, ≥2=failed) | Exit 1 means unfixable errors remain. The handler returns PARTIAL, which the loop still counts as applied, so the change is committed and pushed and only the CI rerun shows what is left |
| `oom` | Injects `NODE_OPTIONS` into the workflow's top-level `env:` block, parsing and re-parsing the YAML to verify the edit actually landed before writing | A blind `sed -i '/env:/a...'` can append after the wrong `env:` or produce invalid YAML with no verification |
| `timeout` | Raises `timeout-minutes` via `max(existing, 60)` — never lowers a deliberately-set higher value | A flat `sed -i 's/timeout-minutes: [0-9]*/timeout-minutes: 60/'` silently *lowers* an intentional 120 |
| `test_failure` (snapshot) | Regenerates snapshots **only** with `--allow-suppression`, returns PARTIAL (the loop still prints "Fix applied" and counts it), and sets a flag that adds a warning when the rerun is green; the run still exits as success and the knowledge base credits it | Suppresses the failure rather than fixing it — a rewritten expectation makes the loop's own exit condition true regardless of whether the change was correct |

---

## Knowledge Base

The real `KnowledgeBase` in `engine.py` is a flat per-error-type running
average, not a recency-weighted history:

- Keyed by error type (`npm_eresolve`, `oom`, ...) — the same key
  `parse_logs` assigns, so recording a fix and reading its confidence back
  never mismatch.
- `base_confidence` = `successes / total_attempts`.
- A type's recorded confidence is ignored until it has `MIN_SAMPLES = 3`
  attempts — under that, both knowledge-base inputs fall back to neutral (0.5), so
  `calculate_confidence` returns 0.60 (0.70 for `npm_eresolve`, `npm_404`, `python_import`) and
  a single lucky result cannot pin it at 100%.
- Persisted to `.github/fix-knowledge-base.json` once an iteration's rerun reaches status evaluation. An iteration that
  stops earlier (commit or push failure, workflow not started, wait timed out) records nothing.

**Version**: 1.0.5
