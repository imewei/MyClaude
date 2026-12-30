---
description: Use when asked for a thorough or multi-agent review of a GitHub PR. Six specialized agents run in parallel (comments, tests, errors, types, code, simplify) and report findings without publishing. For a single-pass review, or for local changes, use /code-review.
argument-hint: "[PR-number-or-URL] [--focus=comments|tests|errors|types|code|simplify]"
---

Run a comprehensive multi-perspective review of a pull request.

## Usage

```bash
/review-pr                       # current branch's PR, all six passes
/review-pr 482 --focus=tests      # one PR, one pass
/review-pr https://github.com/org/repo/pull/482
```

Syntax: `/review-pr [PR-number-or-URL] [--focus=comments|tests|errors|types|code|simplify]`

If no PR is specified, review the current branch's PR. If no focus is specified, run the full review stack.

## Steps

1. Identify the PR:
   - use `gh pr view` to get PR details, changed files, and diff
2. Find project guidance:
   - look for `CLAUDE.md`, lint config, TypeScript config, repo conventions
3. Run specialized review agents:
   - `code-reviewer`
   - `comment-analyzer`
   - `pr-test-analyzer`
   - `silent-failure-hunter`
   - `type-design-analyzer`
   - `code-simplifier`
4. Aggregate results:
   - dedupe overlapping findings
   - rank by severity
5. Report findings grouped by severity

## Confidence Rule

Only report issues with confidence >= 80:

- Critical: bugs, security, data loss
- Important: missing tests, quality problems, style violations
- Advisory: suggestions only when explicitly requested

---

## dev-suite Integration

Everything above this line is the unmodified upstream command (`ecc:review-pr`), except the frontmatter: a reworded
`description`, and an added `argument-hint` (upstream has none — added for `/help` autocomplete and command discovery,
copied verbatim from the `## Usage` line already present in the body). The following is dev-suite-specific wiring, added
without altering the copied text above.

- The 6 fan-out agents (`code-reviewer`, `comment-analyzer`, `pr-test-analyzer`, `silent-failure-hunter`,
  `type-design-analyzer`, `code-simplifier`) intentionally run on `model: sonnet` (`comment-analyzer` on `haiku`) as
  lightweight parallel passes — a deliberate design choice, not an unnoticed deviation from CLAUDE.md §7's
  Opus-for-review routing. Contrast with `quality-specialist` (`model: opus`), dev-suite's general-purpose review/audit
  agent, used by `/code-review` and `dev-suite:code-review`.
- Step 3 with `--focus`: run only the matching agent. `comments` is `comment-analyzer`, `tests` is `pr-test-analyzer`,
  `errors` is `silent-failure-hunter`, `types` is `type-design-analyzer`, `code` is `code-reviewer`, `simplify` is
  `code-simplifier`. Without `--focus`, start all six in one message so they run in parallel.
- If an agent fails or returns nothing, name the missing pass in the report. Never present a partial review as a full
  one.
- Step 1: `gh pr view` returns metadata, not the patch. Fetch the patch with `gh pr diff <PR>` and hand that diff to
  every agent, so each pass reviews the PR and not the local checkout; the agents' Read and Grep see the local checkout,
  so state that it must be clean and at the PR head (`headRefOid` from `gh pr view --json`, `git status --porcelain`
  empty) or treat the diff as authoritative.
- This command is report-only: `code-simplifier` reports its suggestions here and edits nothing.
- See also `/code-review` — single-pass, covers local diffs too, can publish the review to GitHub (`gh pr review`,
  inline comments). This command is multi-agent, PR-only, and report-only (no GitHub publish).
