---
name: code-review
description: Use when asked to review code, either uncommitted local changes (the default) or a GitHub PR when given its number or URL. For a six-agent parallel PR review use /review-pr.
argument-hint: "[pr-number | pr-url | blank for local review] [--pr] [--approve | --request-changes]"
---

# Code Review

> PR review mode adapted from PRPs-agentic-eng by Wirasm. Part of the PRP workflow series.

**Input**: $ARGUMENTS

## Expert Agent

- **`quality-specialist`**: Conducts deep code reviews focused on security, performance, maintainability, and test coverage.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/quality-specialist.md`

## Mode Selection

Mode selection applies whenever a change is to be reviewed: by the user, by `/git-branch finish`, or by a hub that invoked this skill for a review: read exactly one reference file from this skill's directory and follow its phases.

A reader sent here only for the review process (an agent such as `quality-specialist`, or the `testing-and-quality` hub answering a question about review standards) uses the 6-step process and checklists below, opens no mode reference, and publishes nothing to GitHub.

| Input | Mode | Read |
|-------|------|------|
| A PR number, PR URL, or `--pr` | PR Review Mode | `references/pr-review.md` |
| Anything else, or blank | Local Review Mode | `references/local-review.md` |

## 1. The 6-Step Review Process

1.  **Context**: Understand the scope and risks of the change.
2.  **Architecture**: Verify design patterns and system fit.
3.  **Logic**: Check for edge cases, error handling, and DRY principles.
4.  **Security & Perf**: Look for vulnerabilities and performance bottlenecks (e.g., N+1 queries).
5.  **Tests**: Ensure adequate coverage and meaningful assertions.
6.  **Feedback**: Provide actionable, prioritized, and constructive comments.

## 2. Review Checklists

### Security
- [ ] No hardcoded secrets or credentials.
- [ ] Input validation and output encoding present.
- [ ] Protection against common attacks (SQLi, XSS, CSRF).

### Performance
- [ ] Efficient database queries (indexed, no N+1).
- [ ] Minimal memory allocations in hot paths.
- [ ] Appropriate use of caching.

## 3. Communication Standards

- **Prioritize**: Distinguish between blocking issues, important improvements, and minor nits.
- **Tone**: Use collaborative language ("We should consider...") rather than accusatory.
- **Efficiency**: Aim for a 24-hour response time on reviews.

## 4. Code Review Checklist

- [ ] Logic is correct and handles error states.
- [ ] Code follows project style and idiomatic patterns.
- [ ] Automated tests pass and cover new logic.
- [ ] Documentation is updated if public APIs changed.

## Edge Cases (PR Review Mode)

- **No `gh` CLI**: Fall back to local-only review (read the diff, skip GitHub publish). Warn user.
- **Diverged branches**: Suggest `git fetch origin && git rebase origin/<base>` before review.
- **Large PRs (>50 files)**: Warn about review scope. Focus on source changes first, then tests, then config/docs.

## dev-suite Integration

The two mode references are adapted from the upstream command (`ecc:code-review`). The following is dev-suite-specific wiring.

- **Phase 2 (Local Review Mode)** and **Phase 3 (PR Review Mode)** — delegate to `quality-specialist` (applies the 6-step process above: Context → Architecture → Logic → Security & Perf → Tests → Feedback) instead of reviewing inline. The checklists above and the severity tiers in the mode reference still apply as `quality-specialist`'s scope.
- **Phase 4 (VALIDATE, PR Review Mode)** — for Python projects, prefer `uv run pytest` and `uv run ruff check .` over bare `pytest` per this repo's tooling.
- See also `/review-pr` — multi-agent fan-out (`code-reviewer`, `comment-analyzer`, `pr-test-analyzer`, `silent-failure-hunter`, `type-design-analyzer`, `code-simplifier`), PR-only, report-only, no GitHub publish. This skill is single-pass, covers local diffs too, and can publish to GitHub.
- `/git-branch finish` invokes this skill as its review gate for the no-PR/MR direct-merge path (and `/review-pr` for the PR/MR path) before committing, pushing, or merging.
