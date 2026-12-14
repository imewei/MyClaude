# Local Review Mode

Comprehensive security and quality review of uncommitted changes.

## Phase 1 — GATHER

```bash
git diff --name-only HEAD
```

If the tree is clean but the branch has commits its base does not, review those instead:
`git diff --name-only origin/HEAD...HEAD` (use the default branch name if `origin/HEAD` is unset; an unresolved base is an error, not an empty review: stop and report it).
If both are empty, stop: "Nothing to review."

## Phase 2 — REVIEW

Read each changed file in full. Check for:

**Security Issues (CRITICAL):**
- Hardcoded credentials, API keys, tokens
- SQL injection vulnerabilities
- XSS vulnerabilities
- Missing input validation
- Insecure dependencies
- Path traversal risks

**Code Quality (HIGH):**
- Functions > 50 lines
- Files > 800 lines
- Nesting depth > 4 levels
- Missing error handling
- console.log statements
- TODO/FIXME comments
- Missing JSDoc for public APIs

**Best Practices (MEDIUM):**
- Mutation patterns (use immutable instead)
- Emoji usage in code/comments
- Missing tests for new code
- Accessibility issues (a11y)

## Phase 3 — REPORT

Generate report with:
- Severity: CRITICAL, HIGH, MEDIUM, LOW
- File location and line numbers
- Issue description
- Suggested fix

Block commit if CRITICAL or HIGH issues found.
Never approve code with security vulnerabilities.
