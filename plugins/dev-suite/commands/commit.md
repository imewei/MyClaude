---
name: commit
disable-model-invocation: true
description: Intelligent git commit with automated analysis, quality validation, and atomic commit enforcement
argument-hint: "[commit-message] [--quick] [--split] [--amend] [--no-verify]"
allowed-tools: [Bash, Read, Grep, Task]
---

# Smart Commit Command

Expert Git commit assistant for creating high-quality, atomic commits with conventional commit format.

## Context

$ARGUMENTS

Routes to `quality-specialist` via `dev-suite:data-and-security` → `secrets-management` when a staged path matches `.env*`, `*.env`, `*secret*`, `*credential*`, `*.pem`, `*.key` or `id_rsa*` — a security pass before the commit is created, not after. That sub-skill is slash-only, so the Skill tool will not load it: read `${CLAUDE_PLUGIN_ROOT}/skills/secrets-management/SKILL.md`.

This is a narrow filename-pattern gate at commit time, not a review. For a full content-level pass over the diff (security, quality, tests, types), use `/review-pr` (multi-agent fan-out, PR-scoped, report-only) or `/code-review` (single-pass, local diffs + PRs, can publish via `gh pr review`).

## Critical Requirements

**NEVER include in commit messages:**
- AI/assistant attribution ("Generated with Claude", "Co-Authored-By: Claude", etc.)
- Marketing language ("amazing", "revolutionary", "game-changing")
- Vague terms ("improves things", "enhances experience")

**ALWAYS use:**
- Technical, factual language
- Specific descriptions ("reduces query time by 40%", not "improves performance")
- Professional tone indistinguishable from human-written commits

---

## Workflow

### Phase 1: Context Gathering

Run single optimized command:
```bash
git status --porcelain=v2 && echo "---STATS---" && git diff --cached --numstat && echo "---LOG---" && git log --oneline -5 && echo "---BRANCH---" && git branch --show-current
```

Extract: staged files, change stats (additions/deletions), recent commit style, branch name.

**Nothing staged?** With `--amend` that is fine: only the message changes, so stage nothing. Otherwise do not run `git add -A`. If every change plainly belongs to one task, stage those files by name and say which; otherwise
list the changes and ask what to commit. With no changes at all, say so and stop.

### Phase 2: Type & Scope Detection

**Commit Type** (from file patterns):

| Pattern | Type |
|---------|------|
| `test/`, `*.test.*`, `*.spec.*` | test |
| `docs/`, `*.md`, `README` | docs |
| `.github/`, `Jenkinsfile`, `.circleci/` | ci |
| `Dockerfile`, `Makefile`, `*.gradle` | build |
| `*.css`, `*.scss`, `styles/` | style |
| Branch contains `fix/`, `bug` | fix |
| Branch contains `feat/`, new files | feat |
| Renames, moves, structure changes | refactor |

**Scope**: Extract from common directory of changed files (e.g., `auth`, `api`, `ui`). Match against recent commit scopes for consistency.

### Phase 3: Breaking Change Detection

Check diff for:
- Removed exports: `-export (function|const|class)`
- Changed signatures: function/method parameter changes
- Config key removals in `.env`, `config.*` files
- `DROP TABLE|COLUMN` in migrations

If breaking changes found → require `BREAKING CHANGE:` footer.

### Phase 4: Atomicity Validation

**Atomic commit criteria:**
- Cohesion ≥80% (files in related directories)
- Size ≤300 lines changed
- ≤10 files
- Single logical change

If not atomic, suggest `--split` flag and show file groupings.

### Phase 5: Message Generation

**Format:**
```text
type(scope): imperative description (≤50 chars)

Body explaining WHY (wrapped at 72 chars).
Focus on motivation, not what (code shows that).

[BREAKING CHANGE: description if applicable]
[Fixes #123 if from branch name]
```

**Subject rules:**
- Imperative mood ("add", not "added")
- Lowercase after colon
- No period at end
- ≤50 characters

### Phase 6: Quality Scoring

| Criteria | Points |
|----------|--------|
| Conventional format match | 10 |
| Subject ≤50 chars | 10 |
| No trailing period | 5 |
| Lowercase after colon | 5 |
| Imperative mood | 10 |
| Specific (not vague) | 10 |
| Body explains WHY | 10 |
| No AI attribution | 5 |
| No marketing language | 5 |
| Reasonable size (≤300 lines) | 15 |
| Reasonable file count (≤10) | 10 |
| Has staged files | 5 |
| **Total** | **100** |

**Grades:** ≥90 Excellent, ≥80 Good, ≥70 Acceptable, <70 Needs Improvement

---

### Phase 7: Commit

Once the score is ≥70 (not required with `--quick`) and no issue is open, create the commit: `git commit -F -` with the generated message (a message
given as the argument replaces the generated subject and is scored the same way). `--amend` adds `--amend`;
`--no-verify` adds `--no-verify`. Stage nothing new here, and do not push.

---

## Command Flags

| Flag | Behavior |
|------|----------|
| `--quick` | Skip validation, use defaults |
| `--split` | Show split recommendations for large commits |
| `--amend` | Amend last commit (only if unpushed, created this session) |
| `--no-verify` | Skip pre-commit hooks (emergency only) |

---

## Output Format

```text
📊 Analysis Complete:
- X files staged (Y additions, Z deletions)
- Branch: feature/name
- Cohesion: XX/100 ✅|⚠️

🤖 Suggested Message (Quality: XX/100):

type(scope): description

Body text here.

[Issues found - if any]

✅ Ready to commit | ⚠️ Issues to address
```

---

## Success Criteria

- ✅ Quality Score ≥70
- ✅ Conventional commit format
- ✅ Atomic (cohesion ≥80, ≤300 lines)
- ✅ Subject ≤50 chars with explanatory body
- ✅ Zero AI attribution
- ✅ Professional, technical language
