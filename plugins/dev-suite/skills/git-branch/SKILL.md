---
name: git-branch
description: Full branch lifecycle — finish a branch end-to-end (review, commit, push, merge direct or via PR/MR, sync, cleanup), sweep merged/stale branches, roll back to a prior revision, or manage worktrees. Use only when asked to finish, merge, clean up or roll back a branch, or to manage worktrees; not for a plain commit or push.
argument-hint: "[finish (default)|clean|rollback|worktree] [action-specific options]"
allowed-tools: [Bash, Read, Task, AskUserQuestion]
---


# Git Branch

Routes to `automation-engineer` via `dev-suite:dev-workflows` → `git-workflow`; `finish` invokes `/code-review` (no-PR/MR path) or `/review-pr` (PR/MR path) as its review gate.

One command for a branch's full lifecycle. The first argument selects the action; everything after it is that action's own flags. If the first token starts with `-` or is absent, there is no action word — treat it as `finish` and pass every argument through as `finish`'s own flags (e.g. bare `/git-branch --dry-run` runs `finish --dry-run`).

**Arguments:** $ARGUMENTS

## Actions

| Action | Default? | Purpose |
|--------|----------|---------|
| `finish` | Yes — used when the first argument isn't `clean`, `rollback`, or `worktree` | Review, commit, push, and merge the current (or `--all`) branch, then sync main and clean up |
| `clean` | | Sweep merged/stale local and remote branches, dry-run by default |
| `rollback` | | Interactively reset or revert a branch to a prior commit or tag, dry-run by default |
| `worktree` | | Manage Git worktrees: `add`/`list`/`remove`/`prune`/`migrate` |

## Load the action

Read exactly one reference file from this skill's directory, the one for the selected action, and follow it. Do not act from this page alone: the flags, confirmations and safety rules live in the reference.

| Action | Read |
|--------|------|
| `finish` | `references/finish.md` |
| `clean` | `references/clean.md` |
| `rollback` | `references/rollback.md` |
| `worktree` | `references/worktree.md` |

Cross-references between actions (for example Rollback's use of Clean's protected-branch list, or Finish's use of Worktree's `remove`) point at the other reference file; read it only when the step needs it.

## Related

- `/code-review` — the review gate `finish` invokes for the no-PR/MR direct path; run it standalone for a review without merging.
- `/review-pr` — the review gate `finish` invokes for PR/MR branches; run it standalone for a review without merging.
