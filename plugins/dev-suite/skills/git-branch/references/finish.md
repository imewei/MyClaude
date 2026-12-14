# Git Branch: Finish

Review the branch, commit what's outstanding, push, and merge it — directly into main if no PR/MR is open for it, or through review, rebase, and a platform merge if one is. Then sync main and clean up the worktree and branches this leaves behind.

## Flags

| Flag | Effect |
|------|--------|
| `--all` | Process every local branch (except main/master), not just the current one |
| `--skip-commit` | Fail if uncommitted changes exist, instead of committing them |
| `--no-delete` | Keep the branch, its remote, and its worktree after merging |
| `--force` | Skip confirmation prompts — never silently overrides a Critical review finding (§3a, §5b.1) or the draft-PR/MR warning (§3) |
| `--dry-run` | Show the plan only, make no changes |
| `--no-review` | Skip the review gate (`/code-review` or `/review-pr`), still rebases and merges |
| `--platform=github\|gitlab` | Force platform instead of auto-detecting from the `origin` remote |

With `--all`, confirmations still happen per branch (the isDraft warning at step 3, the merge-plan confirmation at 5a.3, an ambiguous merge method at 5b.3) unless `--force` is also given — `--all` alone does not imply non-interactive. Combine `--all --force` for a fully unattended sweep.

## Execution

### 1. Detect Platform and Repository State

Single command:
```bash
git remote get-url origin 2>/dev/null && git rev-parse --abbrev-ref HEAD && git status -s && git fetch --all --prune 2>&1 | tail -5 && git for-each-ref --format='%(refname:short)' refs/heads/ | grep -E '^(main|master)$' | head -1
```

`--dry-run`: omit `&& git fetch --all --prune 2>&1 | tail -5` (it updates remote-tracking refs).

**Platform detection:** `origin` URL containing `github.com` → GitHub (`gh` CLI); containing a GitLab host → GitLab (`glab` CLI); anything else → honor `--platform` if given, otherwise treat every branch as having no PR/MR (direct path only) and note that platform detection was skipped.

**Abort conditions:**
- No main/master branch → "Create main branch first: `git checkout -b main`"
- Detached HEAD → "Checkout a branch first"
- `--skip-commit` with dirty state → "Commit first or remove --skip-commit"
- Default scope, already on main/master → "Nothing to finish — already on the main branch"

### 2. Determine Scope

- **Default:** the current branch only.
- **`--all`:** every local branch except main/master. Process each branch through steps 3-7 in turn; a failure on one branch (conflict, CI-blocked merge, etc.) is reported and skipped, not fatal to the sweep.

### 3. Classify Each Branch: PR/MR or Direct

For each branch in scope, if a platform was detected:
```bash
# GitHub
gh pr view <branch> --json number,state,mergeable,isDraft,mergeStateStatus 2>/dev/null
# GitLab
glab mr view <branch> --output json 2>/dev/null
```

- No result, or `state` is not open → **direct path** (step 5a).
- Open result → **PR/MR path** (step 5b).
- `isDraft: true` → warn and ask before proceeding down the PR/MR path, even under `--force`; a draft signals the author doesn't consider it ready.
- **`gh`/`glab` not installed**: the command above fails outright rather than returning "no result" — check for the binary first (`command -v gh` / `command -v glab`); if missing, treat platform detection as skipped (every branch takes the direct path) and say so, same as an undetected platform. Don't let a missing CLI masquerade as "no PR/MR open".
- `glab`'s exact JSON flag varies by version (`--output json` vs `-F json` across releases) — if the command above errors on flag parsing rather than returning no data, retry with `-F json` before falling back to "platform detection skipped".

### 3a. Review Gate — Direct Path Only (skip if `--no-review`)

The PR/MR path already gets a review at step 5b.1 via `/review-pr`. Branches with no open PR/MR get no review otherwise, since they never pass through a PR — so run `/code-review` here, before anything is committed, pushed, or merged. `/code-review` covers uncommitted local changes directly (no PR needed), so it fits this path where `/review-pr` (PR-only) cannot.

Surface Critical/Important findings. On any Critical finding, stop this branch and ask whether to proceed anyway (default: no) — `--force` does not silently override a Critical finding.

### 4. Commit Outstanding Work (if dirty and no `--skip-commit`)

`--dry-run`: skip steps 4 and 5 entirely (no `git add`, commit or push). Report what would be committed and pushed, then go to 5a.1 or 5b.4.

```bash
git add -u && git diff --cached --stat
```

Stages only already-tracked modifications. If untracked files exist (`git status --short` shows `??` entries), list them and ask before adding any — even under `--force`, which skips confirmation prompts but must never silently sweep up `.env` files, keys, or build artifacts that were never meant to be committed.

Generate a conventional commit message from the changed files.

### 5. Push

```bash
git push -u origin <branch>
```

On rejection (non-fast-forward): `git pull --rebase`, retry once; if it still fails, report and skip this branch (don't force-push without going through step 5b's explicit rebase-and-merge flow).

Push runs for the direct path too, not just PR/MR branches: it's a remote backup of the branch before the merge attempt in step 5a, which matters most under `--all` — if a later branch in the sweep hits an unresolvable conflict and the run is aborted, every branch already pushed is recoverable from its remote ref even if its local copy gets left mid-merge.

### 5a. Direct Path — No PR/MR Open

1. Show the merge plan: branch, commit count ahead of main.
2. `--dry-run`: stop here (nothing was committed or pushed, see step 4).
3. Confirm unless `--force`: AskUserQuestion "Merge `<branch>` into main?" with options "Proceed", "Abort", "Show details".
4. Execute:
   ```bash
   git checkout main
   git merge <branch> --no-ff -m "Merge branch '<branch>'"
   ```
   On conflict: ask the user to resolve, skip this branch, or abort the whole run. Track the result.
5. Push main: `git push origin main`.

### 5b. PR/MR Path — Review, Rebase, Platform Merge

1. **Review gate** (skip if `--no-review`): invoke `/review-pr <PR-or-MR-number>`. Surface Critical/Important findings. On any Critical finding, stop this branch and ask whether to proceed anyway (default: no) — `--force` does not silently override a Critical finding.
2. **Rebase check:**
   ```bash
   git fetch origin main && git rev-list --left-right --count HEAD...origin/main
   ```
   If behind main: `git rebase origin/main`. On conflict, ask the user to resolve or abort — never auto-resolve. If any conflict required a manual, non-mechanical resolution (not just a clean replay), re-run the review gate on the rebased result before merging — the review in step 1 covered the pre-rebase diff, and conflict resolution can change code the review never saw. A clean rebase (no conflicts) doesn't change the diff, so the original review still stands. After a successful rebase, force-push with lease:
   ```bash
   git push --force-with-lease origin <branch>
   ```
3. **Merge via platform CLI.** `--squash` below is the default, not a fixed invariant — prefer the repo's configured default merge method when detectable (branch protection / `mergeStateStatus`); if the method is ambiguous and `--force` was not given, ask before proceeding instead of assuming squash:
   ```bash
   # GitHub
   gh pr merge <number> --squash --delete-branch
   # GitLab
   glab mr merge <number> --squash --remove-source-branch
   ```
4. `--dry-run` for this path: stop after step 1 (review) and report what steps 2-3 would do, without rebasing or merging.

### 6. Sync Main

```bash
git checkout main
git pull --ff-only origin main
```

### 7. Clean Up (skip if `--no-delete`)

- **Local branch:** delete each successfully merged branch (`git branch -d`; already handled by `--delete-branch`/`--remove-source-branch` for platform merges, so only needed for the direct path or if the platform flag failed).
- **Local worktree:** if the branch had a worktree (`git worktree list --porcelain`), remove it (see `remove` in `references/worktree.md`) and run `git worktree prune`.
- **Remote branch:** delete the remote ref if the platform merge didn't already remove it (`git push origin --delete <branch>`).

### 8. Report

```markdown
## Finish Report

| Branch | Path | Review | Rebase | Merge | Cleanup |
|--------|------|--------|--------|-------|---------|
| feature/x | PR #42 | ✅ no criticals | rebased, 3 commits | squash-merged | branch + worktree + remote removed |
| chore/y | direct | — | — | merged --no-ff | branch removed |

Skipped: <branch> (merge conflict — resolve manually and re-run)

Next steps: none | manual conflict resolution needed on <branch>
```

## Examples

```bash
# Finish the current branch (default action, no action word needed)
/git-branch
/git-branch --dry-run

# Finish a branch with an open PR without a review gate
/git-branch finish --no-review

# Sweep every local branch, no prompts
/git-branch finish --all --force

# Finish, but never delete anything afterward
/git-branch finish --no-delete
```

## Rollback (Finish)

- **Direct-path merge:** `git reset --hard HEAD~1` only undoes the single most recent merge and discards any uncommitted work — after a multi-branch `--all` run, find the commit `main` was at before this run via `git reflog show main` and `git reset --hard <that-hash>` instead.
- **PR/MR-path merge:** already pushed to the remote default branch; a local reset does not undo it. Use `/git-branch rollback --mode revert --target <merge-commit>` (see `references/rollback.md`; or `git revert -m 1 <merge-commit>` directly for a squash/no-ff merge) and push the revert.
- **Restore a deleted branch:** `git checkout -b <name> <hash>` (find the hash via `git reflog`).
- **Abort a merge still in conflict:** `git merge --abort`.
- **Abort a rebase still in conflict:** `git rebase --abort`.
