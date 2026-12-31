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
- **`--all`:** every local branch except main/master. Start with the current branch, because uncommitted changes belong to it; if that is main, skip it, and stop
  if it has tracked changes, because they belong to no branch in the sweep. Before
  each later branch, go to it: if `git worktree list --porcelain` shows it checked out elsewhere, run steps 3a to 5 and
  the rebase in that worktree (`git -C <path>`), and skip the branch if that worktree has uncommitted changes, even under `--force`:
  they may be another session's work. Otherwise require a clean tree (`git status --porcelain` shows no tracked changes) and `git switch <branch>`. If the
  tree is dirty, stop the sweep. With `--dry-run`, switch nothing and inspect `git log`/`git diff <main>...<branch>` instead.
  Process each branch through steps 3-7 in turn; a failure on one branch (conflict, CI-blocked merge, etc.) is reported and skipped, not fatal to the sweep.

Below, `main` means the default branch detected in step 1, which may be `master`. Merge into it and sync it (5a.4, 5a.5, 6) from the
checkout that has it checked out, which `git worktree list --porcelain` shows; Git refuses to check it out in a second one.

### 3. Classify Each Branch: PR/MR or Direct

For each branch in scope, if a platform was detected:
```bash
# GitHub
gh pr list --head <branch> --state open --json number,mergeable,isDraft,mergeStateStatus,headRefOid,baseRefName,isCrossRepository
# GitLab
glab api "projects/:id/merge_requests?state=opened&source_branch=<branch>"
```

On GitLab read `iid`, `draft` and `sha` in place of `number`, `isDraft` and `headRefOid`; an MR whose `source_project_id` differs from its
`target_project_id` comes from a fork.

- Ignore an entry from a fork (`isCrossRepository: true`): its branch only happens to have the same name.
- The command succeeds and no entry is left → check for a PR/MR that is already merged: `git fetch --prune origin`, then `gh pr list --head <branch> --state merged --json number,headRefOid,baseRefName,isCrossRepository` (GitLab: `state=merged`). There is nothing left to merge, so go to step 6, only if it was merged into main from this repository, its head commit is the local branch tip, `origin/<branch>` is gone or at that same commit, and the tree is clean. With `--dry-run`, read the remote tip with `git ls-remote origin <branch>` instead of fetching, report this result and stop. Otherwise → **direct path** (step 5a).
- The command fails (network, login, rate limit) → the answer is unknown, not "no PR": report the error and skip this branch.
- Open result → **PR/MR path** (step 5b).
- `isDraft: true` → warn and ask before proceeding down the PR/MR path, even under `--force`; a draft signals the author doesn't consider it ready.
- **`gh`/`glab` not installed** (`command -v gh` / `command -v glab`): say that open PRs/MRs cannot be seen, and ask before taking the direct path, even under `--force`.

### 3a. Review Gate — Direct Path Only (skip if `--no-review`)

The PR/MR path already gets a review at step 5b.1 via `/review-pr`. Branches with no open PR/MR get no review otherwise, since they never pass through a PR — so run `/code-review` here, before anything is committed, pushed, or merged. `/code-review` needs no PR, so it fits this path where `/review-pr` (PR-only) cannot. By itself it reviews uncommitted changes; tell it to cover the commits in `main..<branch>` as well, since both are about to reach main.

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

On rejection (non-fast-forward): `git pull --rebase`, retry once; if it still fails, report and skip this branch (don't force-push without going through step 5b's explicit rebase-and-merge flow). On the direct path, commits that the rebase brought in are unreviewed: run step 3a again before step 5a.

Push runs for the direct path too, not just PR/MR branches: it's a remote backup of the branch before the merge attempt in step 5a, which matters most under `--all` — if a later branch in the sweep hits an unresolvable conflict and the run is aborted, every branch already pushed is recoverable from its remote ref even if its local copy gets left mid-merge.

### 5a. Direct Path — No PR/MR Open

1. Show the merge plan: branch, commit count ahead of main.
2. `--dry-run`: stop here (nothing was committed or pushed, see step 4).
3. Confirm unless `--force`: AskUserQuestion "Merge `<branch>` into main?" with options "Proceed", "Abort", "Show details".
4. Execute:
   ```bash
   git checkout main && git pull --ff-only origin main &&
   git merge <branch> --no-ff -m "Merge branch '<branch>'"
   ```
   If the checkout or the pull fails, nothing was merged: report it and skip this branch. On conflict: ask the user to resolve, skip this branch, or abort the whole run. Track the result.
5. Only if the merge succeeded, push main: `git push origin main`.

### 5b. PR/MR Path — Review, Rebase, Platform Merge

1. **Review gate** (skip if `--no-review`): on GitHub invoke `/review-pr <PR-number>`. That command is GitHub-only, so for a GitLab MR get the patch with `glab mr diff <number>` and run `/code-review` on the branch as in step 3a. Surface Critical/Important findings. On any Critical finding, stop this branch and ask whether to proceed anyway (default: no) — `--force` does not silently override a Critical finding.
2. **Rebase check:**
   ```bash
   git fetch origin <base> && git rev-list --left-right --count HEAD...origin/<base>   # <base>: the PR/MR's own target, baseRefName or target_branch
   ```
   If behind: `git rebase origin/<base>`. On conflict, ask the user to resolve or abort — never auto-resolve. If any conflict required a manual, non-mechanical resolution (not just a clean replay), push first (below), then re-run the review gate on the updated PR/MR before merging — the review in step 1 covered the pre-rebase diff, and conflict resolution can change code the review never saw. A clean rebase usually leaves the patch alone, but it drops edits made inside a merge commit. Compare `git diff origin/<base>...HEAD | git patch-id --stable` from before and after the rebase: if the first field is equal, the original review still stands; if not, re-run the review gate the same way. After a successful rebase, force-push with lease:
   ```bash
   git push --force-with-lease origin <branch>
   ```
   If a permission rule blocks the force-push, do not look for another way to push: skip this branch and give the user the command.
3. **Merge via platform CLI.** `--squash` below is the default, not a fixed invariant — prefer the repo's configured default merge method when detectable (branch protection / `mergeStateStatus`); if the method is ambiguous and `--force` was not given, ask before proceeding instead of assuming squash:
   ```bash
   # GitHub
   gh pr merge <number> --squash --match-head-commit <reviewed-sha> --delete-branch
   # GitLab
   glab mr merge <number> --squash --sha <reviewed-sha> --remove-source-branch
   ```
   With `--no-delete`, leave out `--delete-branch` / `--remove-source-branch`. `<reviewed-sha>` is the branch tip the last review covered, or that tip after a clean rebase, so a push made since then stops the merge. With `--no-review`, it is the tip after step 2.
4. `--dry-run` for this path: stop after step 1 (review) and report what steps 2-3 would do, without rebasing or merging.

### 6. Sync Main

```bash
git checkout main
git pull --ff-only origin main
```

### 7. Clean Up (skip if `--no-delete`)

- **Local worktree:** if the branch had a worktree (`git worktree list --porcelain`), remove it first, because Git refuses to delete a branch that a worktree has checked out (see `remove` in `references/worktree.md`) and run `git worktree prune`.
- **Local branch:** delete each successfully merged branch (`git branch -d`; already handled by `--delete-branch`/`--remove-source-branch` for platform merges, so only needed for the direct path, for a PR/MR that was already merged, or if the platform flag failed). After a squash or rebase merge `-d` refuses; use `-D` only if the merged PR/MR's head commit is the branch tip.
- **Remote branch:** delete the remote ref if the platform merge didn't already remove it (`git push origin --delete --force-with-lease=<branch>:<merged head commit> <branch>`). Git refuses with `stale info` if someone pushed to it after the merge: keep the branch and report it.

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

- **Direct-path merge:** step 5a.5 has already pushed it, so revert it and push the revert: `git revert -m 1 --no-edit <merge>`. Only a merge that was not pushed can be undone with `git reset --hard <hash of main before it>` (`git reflog show main`), on a clean tree.
- **PR/MR-path merge:** already pushed to the remote default branch; a local reset does not undo it. Revert that one commit and push the revert: `git revert --no-edit <hash>` for a squash merge, `git revert -m 1 --no-edit <hash>` for a merge commit. `/git-branch rollback --target <hash>` is not the tool here: it undoes everything after `<hash>` and keeps `<hash>`.
- **Restore a deleted branch:** `git checkout -b <name> <hash>` (find the hash via `git reflog`).
- **Abort a merge still in conflict:** `git merge --abort`.
- **Abort a rebase still in conflict:** `git rebase --abort`.
