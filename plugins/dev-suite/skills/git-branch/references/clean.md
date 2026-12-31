# Git Branch: Clean

Identify and remove branches that are already merged or have gone stale, without touching anything still in flight.

## Flags

| Flag | Effect |
|------|--------|
| `--base <branch>` | Base branch to compare against (default: `main`/`master`, auto-detected) |
| `--stale <days>` | Also flag branches with no commits in the last N days |
| `--remote` | Also clean matching remote-tracking branches |
| `--dry-run` | Preview only: stop after step 3 (without it: preview, then ask) |
| `--yes` | Skip confirmation and delete |
| `--force-unmerged` | Force-delete branches with unmerged commits (`git branch -D`) — deliberately not named `--force`: unlike `finish`'s `--force` (skip prompts only), this one can discard commits |

## Execution

1. **Preflight:** `git fetch --all --prune`; read protected-branch config (below); resolve the base branch.
2. **Identify candidates:**
   - Merged: fully merged into `--base` (`git branch --merged <base>`, excluding `--base` itself).
   - Stale (only if `--stale <days>` given): last commit older than N days.
   - A stale branch that is not merged is listed as **unmerged** with its commit count, and is deleted only with `--force-unmerged`.
   - With `--remote`, judge the remote ref by itself: it can hold commits the local branch lacks. It counts as merged only if
     `git merge-base --is-ancestor origin/<branch> origin/<base>` succeeds.
   - Exclude the current branch, any branch checked out in a worktree (`git worktree list`), and any branch matching the
     protected-branch list, regardless of merge/stale status.
3. **Report preview:**
   ```markdown
   ## Branches to delete

   #### Merged
   - feature/old-feature (merged 3 days ago)

   #### Stale
   - experiment/old-test (last commit 90 days ago)
   ```
   Stop here for `--dry-run`.
4. **Confirm:** unless `--yes`, AskUserQuestion "Delete N branches?" with options "Proceed", "Abort", "Show details".
5. **Execute:**
   ```bash
   git merge-base --is-ancestor <branch> <base> && git branch -D <branch>   # local, merged: `-d` checks HEAD, not --base
   # remote, if --remote: only a merged tip (or --force-unmerged), and only if it still is the previewed commit
   git ls-remote origin refs/heads/<branch>  # compare with the previewed SHA; skip the branch if it moved
   git push origin --delete <branch>
   git branch -D <branch>                    # local, unmerged, if --force-unmerged
   ```
   Track and report any deletion failures.

## Protected Branches

```bash
git config --add branch.cleanup.protected develop
git config --add branch.cleanup.protected 'release/*'
git config --get-all branch.cleanup.protected
```

`--base`, `main`, `master`, and `production` are always implicitly protected (matching the hardcoded protection in `references/rollback.md` — a branch named `production` deserves the same floor of protection whether it's being deleted or rolled back).

## Examples

```bash
/git-branch clean --dry-run
/git-branch clean --stale 90
/git-branch clean --base release/v2.1 --remote --yes
```
