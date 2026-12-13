# Git Branch: Clean

Identify and remove branches that are already merged or have gone stale, without touching anything still in flight.

## Flags

| Flag | Effect |
|------|--------|
| `--base <branch>` | Base branch to compare against (default: `main`/`master`, auto-detected) |
| `--stale <days>` | Also flag branches with no commits in the last N days |
| `--remote` | Also clean matching remote-tracking branches |
| `--dry-run` | Preview only, make no changes (**default**) |
| `--yes` | Skip confirmation and delete |
| `--force-unmerged` | Force-delete branches with unmerged commits (`git branch -D`) — deliberately not named `--force`: unlike `finish`'s `--force` (skip prompts only), this one can discard commits |

## Execution

1. **Preflight:** `git fetch --all --prune`; read protected-branch config (below); resolve the base branch.
2. **Identify candidates:**
   - Merged: fully merged into `--base` (`git branch --merged <base>`, excluding `--base` itself).
   - Stale (only if `--stale <days>` given): last commit older than N days.
   - Exclude any branch matching the protected-branch list, regardless of merge/stale status.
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
   git branch -d <branch>                    # local
   git push origin --delete <branch>         # remote, if --remote
   git branch -D <branch>                    # unmerged, if --force-unmerged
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
