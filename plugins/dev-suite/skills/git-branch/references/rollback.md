# Git Branch: Rollback

Safely roll a branch back to a prior version, interactively when arguments are omitted.

## Flags

| Flag | Effect |
|------|--------|
| `--branch <branch>` | Branch to roll back |
| `--target <rev>` | Target commit, tag, or reflog entry |
| `--mode reset\|revert` | Rollback mode |
| `--depth <n>` | Number of recent revisions to list (default 20) |
| `--dry-run` | Preview only: show the command sequence of step 5 and stop (without it: preview, then ask) |
| `--yes` | Skip confirmation and execute |

## Execution

1. **Sync remote:** `git fetch --all --prune`.
2. **Select branch:** list local/remote branches, filter protected ones (the config in `references/clean.md`), use `--branch` or ask.
3. **Select target revision:** show the last N revisions (`git log --oneline -<depth>`) and tags reachable from the branch (`git tag --merged`); use `--target` or ask.
4. **Select mode:**

   | Mode | Effect | Push method |
   |------|--------|-------------|
   | `reset` | Hard rollback, rewrites history | `--force-with-lease` |
   | `revert` | Generates inverse commit(s), preserves history | normal push |

   Default to `revert` unless `--mode reset` is explicit.
5. **Final confirmation:** show the exact command sequence. Stop here for `--dry-run`; otherwise wait for the answer unless `--yes`.
6. **Check the tree:** `git status --porcelain` must show no tracked changes, in either mode. `reset --hard` destroys them and
   the reflog cannot bring them back, so stop and ask the user to commit or stash them first, even with `--yes`.
7. **Execute:** if step 1 left the branch behind or diverged from its remote, say so and ask before going on.
   ```bash
   # reset mode
   git switch --no-track --no-overwrite-ignore -C <branch> <target>   # switches and resets; refuses to overwrite untracked or ignored files

   # revert mode
   git switch --no-overwrite-ignore <branch>
   git revert --no-edit <target>..HEAD      # undoes everything after <target>, not <target> itself
   ```
   If the reset aborts because files would be overwritten, show them and ask the user to move them; `git reset --hard` would destroy them.

   Plain `git revert` stops at a merge commit. If `git rev-list --merges <target>..HEAD` prints anything, revert along the first parent instead:
   `git revert --no-edit -m 1 $(git rev-list --first-parent <target>..HEAD)`. Afterwards `git diff <target>` must be empty.

## Safety Guardrails

1. **Automatic backup** — the old tip stays in the reflog of `<branch>`; note its hash in the report for `git reset --hard <hash>` recovery. This covers commits only, never uncommitted changes.
2. **Protected branches** — `main`/`master`/`production` (same set Clean implicitly protects) require explicit extra confirmation, even with `--yes`.
3. **Preview first** — nothing changes before the confirmation in step 5; `--dry-run` stops there.
4. **No `--force`** — force-pushing after `reset` mode needs a manual, deliberate command.

## Examples

```bash
/git-branch rollback
/git-branch rollback --branch dev
/git-branch rollback --branch main --target v1.2.0 --mode reset --yes
/git-branch rollback --branch release/v2.1 --target v2.0.5 --mode revert
```

## Notes

- **`reset` vs `revert`**: `reset` rewrites history and needs a force-push; `revert` is the safer default and preserves history.
- **LFS / submodules**: verify consistency before rolling back.
- **CI**: a rollback push may re-trigger pipelines.
