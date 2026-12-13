# Git Branch: Rollback

Safely roll a branch back to a prior version, interactively when arguments are omitted.

## Flags

| Flag | Effect |
|------|--------|
| `--branch <branch>` | Branch to roll back |
| `--target <rev>` | Target commit, tag, or reflog entry |
| `--mode reset\|revert` | Rollback mode |
| `--depth <n>` | Number of recent revisions to list (default 20) |
| `--dry-run` | Preview only, make no changes (**default**) |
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
5. **Final confirmation:** show the exact command sequence. Wait unless `--yes`.
6. **Execute:**
   ```bash
   # reset mode
   git switch <branch>
   git reset --hard <target>

   # revert mode
   git switch <branch>
   git revert --no-edit <target>..HEAD
   ```

## Safety Guardrails

1. **Automatic backup** — the pre-rollback HEAD lands in reflog automatically; note its hash in the report for `git reset --hard <hash>` recovery.
2. **Protected branches** — `main`/`master`/`production` (same set Clean implicitly protects) require explicit extra confirmation, even with `--yes`.
3. **`--dry-run` by default.**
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
