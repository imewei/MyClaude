# Git Branch: Worktree

Manage Git worktrees in a structured directory, with smart defaults and IDE integration.

## Subcommands

| Subcommand | Effect |
|------------|--------|
| `add <path>` | Create a new worktree |
| `list` | List all worktrees |
| `remove <path>` | Remove a worktree |
| `prune` | Clean up stale worktree references |
| `migrate <target>` | Migrate content into a target worktree |

## Flags

| Flag | Effect |
|------|--------|
| `-b <branch>` | Create a new branch for the worktree |
| `-o, --open` | Open in an IDE after creation |
| `--from <source>` | Migration source path |
| `--stash` | Migrate stash entries |
| `--track` | Track a remote branch |
| `--detach` | Detached HEAD |
| `--lock` | Lock the worktree against pruning |

## Directory Layout

```text
parent-directory/
├── your-project/            # main checkout
│   ├── .git/
│   └── src/
└── .worktrees/               # worktree management directory
    └── your-project/
        ├── feature-ui/       # feature branch
        ├── hotfix/           # fix branch
        └── debug/            # scratch worktree
```

## Execution

- **Add:** verify the current directory is a Git repository; compute the path `../.worktrees/<project-name>/<path>`; create it (`git worktree add`, with `-b` if a new branch was requested); copy git-ignored `.env*` files from the source checkout; optionally open in an IDE.
- **List:** `git worktree list`.
- **Remove:** `git worktree remove <path>`.
- **Prune:** `git worktree prune` — clears stale administrative files for worktrees whose directory was deleted outside Git.
- **Migrate:** verify the source has uncommitted content and the target is clean; show the changes about to move; migrate (`git stash` in source → `git stash pop` in target, or `--stash` for stash-entry migration); confirm the result.

## Examples

```bash
/git-branch worktree add feature-ui
/git-branch worktree add feature-ui -o
/git-branch worktree add hotfix -b fix/login -o
/git-branch worktree migrate feature-ui --from main
/git-branch worktree migrate feature-ui --stash
/git-branch worktree list
/git-branch worktree remove feature-ui
/git-branch worktree prune
```

## Smart Defaults

1. **Path-derived branch name** — when no branch is specified, derive it from the path.
2. **IDE detection** — auto-detect VS Code / Cursor / WebStorm.
3. **Env files** — automatically copy `.gitignore`-matched `.env*` files.
4. **Absolute paths** — always resolve to absolute paths to avoid nesting issues.
5. **Branch protection** — verify a branch isn't already checked out elsewhere before reusing it.

## Notes

- Worktrees share one `.git` directory — cheap on disk relative to a full clone.
- `migrate` only moves uncommitted content; use `git cherry-pick` for committed work.
- Cross-platform: Windows, macOS, Linux.
