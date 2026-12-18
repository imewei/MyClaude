#!/usr/bin/env bash
# Print a fingerprint of the worktree. Run before dispatching the auditors and
# again after they settle: any difference means something was written.
# Review worktrees live in .claude/worktrees and are skipped here: `git worktree list`
# below still reports them, and each is fingerprinted by running this script inside it.
# Extra arguments are git pathspecs to skip too (e.g. ':(exclude).run' for a run folder).
# Not covered: the rest of .git, nested repositories, anything outside the worktree.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
# Fail before printing anything: two equally incomplete snapshots would compare equal.
stat -c %s . >/dev/null 2>&1 || { echo "tree-fingerprint: GNU stat is required" >&2; exit 1; }

git rev-parse HEAD
# Branches and worktrees live in .git, which the file checks below never see.
git for-each-ref
git worktree list --porcelain
git --no-optional-locks status --porcelain
git diff HEAD | git hash-object --stdin
git diff --cached | git hash-object --stdin
# Untracked and ignored files by size, mtime and ctime, not content.
# shortcut: one stat per file; if ignored data makes this slow on a parallel
# filesystem, prune those directories here and say so in the report.
git ls-files -z --others -- . ':(exclude).claude/worktrees' "$@" | xargs -0 -r stat -c '%s %y %z %n' --
# Tracked files flagged assume-unchanged or skip-worktree: git status and diff skip them.
git ls-files -v -z | tr '\0' '\n' | sed -n 's/^[a-zS] //p' |
  while IFS= read -r f; do if [ -e "$f" ] || [ -L "$f" ]; then stat -c '%s %y %z %n' -- "$f"; fi; done
