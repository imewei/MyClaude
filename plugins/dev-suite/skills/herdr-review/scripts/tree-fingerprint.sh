#!/usr/bin/env bash
# Print a fingerprint of the worktree. Run before dispatching the auditors and
# again after they settle: any difference means something was written.
# Review worktrees live in .claude/worktrees and are skipped here: `git worktree list`
# below still reports them, and each is fingerprinted by running this script inside it.
# Extra arguments are git pathspecs to skip too (e.g. ':(exclude).run' for a run folder).
# Not covered: the rest of .git, nested repositories, anything outside the worktree.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
# GNU first: on GNU systems `stat -f` also succeeds but means something else.
# Fail before printing anything: two equally incomplete snapshots would compare equal.
if stat -c %s . >/dev/null 2>&1; then fmt=(-c '%s %y %z %n')   # Linux
elif stat -f %z . >/dev/null 2>&1; then fmt=(-f '%z %Fm %Fc %N') # macOS
else echo "tree-fingerprint: no usable stat" >&2; exit 1; fi

git rev-parse HEAD
# Branches and worktrees live in .git, which the file checks below never see.
git for-each-ref
git worktree list --porcelain
git --no-optional-locks status --porcelain
git diff HEAD | git hash-object --stdin
git diff --cached | git hash-object --stdin
# Untracked and ignored files by size, mtime and ctime, not content.
# shortcut: one stat per file; if ignored data makes this slow, prune those
# directories here and say so in the report.
git ls-files -z --others -- . ':(exclude).claude/worktrees' "$@" | xargs -0 -r stat "${fmt[@]}" --
# Tracked files flagged assume-unchanged or skip-worktree: git status and diff skip them.
git ls-files -v -z | tr '\0' '\n' | sed -n 's/^[a-zS] //p' |
  while IFS= read -r f; do if [ -e "$f" ] || [ -L "$f" ]; then stat "${fmt[@]}" -- "$f"; fi; done
