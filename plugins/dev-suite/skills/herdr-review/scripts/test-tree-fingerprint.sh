#!/usr/bin/env bash
# Self-check for tree-fingerprint.sh in a throwaway repository.
set -uo pipefail
script="$(cd "$(dirname "$0")" && pwd)/tree-fingerprint.sh"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
cd "$tmp" && git init -q . || exit 1
printf '*.log\n.env\n' > .gitignore; echo a > tracked
git add -A && git -c user.email=t@t -c user.name=t -c commit.gpgsign=false commit -qm init || exit 1
mkdir newdir; echo 1 > newdir/one; echo 1 > notes; echo 1 > .env

pass=0; fail=0
detects() { # name command
  before=$(bash "$script"); sh -c "$2"
  if [ "$before" != "$(bash "$script")" ]; then pass=$((pass+1)); printf 'ok   %s\n' "$1"
  else fail=$((fail+1)); printf 'FAIL %s\n' "$1"; fi
}

before=$(bash "$script")
if [ "$before" = "$(bash "$script")" ]; then pass=$((pass+1)); echo "ok   stable when nothing changes"
else fail=$((fail+1)); echo "FAIL stable when nothing changes"; fi

detects "edit to an untracked file"          'echo 2 >> notes'
detects "new file in an untracked directory" 'echo 2 > newdir/two'
detects "edit to an ignored file"            'echo 2 >> .env'
detects "new ignored file"                   'echo 2 > run.log'
detects "edit to a tracked file"             'echo 2 >> tracked'
detects "second edit to a modified file"     'echo 3 >> tracked'
detects "new branch"                         'git branch side'
detects "new worktree"                       'git worktree add -q --detach "$PWD/.git/wt"'
mkdir -p .claude/worktrees/rev .run; echo 0 > .claude/worktrees/rev/seed; echo 0 > .run/seed
before=$(bash "$script"); echo 1 > .claude/worktrees/rev/x
if [ "$before" = "$(bash "$script")" ]; then pass=$((pass+1)); echo "ok   skips files under .claude/worktrees"
else fail=$((fail+1)); echo "FAIL skips files under .claude/worktrees"; fi
before=$(bash "$script" ':(exclude).run'); echo 1 > .run/x
if [ "$before" = "$(bash "$script" ':(exclude).run')" ]; then pass=$((pass+1)); echo "ok   skips an extra pathspec"
else fail=$((fail+1)); echo "FAIL skips an extra pathspec"; fi
detects "a file the extra pathspec does not cover" 'echo 2 >> .run/x'
# Flag the file before the first snapshot, so only the content changes between the two.
git update-index --assume-unchanged tracked
detects "edit to an assume-unchanged file"   'echo 5 >> tracked'
mv tracked .git/kept
if bash "$script" >/dev/null 2>&1; then pass=$((pass+1)); echo "ok   a missing flagged file does not stop it"
else fail=$((fail+1)); echo "FAIL a missing flagged file does not stop it"; fi
mv .git/kept tracked; git update-index --no-assume-unchanged tracked
git update-index --skip-worktree tracked
detects "edit to a skip-worktree file"       'echo 6 >> tracked'
git update-index --no-skip-worktree tracked

mkdir "$tmp/.git/stub"; printf '#!/bin/sh\nexit 1\n' > "$tmp/.git/stub/stat"; chmod +x "$tmp/.git/stub/stat"
out=$(PATH="$tmp/.git/stub:$PATH" bash "$script" 2>/dev/null); code=$?
if [ "$code" -ne 0 ] && [ -z "$out" ]; then pass=$((pass+1)); echo "ok   fails loudly without a usable stat"
else fail=$((fail+1)); echo "FAIL fails loudly without a usable stat"; fi

# macOS branch: a stat that rejects -c and answers -f. Only the selection is tested, not BSD formats.
real=$(command -v stat)
printf '#!/bin/sh\n[ "$1" = -c ] && exit 1\nshift 2\n[ "$1" = -- ] && shift\nexec %s -c "%%s %%y %%z %%n" -- "$@"\n' "$real" > "$tmp/.git/stub/stat"
before=$(PATH="$tmp/.git/stub:$PATH" bash "$script"); code=$?; echo 4 >> notes
after=$(PATH="$tmp/.git/stub:$PATH" bash "$script")
if [ "$code" -eq 0 ] && [ "$before" != "$after" ]; then pass=$((pass+1)); echo "ok   uses the BSD branch when stat -c fails"
else fail=$((fail+1)); echo "FAIL uses the BSD branch when stat -c fails"; fi

printf '\n%d passed, %d failed\n' "$pass" "$fail"; [ "$fail" -eq 0 ]
