#!/usr/bin/env bash
# Accept a reviewer's "do you trust this folder?" dialog, and nothing else.
# Usage: trust-folder.sh <terminal name>      run it from the repository under review
# Exit 0: accepted. Exit 1: not accepted, the reason is on stderr; ask the user.
# The same file is in herdr-plan, herdr-build and herdr-review.
set -uo pipefail
no() { echo "trust-folder: $1" >&2; exit 1; }
[ $# = 1 ] || no "usage: trust-folder.sh <terminal name>"

info=$(hc get "$1" --json 2>/dev/null) || no "no terminal '$1'"
jq -e --arg me "${HC_TERMINAL_ID:-}" '$me != "" and .parent == $me and (.labels.owner == "herdr-review" or .labels.owner == "herdr-flow")' <<<"$info" >/dev/null 2>&1 ||
  no "this session did not start '$1' as a reviewer"

# Only the user's current repository or one of its worktrees.
common() { git -C "$1" rev-parse --path-format=absolute --git-common-dir 2>/dev/null; }
folder=$(jq -r '.cwd // empty' <<<"$info")
repo=$(common .) && [ -n "$folder" ] && [ "$(common "$folder")" = "$repo" ] || no "'$folder' is not part of the current repository"

# The question must be the last thing on the screen, with its yes already selected. Exact wording of agy and of
# Codex 0.180, read from live dialogs: a reworded one is refused, and so is every other question.
dialog() {
  hc read "$1" --lines 0 2>/dev/null | awk '
    /BEGIN_FINDINGS|END_FINDINGS/ { asked = 0 }
    /^[ \t]*Do you trust the contents of this project\?/ { asked = 1; chosen = ""; yes = "Yes, I trust this folder"; next }
    /^[ \t]*Trust this folder\? Codex can / { asked = 1; chosen = ""; yes = "1. Trust and continue"; next }
    asked && chosen == "" && /^[ \t]*(>|›|❯)/ { chosen = $0 }
    END { sub(/^[ \t]*(>|›|❯)[ \t]*/, "", chosen); sub(/[ \t]+$/, "", chosen); exit !(asked && chosen == yes) }'
}
dialog "$1" || no "no folder-trust question with Yes selected on the screen of '$1'"
# Trust also turns on the project's own Codex settings, whose MCP servers and hooks run outside the sandbox.
if hc read "$1" --lines 0 | grep -q 'Trust this folder? Codex can '; then
  for top in "$(git -C "$folder" rev-parse --show-toplevel)" "$(dirname "$repo")"; do
    [ ! -e "$top/.codex" ] || no "$top/.codex would take effect; read it, then ask the user"
  done
fi
hc keys "$1" enter >/dev/null || no "hc could not press enter in '$1'"
sleep "${TRUST_WAIT:-2}"
! dialog "$1" || no "the question is still open in '$1'"
echo "trusted $folder for $1"
