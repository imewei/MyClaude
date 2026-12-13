#!/usr/bin/env bash
# Resolve one Herdr agent handle per kind, scoped to a working directory.
#
# Why this is a script and not inline instructions: every three-brain-tui invocation
# needs the same selection, and it has three edge cases that are easy to get
# wrong when rewritten from memory — prefix-vs-equality on cwd, a null `name`
# on a user-started agent, and the caller's own pane appearing in the list.
# Getting any of them wrong sends a review to the wrong agent or deadlocks the
# session. Written once, checked once.
#
# Usage:   find-agents.sh [--cwd DIR] [--self PANE_ID] [kind ...]
#          (kinds default: codex omp)
# Input:   `herdr agent list` JSON on stdin (runs it itself only on a terminal).
# Output:  one TSV line per kind:  <kind>\t<count>\t<handle|->
#          count 0 -> start one;  1 -> use handle;  2+ -> ask the user which.
#          Exit 1: no usable input or no jq. That is not "count 0".
# Env:     PWD / HERDR_PANE_ID are the defaults for --cwd / --self.
#          Both are overridable by flag because bash resets PWD at startup,
#          so an exported PWD cannot reach this script — which also makes the
#          flags the only way to test the selection logic off a fixture.
set -euo pipefail

scope="$PWD"; self="${HERDR_PANE_ID:-}"
while [ $# -gt 0 ]; do
  case "$1" in
    --cwd)  scope="$2"; shift 2 ;;
    --self) self="$2";  shift 2 ;;
    *) break ;;
  esac
done
kinds=("$@"); [ ${#kinds[@]} -eq 0 ] && kinds=(codex omp)

command -v jq >/dev/null || { echo "find-agents: jq not found" >&2; exit 1; }
if [ -t 0 ]; then payload=$(herdr agent list); else payload=$(cat); fi
# Empty or error input must fail: reading it as "no agents" starts duplicates.
printf '%s' "$payload" | jq -es '.[0].result.agents | type == "array"' >/dev/null 2>&1 \
  || { echo "find-agents: no agent list on stdin; pipe 'herdr agent list' into this script" >&2; exit 1; }
# Either side may go through a symlinked home or scratch directory, so compare
# resolved paths. A path that does not exist here is compared as written. The
# time limit keeps another agent's stalled network mount from hanging discovery.
limit=env; command -v timeout >/dev/null && limit="timeout -s KILL 5"
resolve() {
  # $limit is split into words on purpose.
  $limit bash -c 'cd -- "$1" && pwd -P' _ "$1" 2>/dev/null || printf '%s' "${1%/}"
}
want=$(resolve "$scope")

for kind in "${kinds[@]}"; do
  # Match on `agent` (the kind). Compare cwd by equality: a prefix match would
  # adopt /repo-old when the scope is /repo. Prefer `name`, fall back to
  # pane_id: agent commands accept either, and a user-started agent often has
  # no name.
  rows=$(printf '%s' "$payload" | jq -r --arg kind "$kind" --arg self "$self" '
      .result.agents[]
      | select(.agent == $kind and .pane_id != $self)
      | [(.name // .pane_id), (.cwd // .foreground_cwd // "")]
      | @tsv')

  matches=()
  while IFS=$'\t' read -r handle dir; do
    # @tsv escapes backslashes, tabs and newlines; %b reverses exactly that.
    printf -v handle '%b' "$handle"; printf -v dir '%b' "$dir"
    dir=${dir%/}
    # `cd ""` succeeds and stays put, so an absent cwd must not be resolved.
    [ -n "$handle" ] && [ -n "$dir" ] || continue
    # Resolve only when the paths differ as written.
    if [ "$dir" = "${scope%/}" ] || [ "$dir" = "$want" ] || [ "$(resolve "$dir")" = "$want" ]; then
      matches+=("$handle")
    fi
  done <<<"$rows"

  case ${#matches[@]} in
    0) printf '%s\t0\t-\n' "$kind" ;;
    *) (IFS=,; printf '%s\t%s\t%s\n' "$kind" "${#matches[@]}" "${matches[*]}") ;;
  esac
done
