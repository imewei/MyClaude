#!/usr/bin/env bash
# Self-check for find-agents.sh. Runs without Herdr — feeds fixture JSON.
set -uo pipefail
cd "$(dirname "$0")"
pass=0; fail=0
check() { # name expected actual
  if [ "$2" = "$3" ]; then pass=$((pass+1)); printf 'ok   %s\n' "$1"
  else fail=$((fail+1)); printf 'FAIL %s\n       want: %s\n       got:  %s\n' "$1" "$2" "$3"; fi
}
F='{"result":{"agents":[
 {"agent":"claude","name":null,"pane_id":"w1:p1","cwd":"/repo"},
 {"agent":"codex","name":"cdx-main","pane_id":"w1:p2","cwd":"/repo"},
 {"agent":"codex","name":null,"pane_id":"w1:p3","cwd":"/repo-old"},
 {"agent":"omp","name":null,"pane_id":"w1:p4","foreground_cwd":"/repo/"},
 {"agent":"claude","name":"other","pane_id":"w1:p5","cwd":"/repo"}]}}'

run() { printf '%s' "$F" | ./find-agents.sh --cwd "$1" --self "$2" "$3"; }

check "excludes caller's own pane"      "claude	1	other"    "$(run /repo w1:p1 claude)"
check "cwd is equality, not prefix"     "codex	1	cdx-main" "$(run /repo w1:p1 codex)"
check "null name falls back to pane_id" "omp	1	w1:p4"    "$(run /repo w1:p1 omp)"
check "trailing slash normalized"       "omp	1	w1:p4"    "$(run /repo/ w1:p1 omp)"
check "no match in other dir -> 0"      "codex	0	-"        "$(run /elsewhere w1:p1 codex)"
check "kind absent entirely -> 0"       "omp	0	-"        "$(run /repo-old w1:p1 omp)"
# without self-exclusion both claude panes match -> must report 2 and refuse to pick
check "multi-match reports all"         "claude	2	w1:p1,other" "$(run /repo '' claude)"
check "empty agent list -> 0"           "codex	0	-" "$(printf '{"result":{"agents":[]}}' | ./find-agents.sh --cwd /repo --self x codex)"

check "default kinds are the two auditors" "codex	1	cdx-main
omp	1	w1:p4" "$(printf '%s' "$F" | ./find-agents.sh --cwd /repo --self w1:p1)"

# Failures must not look like "0 agents", or the caller starts duplicates.
printf '' | ./find-agents.sh --cwd /repo >/dev/null 2>&1
check "empty stdin is an error"         "1" "$?"
printf '{"error":{"code":"x"}}' | ./find-agents.sh --cwd /repo >/dev/null 2>&1
check "error payload is an error"       "1" "$?"

tmp=$(mktemp -d); mkdir "$tmp/real"; ln -s "$tmp/real" "$tmp/link"
real=$(cd "$tmp/real" && pwd -P)
check "symlinked cwd matches resolved"  "omp	1	w1:p9" "$(printf '{"result":{"agents":[{"agent":"omp","pane_id":"w1:p9","cwd":"%s"}]}}' "$real" | ./find-agents.sh --cwd "$tmp/link" --self x omp)"
check "symlink on herdr's side matches"  "omp	1	w1:p9" "$(printf '{"result":{"agents":[{"agent":"omp","pane_id":"w1:p9","cwd":"%s/link"}]}}' "$tmp" | ./find-agents.sh --cwd "$real" --self x omp)"
check "absent cwd never matches"         "omp	0	-" "$(printf '{"result":{"agents":[{"agent":"omp","pane_id":"w1:p9"}]}}' | ./find-agents.sh --cwd "$PWD" --self x omp)"
check "backslash in the path matches"    "omp	1	w1:p9" "$(printf '%s' '{"result":{"agents":[{"agent":"omp","pane_id":"w1:p9","cwd":"/nonexist/a\\b"}]}}' | ./find-agents.sh --cwd '/nonexist/a\b' --self x omp)"
rm -r "$tmp"

printf '\n%d passed, %d failed\n' "$pass" "$fail"; [ "$fail" -eq 0 ]
