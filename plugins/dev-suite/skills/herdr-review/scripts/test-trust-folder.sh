#!/usr/bin/env bash
# Self-check for trust-folder.sh, with a fake hc. No Herdr needed.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd)/trust-folder.sh
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir "$T/bin" "$T/other"; git init -q "$T/repo"; git init -q "$T/other"; mkdir "$T/repo/sub"
cat > "$T/bin/hc" <<'E'
#!/usr/bin/env bash
case $1 in
  get) cat "$FAKE/info";;
  read) cat "$FAKE/screen";;
  keys) echo "$3" >> "$FAKE/keys"; [ -e "$FAKE/stuck" ] || echo "working" > "$FAKE/screen";;
esac
E
chmod +x "$T/bin/hc"; export PATH="$T/bin:$PATH" FAKE=$T HC_TERMINAL_ID=t2 TRUST_WAIT=0
fails=0
check() { # name, want (0 accepted, 1 refused), parent, owner, cwd, screen
  rm -f "$T/keys"
  jq -n --arg p "$3" --arg o "$4" --arg c "$5" '{parent: $p, labels: {owner: $o}, cwd: $c}' > "$T/info"; printf '%b\n' "$6" > "$T/screen"
  (cd "$T/repo" && bash "$S" hr-agy-t2 >/dev/null 2>&1); local got=$? pressed=0
  [ -e "$T/keys" ] && pressed=1
  if [ $got = "$2" ] && { [ -e "$T/stuck" ] || [ $pressed = $((1 - $2)) ]; }; then echo "ok   $1"; else echo "FAIL $1 (exit $got, pressed $pressed)"; fails=1; fi
}
AGY='Do you trust the contents of this project?\n\nAntigravity CLI requires permission to read, edit, and execute files here.\n\n> Yes, I trust this folder\n  No, exit\n\n  up/down navigate'
CODEX='  Folder access\n  /x\n\n  Trust this folder? Codex can read, edit, and run files here, subject to your permission settings.\n  Your trust decision will be saved.\n\n› 1. Trust and continue\n  2. Back to Agent Command Center\n\n  enter continue · esc back · ^c quit'
check "agy dialog" 0 t2 herdr-review "$T/repo" "$AGY"
check "codex dialog, herdr-flow, subfolder" 0 t2 herdr-flow "$T/repo/sub" "$CODEX"
check "terminal of another session" 1 t9 herdr-review "$T/repo" "$AGY"
check "terminal without the skill's label" 1 t2 someone "$T/repo" "$AGY"
check "folder of another repository" 1 t2 herdr-review "$T/other" "$AGY"
check "No is selected" 1 t2 herdr-review "$T/repo" "${AGY/> Yes, I trust this folder\\n  No, exit/  Yes, I trust this folder\\n> No, exit}"
check "tool permission question" 1 t2 herdr-review "$T/repo" 'Allow this command?\n  rm -rf build\n> Yes, continue\n  No'
check "question only quoted in a finished reply" 1 t2 herdr-review "$T/repo" "$AGY\nEND_FINDINGS_1\n> "
check "login question" 1 t2 herdr-review "$T/repo" 'Sign in required\n> Yes, continue'
check "full-access warning" 1 t2 herdr-review "$T/repo" 'Codex can edit any file on your computer.\n› 1. Yes, continue anyway'
check "codex dialog with another choice selected" 1 t2 herdr-review "$T/repo" "${CODEX/› 1. Trust and continue\\n  2. Back/  1. Trust and continue\\n› 2. Back}"
mkdir "$T/repo/.codex"; check "repository with its own Codex settings" 1 t2 herdr-review "$T/repo" "$CODEX"; rmdir "$T/repo/.codex"
touch "$T/stuck"; check "dialog stays open" 1 t2 herdr-review "$T/repo" "$AGY"
exit $fails
