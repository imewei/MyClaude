#!/usr/bin/env bash
# Offline self-check of herdr-flow.sh + transport-herdr.sh: fake herdr, codex, agy, omp on PATH.
# No network, no models, no cluster. The fakes encode a reading of the Herdr TUI CLI reference (0.9.5);
# a pass here does not prove a live run. The state machine itself is covered by test-herdr-flow.sh in the GUI skills.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; FLOW="$HERE/herdr-flow.sh"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
export HERDR_FLOW_ROOT=$T/root HERDR_FLOW_CONFIG=$T/none HERDR_ENV=1 HERDR_PANE_ID=lead1 FAKE=$T/fake
unset HC_TERMINAL_ID HERDR_FLOW_DISABLE HERDR_FLOW_TRANSPORT HERDR_FLOW_ROUNDS HERDR_FLOW_FORGE HERDR_SOCKET_PATH
export GIT_CONFIG_GLOBAL=$T/gitconfig; git config --global user.email t@t; git config --global user.name t
pass=0; fail=0; rc=0
ok() { if eval "$2"; then pass=$((pass+1)); else echo "FAIL $1"; fail=$((fail+1)); fi; }
f() { bash "$FLOW" "$@" >"$T/out" 2>"$T/err"; rc=$?; }
state() { jq -r "$1" "$HERDR_FLOW_ROOT/$2/state.json"; }
an() { echo "hf-$2-$(printf '%s:%s' "$1" "${HERDR_PANE_ID:-}" | sha256sum | cut -c1-10)"; }   # agent name, as the transport derives it

mkdir -p "$T/bin" "$FAKE"
cat > "$T/bin/herdr" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$FAKE/herdr.args"
case "$1 $2" in
  "pane split") n=$(( $(cat "$FAKE/npane" 2>/dev/null || echo 0) + 1 )); echo $n > "$FAKE/npane"; printf '{"result":{"pane":{"pane_id":"p%s"}}}\n' "$n";;
  "agent start") name=$3; while [ $# -gt 0 ]; do [ "$1" = --pane ] && pane=$2; shift; done; echo "$pane" > "$FAKE/agent.$name"; echo '{"result":{"agent":{}}}';;
  "agent prompt") echo "$3 :: $4" >> "$FAKE/prompts"; echo '{"result":{"agent":{}}}';;
  "agent read") cat "$FAKE/screen.$3" 2>/dev/null;;
  "agent list") for a in "$FAKE"/agent.*; do [ -e "$a" ] && echo "${a##*/agent.}  $(cat "$a")"; done; exit 0;;
  "agent get") [ -f "$FAKE/agent.$3" ] || exit 1; printf '{"result":{"agent":{"name":"%s","pane_id":"%s"}}}\n' "$3" "$(cat "$FAKE/agent.$3")";;
  "pane close") for a in "$FAKE"/agent.*; do [ -e "$a" ] && [ "$(cat "$a")" = "$3" ] && rm -f "$a"; done; exit 0;;
esac
EOF
cat > "$T/bin/agy" <<'EOF'
#!/usr/bin/env bash
[ "$1" = usage ] && { printf 'Gemini Models\tWeekly Limit Remaining\t92%%\tx\n'; exit 0; }
EOF
cat > "$T/bin/codex" <<'EOF'
#!/usr/bin/env bash
[ "$1 $2" = "features list" ] && printf 'hooks stable true\napps stable true\nplugins stable true\n'
[ "$1 $2" = "mcp list" ] && echo '[{"name":"gh"}]'
exit 0
EOF
cat > "$T/bin/omp" <<'EOF'
#!/usr/bin/env bash
[ "$1" = --help ] && printf '  --tools=<v>\n  --only-mcp=<v>\n  --add-dir=<v>\n'
exit 0
EOF
chmod +x "$T/bin/"*; export PATH="$T/bin:/usr/bin:/bin"

git init -q --bare -b main "$T/origin.git"; git clone -q "$T/origin.git" "$T/repo" 2>/dev/null
(cd "$T/repo" && echo hi > README && git add . && git commit -qm init && git push -q origin main && git remote set-head origin --auto >/dev/null)
reply() { printf "echoed prompt: exactly 'VERDICT: READY' if\nBEGIN_FINDINGS_%s\n[major] a.py:1 — bug — pytest — fix\n  • VERDICT: %s  \nEND_FINDINGS_%s\n" "$3" "${4:-READY}" "$3" > "$FAKE/screen.$(an "$1" "$2")"; }
commit() { (cd "$1" && mkdir -p "$(dirname "$2")" && echo "$3" > "$2" && git add "$2" && git commit -qm "$4"); }
REC=$T/repo/.git/herdr-flow-panes

# --- runtime gate -------------------------------------------------------------------------------------------
f init p --mode plan --reviewers codex,agy,omp "$T/repo"; R=$HERDR_FLOW_ROOT/p; f worktree p; W=$T/repo/.claude/worktrees/plan-p
ok "the run records its lead pane for the Stop hook" '[ "$(state .owner p)" = lead1 ]'
commit "$W" docs/superpowers/specs/x-design.md "spec" "docs: spec"; commit "$W" docs/superpowers/plans/x.md "plan" "docs: plan"
f round p plan; ok "the TUI transport is picked up beside the engine" '[ $rc = 0 ] && [ "$(cat $T/out)" = "codex + agy + omp" ]'
HC_TERMINAL_ID=t1 f dispatch p; ok "refuses when HC_TERMINAL_ID is set (that is the GUI)" '[ $rc = 1 ] && grep -q "not inside Herdr TUI" $T/err && [ ! -e $FAKE/herdr.args ]'
HERDR_ENV= f dispatch p; ok "refuses outside Herdr TUI" '[ $rc = 1 ]'
HERDR_FLOW_ROOT="$T/root with space" f init sp --mode plan "$T/repo"; HERDR_FLOW_ROOT="$T/root with space" f worktree sp
(cd "$T/repo/.claude/worktrees/plan-sp" && mkdir -p docs/superpowers && echo s > docs/superpowers/s.md && git add . && git commit -qm d)
HERDR_FLOW_ROOT="$T/root with space" f round sp plan; HERDR_FLOW_ROOT="$T/root with space" f dispatch sp
ok "a path with a space is refused before any pane is started" '[ $rc = 1 ] && grep -q "contains a space or quote" $T/err && [ ! -e $FAKE/npane ]'

# --- dispatch: panes, restricted agents, prompts ------------------------------------------------------------
f dispatch p
ok "three panes are split with the worktree as cwd, alternating right and down" '[ $rc = 0 ] && [ "$(grep -c "^pane split --current" $FAKE/herdr.args)" = 3 ] && [ "$(grep "^pane split" $FAKE/herdr.args | sed "s/.*--direction \([a-z]*\).*/\1/" | tr "\n" " ")" = "right down right " ] && ! grep "^pane split" $FAKE/herdr.args | grep -qv -- "--cwd $W --no-focus"'
ok "agents start slowest first, with the right kind and pane" '[ "$(grep "^agent start" $FAKE/herdr.args | sed "s/.*--kind \([a-z]*\) .*/\1/" | tr "\n" " ")" = "omp agy codex " ]'
ok "codex: read-only, no daemon, only the features this version has, MCP off" 'grep "^agent start.*--kind codex" $FAKE/herdr.args | grep -q -- "-- --no-daemon --sandbox read-only --ask-for-approval never --no-alt-screen -c web_search=disabled --disable hooks --disable apps --disable plugins -c mcp_servers.gh.enabled=false" && ! grep "^agent start.*--kind codex" $FAKE/herdr.args | grep -q browser_use'
ok "agy: deny rules come from a settings file, so no quotes follow --" 'grep "^agent start.*--kind agy" $FAKE/herdr.args | grep -q -- "--settings $R/agy-settings.json" && grep -q "write_file" $R/agy-settings.json && ! grep "^agent start.*--kind agy" $FAKE/herdr.args | grep -q "[\"{]"'
ok "omp: read-only tools, and only the flags this version has" 'grep "^agent start.*--kind omp" $FAKE/herdr.args | grep -q -- "-- --tools=read,grep,glob --only-mcp=herdr-flow-none --add-dir $R" && ! grep "^agent start.*--kind omp" $FAKE/herdr.args | grep -q -- "--no-lsp" && grep -q "not an omp flag here: --no-lsp" $T/err'
ok "omp has no --model by default" '! grep "^agent start.*--kind omp" $FAKE/herdr.args | grep -q -- "--model"'
ok "each reviewer is prompted with its prompt file" '[ "$(wc -l < $FAKE/prompts)" = 3 ] && grep -q "$(an p codex) :: Read $R/prompt-planr1-codex.md and follow it." $FAKE/prompts'
ok "dispatch prints a wait command per reviewer" '[ "$(grep -c "herdr agent wait" $T/out)" = 3 ]'
ok "our three panes are recorded in the git directory" '[ "$(grep -c "^$(hostname)	-	lead1	" $REC)" = 3 ]'

# --- collect: only a pane this session recorded --------------------------------------------------------------
printf 'BEGIN_FINDINGS_planr1\n[major] half a rev' > "$FAKE/screen.$(an p codex)"
f collect p codex; ok "an interrupted reply is incomplete (exit 1)" '[ $rc = 1 ]'
reply p codex planr1; f collect p codex
ok "collect reads the pane and takes the exact verdict line" '[ $rc = 0 ] && [ "$(state .verdicts.codex p)" = READY ] && grep -q "a.py:1" $R/planr1-codex.md && ! grep -q "echoed prompt" $R/planr1-codex.md'
reply p agy planr1 NOT_READY; reply p omp planr1; f collect p agy; f collect p omp
awk -F'\t' -v n="$(an p omp)" '$6 != n' "$REC" > "$T/rec.tmp" && cp "$REC" "$T/rec.bak" && cp "$T/rec.tmp" "$REC"
f collect p omp; ok "a reply from an agent with no record of ours is not collected" '[ $rc = 1 ] && grep -q "not dispatched for this run" $T/err'
cp "$T/rec.bak" "$REC"

# --- failover and clean close only our own panes ---------------------------------------------------------------
f failover p omp QUOTA_EXHAUSTED "quota message on screen"
ok "failover closes the dropped reviewer's pane and forgets it, leaving the others" '[ $rc = 0 ] && [ ! -e $FAKE/agent.$(an p omp) ] && [ -e $FAKE/agent.$(an p codex) ] && [ -e $FAKE/agent.$(an p agy) ] && [ "$(grep -c "^$(hostname)" $REC)" = 2 ] && grep -q "^pane close p1$" $FAKE/herdr.args'
printf '%s\t%s\t%s\t%s\t%s\t%s\n' other-host - lead9 p77 codex "hf-codex-someoneelse" >> "$REC"
printf '%s\t-\tlead1\tp55\tomp\t%s\n' "$(hostname)" "$(an p omp)" >> "$REC"
echo p88 > "$FAKE/agent.hf-agy-notmine"
f rule p blocking "x"; f clean p
ok "a recorded pane whose agent is gone is forgotten, never closed" '[ $rc = 0 ] && ! grep -q "^pane close p55$" $FAKE/herdr.args && ! grep -q "$(an p omp)" $REC'
ok "clean closes our remaining panes and keeps another lead session's record" '[ ! -e $FAKE/agent.$(an p codex) ] && [ ! -e $FAKE/agent.$(an p agy) ] && grep -q "hf-codex-someoneelse" $REC && [ -e $FAKE/agent.hf-agy-notmine ]'
ok "clean removes the worktree and keeps the branch" '[ ! -d $W ] && git -C $T/repo rev-parse -q --verify plan/p >/dev/null'

# --- an unrecorded agent with our name is never touched ----------------------------------------------------------
echo p99 > "$FAKE/agent.$(an p2 codex)"
f init p2 --mode plan "$T/repo"; f worktree p2; W2=$T/repo/.claude/worktrees/plan-p2
commit "$W2" docs/superpowers/plans/y.md "plan" "docs: plan"; f round p2 plan; f dispatch p2
ok "an agent named like ours but not recorded stops the dispatch and stays open" '[ $rc = 1 ] && grep -q "did not start it" $T/err && [ -e $FAKE/agent.$(an p2 codex) ]'

# --- build mode over the same transport -----------------------------------------------------------------------------
rm -f "$FAKE/agent.$(an p2 codex)"; f clean p2
echo "# plan" > "$T/plan.md"; f init b --mode build --plan "$T/plan.md" --reviewers codex,agy "$T/repo"; f worktree b; Wb=$T/repo/.claude/worktrees/build-b
commit "$Wb" a.py "x" "feat: a"; f round b task "T1"; f dispatch b
ok "build mode: task round starts both reviewers over herdr" '[ $rc = 0 ] && [ -e $FAKE/agent.$(an b codex) ] && [ -e $FAKE/agent.$(an b agy) ] && grep -q "ONE task only" $R/../b/prompt-task1r1-codex.md'
reply b codex task1r1; reply b agy task1r1; f collect b codex; f collect b agy; f rule b clean
ok "build mode: a clean ruling signs the task off" '[ $rc = 0 ] && [ "$(state .task_n b)" = 2 ]'
f clean b; ok "build mode: clean closes both panes" '[ $rc = 0 ] && [ -z "$(ls $FAKE | grep "^agent\.hf-.*" | grep -v "notmine")" ]'

# --- optional omp model pin -----------------------------------------------------------------------------------------
f init pm --mode plan --reviewers omp "$T/repo"; f worktree pm; Wm=$T/repo/.claude/worktrees/plan-pm
commit "$Wm" docs/superpowers/plans/m.md "plan" "docs: plan"; f round pm plan
HERDR_FLOW_OMP_MODEL="bad model" f dispatch pm
ok "a model name with a space is refused before any pane is started" '[ $rc = 1 ] && grep -q "HERDR_FLOW_OMP_MODEL contains a space or quote" $T/err'
HERDR_FLOW_OMP_MODEL=gemini-4-hydrogen f dispatch pm
ok "HERDR_FLOW_OMP_MODEL adds --model to omp" '[ $rc = 0 ] && grep "^agent start.*--kind omp" $FAKE/herdr.args | tail -1 | grep -q -- "--add-dir.*--model=gemini-4-hydrogen\|--model=gemini-4-hydrogen"'
f clean pm

# --- the engine is the same file in every skill that carries it -----------------------------------------------------------
for sib in herdr-build herdr-plan herdr-tui-plan herdr-tui-build; do d="$HERE/../../$sib/scripts"
  [ -f "$d/herdr-flow.sh" ] && ok "$sib carries the identical engine" 'cmp -s $HERE/herdr-flow.sh $d/herdr-flow.sh'
done
[ -f "$HERE/../../herdr-tui-plan/scripts/transport-herdr.sh" ] && ok "herdr-tui-plan carries the identical TUI transport and test" 'cmp -s $HERE/transport-herdr.sh $HERE/../../herdr-tui-plan/scripts/transport-herdr.sh && cmp -s $HERE/test-transport-herdr.sh $HERE/../../herdr-tui-plan/scripts/test-transport-herdr.sh'

echo "$pass passed, $fail failed"; [ "$fail" = 0 ]
