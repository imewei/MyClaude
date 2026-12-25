#!/usr/bin/env bash
# Offline self-check of herdr-flow.sh + transport-hc.sh: fake hc, gh, glab, codex, agy and omp on PATH.
# No network, no models. The fakes encode a reading of those CLIs; a pass here does not prove a live run.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; FLOW="$HERE/herdr-flow.sh"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
export HERDR_FLOW_ROOT=$T/root HERDR_FLOW_CONFIG=$T/none HC_TERMINAL_ID=t9 FAKE=$T/fake
unset HERDR_ENV HERDR_FLOW_DISABLE HERDR_FLOW_FAMILY_OMP HERDR_FLOW_ROUNDS HERDR_FLOW_FORGE
export GIT_CONFIG_GLOBAL=$T/gitconfig; git config --global user.email t@t; git config --global user.name t
pass=0; fail=0; rc=0
ok() { if eval "$2"; then pass=$((pass+1)); else echo "FAIL $1"; fail=$((fail+1)); fi; }
f() { bash "$FLOW" "$@" >"$T/out" 2>"$T/err"; rc=$?; }
state() { jq -r "$1" "$HERDR_FLOW_ROOT/$2/state.json"; }

mkdir -p "$T/bin" "$FAKE"
cat > "$T/bin/hc" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$FAKE/hc.args"
case "$1" in
  get) [ -f "$FAKE/term.$2" ] || exit 3; cat "$FAKE/term.$2";;
  run) while [ $# -gt 0 ]; do [ "$1" = --name ] && name=$2; case "$1 ${2:-}" in "--label run="*) run=${2#run=};; esac; shift; done
       printf '{"address":"%s","parent":"%s","labels":{"owner":"herdr-flow","run":"%s"}}' "$name" "$HC_TERMINAL_ID" "$run" > "$FAKE/term.$name";;
  kill|rm) [ -n "${STUCK:-}" ] || rm -f "$FAKE/term.$2";;
  read) cat "$FAKE/screen.$2" 2>/dev/null;;
esac
EOF
cat > "$T/bin/agy" <<'EOF'
#!/usr/bin/env bash
[ "$1" = usage ] && { printf 'Gemini Models\tWeekly Limit Remaining\t%s%%\tx\nGemini Models\tFive Hour Limit Remaining\t90%%\tx\n' "$(cat "$FAKE/agy.pct")"; exit 0; }
EOF
printf '#!/usr/bin/env bash\n[ "$1 $2" = "mcp list" ] && echo "[{\\"name\\":\\"gh\\"},{\\"name\\":\\"codex_app\\"},{\\"name\\":\\"off\\",\\"enabled\\":false}]"\n' > "$T/bin/codex"
mkdir -p "$T/codex"; printf '[mcp_servers.gh]\ncommand = "gh"\n[mcp_servers.off]\ncommand = "off"\n' > "$T/codex/config.toml"; export CODEX_HOME=$T/codex
printf '#!/usr/bin/env bash\n' > "$T/bin/omp"
cat > "$T/bin/gh" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$FAKE/gh.args"
case "$1 $2" in "pr create") echo "https://example.test/pull/7";; "pr view") echo "https://example.test/pull/7";; esac
EOF
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$*" >> "$FAKE/glab.args"\n[ "$1 $2" = "mr create" ] && echo "https://gitlab.test/x/-/merge_requests/3"\nexit 0\n' > "$T/bin/glab"
chmod +x "$T/bin/"*; export PATH="$T/bin:/usr/bin:/bin"
echo 92 > "$FAKE/agy.pct"

git init -q --bare -b main "$T/origin.git"; git clone -q "$T/origin.git" "$T/repo" 2>/dev/null
(cd "$T/repo" && echo hi > README && git add . && git commit -qm init && git push -q origin main && git remote set-head origin --auto >/dev/null)
reply() { printf "echoed prompt: exactly 'VERDICT: READY' if\nBEGIN_FINDINGS_%s\n[major] a.py:1 — bug — pytest — fix\nI would say VERDICT: READY once fixed.\n  • VERDICT: %s  \nEND_FINDINGS_%s\n" "$2" "${3:-READY}" "$2" > "$FAKE/screen.hf-$1-t9"; }
all_reply() { local b; for b in "${@:3}"; do reply "$b" "$1" "$2"; f collect "$SL" "$b"; done; }
commit() { (cd "$1" && mkdir -p "$(dirname "$2")" && echo "$3" > "$2" && git add "$2" && git commit -qm "$4"); }

# --- init validation ---------------------------------------------------------------------------
f init x; ok "init needs --mode" '[ $rc = 1 ] && grep -q -- "--mode" $T/err'
f init x --mode plan --reviewers codex,hermes "$T/repo"; ok "an unsupported reviewer stops with a clear message" '[ $rc = 1 ] && grep -q "hermes. is not supported yet" $T/err && [ ! -e $HERDR_FLOW_ROOT/x ]'
f init x --mode build "$T/repo"; ok "build mode needs a plan to implement" '[ $rc = 1 ] && grep -q -- "--plan" $T/err'
f init x --mode plan --reviewers "" "$T/repo"; ok "an empty roster is refused" '[ $rc = 1 ]'

# --- plan mode: three reviewers, same prompt for all, docs-only PR -----------------------------------
SL=p; R=$HERDR_FLOW_ROOT/p
f init p --mode plan --reviewers codex,agy,omp --request /dev/null "$T/repo"
ok "init prints the run folder" '[ $rc = 0 ] && [ "$(cat $T/out)" = "$R" ]'
ok "the roster is stored as given" '[ "$(state ".roster|join(\",\")" p)" = codex,agy,omp ]'
f init p --mode plan "$T/repo"; ok "init refuses an existing run" '[ $rc = 1 ]'
f round p plan; ok "round needs the worktree" '[ $rc = 1 ]'
f round p task; ok "a plan run takes only plan rounds" '[ $rc = 1 ]'
f worktree p; W=$T/repo/.claude/worktrees/plan-p
ok "plan worktree is plan/p inside the repository" '[ $rc = 0 ] && [ "$(git -C $W rev-parse --abbrev-ref HEAD)" = plan/p ] && [ "$(state .base p)" = origin/main ]'
f round p plan; ok "round needs committed docs" '[ $rc = 1 ] && grep -q "no new commits" $T/err'
commit "$W" docs/superpowers/specs/2026-01-01-x-design.md "SECRET-SPEC-TEXT" "docs: spec"
commit "$W" docs/superpowers/plans/2026-01-01-x.md "plan" "docs: plan"
commit "$W" src/leak.py "print(1)" "feat: not a document"
f round p plan
ok "round picks the whole roster" '[ $rc = 0 ] && [ "$(cat $T/out)" = "codex + agy + omp" ]'
ok "the diff holds the docs only" 'grep -q specs/2026 $R/diff.patch && ! grep -q leak.py $R/diff.patch'
f dispatch p
ok "three reviewers start as labelled bg children, slowest first" '[ $rc = 0 ] && [ "$(grep -c "^run --bg --name hf-.*--label owner=herdr-flow --label run=p" $FAKE/hc.args)" = 3 ] && [ "$(grep "^run --bg" $FAKE/hc.args | sed "s/.*--name hf-\([a-z]*\)-.*/\1/" | tr "\n" " ")" = "omp agy codex " ]'
ok "dispatch prints a background wait per reviewer, capped under the hook's 20-minute WAIT window" '[ "$(grep -c "hc wait .*--timeout 900.*run_in_background" $T/out)" = 3 ]'
ok "codex is read-only, no daemon, MCP off" 'grep "name hf-codex-t9" $FAKE/hc.args | grep -q -- "--no-daemon --sandbox read-only --ask-for-approval never.*mcp_servers.gh.enabled=false"'
ok "codex skips MCP servers that are disabled or not in config.toml (bundled app servers)" '! grep "name hf-codex-t9" $FAKE/hc.args | grep -q -e "mcp_servers.codex_app" -e "mcp_servers.off"'
ok "agy has deny rules and a pinned model; omp has read-only tools" 'grep "name hf-agy-t9" $FAKE/hc.args | grep "write_file" | grep -q -- "agy --model gemini-" && grep "name hf-omp-t9" $FAKE/hc.args | grep -q -- "--tools=read,grep,glob"'
ok "omp has no --model by default, so it keeps its own default" '! grep "name hf-omp-t9" $FAKE/hc.args | grep -q -- "--model"'
ok "no lens split: every reviewer gets the identical prompt" 'cmp -s $R/prompt-planr1-codex.md $R/prompt-planr1-agy.md && cmp -s $R/prompt-planr1-agy.md $R/prompt-planr1-omp.md && grep -q "review the whole target on your own" $R/prompt-planr1-omp.md'
ok "reviewers get paths, not the spec text" 'grep -q "$W" $R/prompt-planr1-codex.md && ! grep -rq SECRET-SPEC-TEXT $FAKE/hc.args'
ok "the prompt never spells the literal marker" '! grep -q "BEGIN_FINDINGS_" $R/prompt-planr1-codex.md'
printf 'BEGIN_FINDINGS_planr1\n[major] half a rev' > "$FAKE/screen.hf-codex-t9"
f collect p codex; ok "an interrupted reply is incomplete (exit 1)" '[ $rc = 1 ] && [ ! -e $R/planr1-codex.md ]'
ok "an incomplete reply says WAIT, not stop" 'grep -q "NEXT: WAIT for .*background" $T/err && [ "$(state .tries.codex p)" = 1 ]'
printf 'BEGIN_FINDINGS_planr1\nnothing found, VERDICT: READY I think\nEND_FINDINGS_planr1\n' > "$FAKE/screen.hf-codex-t9"
f collect p codex; ok "a reply without an exact verdict line is incomplete, and the second try still waits" '[ $rc = 1 ] && [ "$(state .tries.codex p)" = 2 ] && grep -q "NEXT: WAIT" $T/err && ! grep -q "in 3 collects" $T/err'
f collect p codex; ok "a third incomplete collect escalates to classify-and-failover" '[ $rc = 1 ] && grep -q "gave no complete reply in 3 collects" $T/err'
reply codex planr1; f collect p codex
ok "the verdict is the exact last verdict line, not prose" '[ $rc = 0 ] && [ "$(state .verdicts.codex p)" = READY ] && grep -q "a.py:1" $R/planr1-codex.md && ! grep -q "echoed prompt" $R/planr1-codex.md'
f next p; ok "a reviewer that finally replied is no longer reported as slow" '! grep -q "gave no complete reply" $T/out && grep -q "WAIT for agy omp" $T/out'
reply agy planr1 NOT_READY; f collect p agy; reply omp planr1; f collect p omp
f rule p clean; ok "a NOT_READY reviewer blocks a clean ruling, even when the others agree" '[ $rc = 1 ] && grep -q "according to: agy" $T/err'
ok "a refused command still prints the next move" 'grep -q "NEXT: ACT check every finding" $T/err'
f failover p omp BROKEN; ok "failover rejects a made-up state" '[ $rc = 1 ]'
f failover p omp QUOTA_EXHAUSTED "quota message on screen"
ok "failover drops the reviewer, discards its reply and replaces nobody" '[ $rc = 0 ] && [ "$(state ".reviewers|join(\",\")" p)" = codex,agy ] && [ ! -e $R/planr1-omp.md ] && [ ! -e $FAKE/term.hf-omp-t9 ] && [ "$(grep -c "^run --bg" $FAKE/hc.args)" = 3 ]'
ok "the dropped reviewer is disclosed" 'state ".events[]|select(.disclose)|.msg" p | grep -q "omp QUOTA_EXHAUSTED.*not replaced"'
f rule p blocking "spec misses token expiry"; ok "rule closes the round" '[ $rc = 0 ] && [ "$(state .open p)" = false ]'
ok "a blocking ruling says to fix and start the next round, not to stop" 'grep -q "NEXT: ACT fix every confirmed finding.*round p plan. Do not stop" $T/err'
HERDR_FLOW_ROUNDS=1 bash "$FLOW" next p >"$T/out" 2>"$T/err"; ok "the round cap is a STOP-USER exit with a notification" 'grep -q "^NEXT: STOP-USER round cap reached: send a PushNotification" $T/out'
HERDR_FLOW_ROUNDS=1 f round p plan; ok "the round cap exit stores its STOP-USER line for the Stop hook" '[ $rc = 2 ] && [ "$(state .next.kind p)" = STOP-USER ] && [ "$(state .open p)" = false ]'
f round p plan; ok "round says to dispatch" 'grep -q "NEXT: ACT herdr-flow.sh dispatch p" $T/err'
ok "the next move is recorded for the Stop hook and no cap is stored" '[ "$(state .next.kind p)" = ACT ] && [ "$(state .cap p)" = null ]'
ok "a marked failure sticks for the run: the next round has two reviewers" '[ "$(cat $T/out)" = "codex + agy" ] && state ".events[]|select(.disclose)|.msg" p | grep -q "reduced coverage"'
f dispatch p; reply codex planr2; reply agy planr2; f collect p codex; f collect p agy; f rule p clean
ok "all remaining reviewers READY closes the plan loop" '[ $rc = 0 ] && [ "$(state ".rulings|last|.verdicts.agy" p)" = READY ]'
ok "a clean plan ruling hands over to the user" 'grep -q "NEXT: STOP-USER signed off.*PushNotification" $T/err'
prev=$(grep -o "NEXT: .*" $T/err | tail -1); f next p; ok "next prints the line the previous command ended with" '[ $rc = 0 ] && [ -n "$prev" ] && [ "$(cat $T/out)" = "$prev" ]'
echo "## Summary" > "$R/pr-body.md"
export HERDR_FLOW_FORGE=github
f ship p "docs: x spec"; ok "a plan PR refuses files outside docs/superpowers" '[ $rc = 1 ] && grep -q "outside docs/superpowers/: src/leak.py" $T/err && [ ! -e $FAKE/gh.args ]'
(cd "$W" && git rm -q src/leak.py && git commit -qm "drop the stray file")
f ship p "docs: x spec"; ok "ship refuses commits the reviewers never signed off" '[ $rc = 1 ] && grep -q "never signed off" $T/err'
f round p plan; f dispatch p; reply codex planr3; reply agy planr3; f collect p codex; f collect p agy; f rule p clean
f tested p true; ok "tested is a build-mode command" '[ $rc = 1 ]'
f ship p "docs: x spec"
ok "ship pushes and opens a draft PR from plan/p without a test run" '[ $rc = 0 ] && grep -q "pr create --draft --head plan/p --base main --title docs: x spec" $FAKE/gh.args && git -C $T/origin.git rev-parse -q --verify plan/p >/dev/null'
ok "ship ends with the next move: report the PR" 'grep -q "NEXT: STOP-USER shipped" $T/err'
ok "the description lists the roster, rounds and the dropped reviewer" 'grep -q "roster: claude (lead) + codex, agy, omp" $R/pr-body.final.md && grep -q "plan round 1: blocking" $R/pr-body.final.md && grep -q "omp QUOTA_EXHAUSTED" $R/pr-body.final.md'
ok "ship never merges" '! grep -q "pr merge" $FAKE/gh.args'
ok "ship closes its own terminals" '[ -z "$(ls $FAKE | grep "^term\.hf-.*-t9$")" ]'

# --- build mode: one review loop per task -------------------------------------------------------------
mkdir -p "$T/in"; echo "# plan" > "$T/in/plan.md"
SL=b; R=$HERDR_FLOW_ROOT/b
echo "# spec" > "$T/in/spec.md"; f init b --mode build --plan "$T/in/plan.md" --request "$T/in/spec.md" "$T/repo"; ok "build init copies the plan" '[ $rc = 0 ] && cmp -s $T/in/plan.md $R/plan.md && [ "$(state ".roster|join(\",\")" b)" = codex ]'
ok "init leaves the next move: worktree" 'grep -q "NEXT: ACT herdr-flow.sh worktree b" $T/err && [ "$(state .next.kind b)" = ACT ] && [ "$(state .owner b)" = t9 ]'
touch -t 202001010000 "$HERDR_FLOW_ROOT/b/state.json"; HC_TERMINAL_ID=t8 f status b
ok "status from another session writes nothing" '[ $rc = 0 ] && [ "$(state .owner b)" = t9 ] && [ $HERDR_FLOW_ROOT/b/state.json -ot $T/err ] && grep -q "NEXT: ACT" $T/err'
ok "a plan from outside is disclosed" 'state ".events[]|select(.disclose)|.msg" b | grep -q "reviewed outside this run"'
f worktree b; W=$T/repo/.claude/worktrees/build-b
f round b plan; ok "a build run takes task or final rounds" '[ $rc = 1 ]'
f round b task "T1"; ok "a task round needs commits" '[ $rc = 1 ] && grep -q "no new commits" $T/err'
commit "$W" a.py "x" "feat: a"; echo TOKEN=1 > "$W/.env"; git -C "$W" add -f .env; git -C "$W" commit -qm "env"
f round b task; ok "a task round needs a title" '[ $rc = 1 ] && grep -q "name the task" $T/err'
f round b task "T1"
ok "task 1 reviews with codex alone (the default roster)" '[ $rc = 0 ] && [ "$(cat $T/out)" = codex ] && [ "$(state .scope b)" = task1 ]'
ok "diff excludes secret-like files and says so" 'grep -q a.py $R/diff.patch && ! grep -q TOKEN $R/diff.patch && state ".events[]|select(.disclose)|.msg" b | grep -q "not reviewed.*\.env"'
ok "the prompt names the task" 'f dispatch b; grep -q "ONE task only: \"T1\"" $R/prompt-task1r1-codex.md'
ok "the spec given at init is named in the prompt" 'grep -q "spec this plan implements is at $R/request.md" $R/prompt-task1r1-codex.md'
f ship b "feat: x"; ok "ship refuses while a round is open" '[ $rc = 1 ]'
(cd "$W" && echo y >> a.py && git commit -qam "early edit"); reply codex task1r1; f collect b codex
ok "a target that moved during review voids the round (exit 4)" '[ $rc = 4 ]'
f rule b clean; ok "a moved target cannot be ruled clean" '[ $rc = 1 ]'
(cd "$W" && git reset -q --hard HEAD~1); f rule b clean; ok "a void round stays void when the target is put back" '[ $rc = 1 ] && [ "$(state .open b)" = true ]'
f rule b blocking "fix a.py"; f round b task; f dispatch b; reply codex task1r2 NOT_READY; f collect b codex; f rule b clean
ok "NOT_READY cannot be ruled clean" '[ $rc = 1 ]'; f rule b blocking
HERDR_FLOW_ROUNDS=2 f round b task; ok "the cap is per task and exits 2" '[ $rc = 2 ]'
f round b task; f dispatch b; reply codex task1r3; f collect b codex; f rule b clean "ok"
ok "a clean ruling signs off the task and starts the next" '[ $rc = 0 ] && [ "$(state .task_n b)" = 2 ] && [ "$(state ".tasks|length" b)" = 1 ] && [ "$(state .task_base b)" = "$(git -C $W rev-parse HEAD)" ] && [ -z "$(state .task_title b)" ]'
commit "$W" b.py "y" "feat: b"
f round b task "T2" --reviewers codex,agy,omp
ok "a per-round roster override works" '[ "$(cat $T/out)" = "codex + agy + omp" ] && [ "$(state .scope b)" = task2 ] && [ "$(state ".rounds.task2" b)" = 1 ]'
ok "the task diff holds only this task" 'grep -q b.py $R/diff.patch && ! grep -q "a.py" $R/diff.patch'
f rule b blocking "abandoned"
echo 0 > "$FAKE/agy.pct"; f round b task --reviewers codex,agy
ok "an exhausted extra is dropped and disclosed; codex still reviews" '[ "$(cat $T/out)" = codex ] && state ".events[]|select(.disclose)|.msg" b | grep -q "only codex available of codex, agy"'
f rule b blocking; echo 92 > "$FAKE/agy.pct"
HERDR_FLOW_DISABLE="codex" f round b task; ok "no qualified reviewer pauses (exit 3) without opening a round" '[ $rc = 3 ] && [ "$(state .open b)" = false ] && grep -q "NEXT: STOP-USER no qualified reviewer" $T/err && [ "$(state .next.kind b)" = STOP-USER ]'
f round b task; f dispatch b; reply codex task2r3; f collect b codex; f rule b clean
f round b final; ok "a final round covers the whole branch" '[ $rc = 0 ] && grep -q a.py $R/diff.patch && grep -q b.py $R/diff.patch && [ "$(state .scope b)" = final ]'
f dispatch b; reply codex finalr1; f collect b codex; f rule b clean
ok "a clean final round does not start another task" '[ "$(state .task_n b)" = 3 ]'
echo "## Summary" > "$R/pr-body.md"
f ship b "feat: x"; ok "ship refuses without a test run" '[ $rc = 1 ]'
f tested b false; ok "a failing test run is recorded as failing and stored as an ACT" '[ $rc = 1 ] && state .next.text b | grep -q "^ACT the tests failed" && grep -q "NEXT: ACT the tests failed" $T/err'; f next b; ok "next still says the tests failed" 'grep -q "^NEXT: ACT the tests failed" $T/out'; f ship b "feat: x"; ok "ship refuses failing tests" '[ $rc = 1 ]'
echo dirty > "$W/z.py"; f tested b true; ok "tested refuses files that are not in the commit" '[ $rc = 1 ] && grep -q "uncommitted or untracked" $T/err'; rm "$W/z.py"
f tested b test "a b" = "a b"; ok "tested keeps argument boundaries" '[ $rc = 0 ]'
f tested b true; f tested b "git commit -q --allow-empty -m sneak"; ok "a test run that moves HEAD is not recorded" '[ $rc = 1 ] && [ "$(state .tested b)" = null ]'; (cd "$W" && git reset -q --hard HEAD~1)
f tested b true; (cd "$W" && echo z >> b.py && git commit -qam "minor fix")
f tested b true; f ship b "feat: x"; ok "ship refuses commits the reviewers never signed off" '[ $rc = 1 ] && grep -q "never signed off" $T/err'
(cd "$W" && git reset -q --hard HEAD~1); f tested b true
(cd "$W" && git checkout -q --detach); f ship b "feat: x"; ok "ship refuses a worktree that is not on the branch" '[ $rc = 1 ]'; (cd "$W" && git checkout -q build/b)
f ship b "feat: x"; ok "ship pushes build/b and opens a draft PR" '[ $rc = 0 ] && grep -q "NEXT: ACT the PR is open" $T/err && grep -q "pr create --draft --head build/b" $FAKE/gh.args && git -C $T/origin.git rev-parse -q --verify build/b >/dev/null'
ok "the description lists each task and the plan disclosure" 'grep -q "task1 (T1) round 3: clean" $R/pr-body.final.md && grep -q "reviewed outside this run" $R/pr-body.final.md && grep -q "tests: .true. passed" $R/pr-body.final.md'
HERDR_FLOW_FORGE=gitlab f ship b "feat: x"; ok "GitLab: draft MR, URL reported" '[ $rc = 0 ] && grep -q "mr create --draft --source-branch build/b" $FAKE/glab.args && grep -q merge_requests/3 $T/out'
(cd "$W" && echo fix >> b.py && git commit -qam "fix: review-pr finding")
f push b; ok "push refuses untested fixes" '[ $rc = 1 ]'
f tested b true; f push b
ok "push sends PR-review fixes and refreshes the description" '[ $rc = 0 ] && [ "$(state .pushed b)" = true ] && grep -q "NEXT: STOP-USER pushed fixes" $T/err && grep -q "pr edit build/b --body-file" $FAKE/gh.args && grep -q "commits after the last cross-model reviewed commit: 1" $R/pr-body.final.md'
f clean b; ok "clean removes the worktree and keeps the branch" '[ $rc = 0 ] && [ ! -d $W ] && git -C $T/repo rev-parse -q --verify build/b >/dev/null'
f worktree b; ok "worktree puts back a worktree that clean removed" '[ $rc = 0 ] && [ "$(git -C $W rev-parse --abbrev-ref HEAD)" = build/b ]'

# --- isolation and runtime gates ------------------------------------------------------------------------
SL=c; f init c --mode build --plan "$T/in/plan.md" --reviewers codex,agy "$T/repo"; f worktree c; Wc=$T/repo/.claude/worktrees/build-c
commit "$Wc" c.py "c" "feat: c"; f round c task "C1"; f dispatch c
reply codex task1r1; f collect b codex 2>/dev/null; f collect c codex
ok "a reply in a terminal dispatched for another run is not collected" 'printf "{\"address\":\"hf-agy-t9\",\"parent\":\"t9\",\"labels\":{\"owner\":\"herdr-flow\",\"run\":\"other\"}}" > $FAKE/term.hf-agy-t9; reply agy task1r1; f collect c agy; [ $rc = 1 ] && grep -q "not dispatched for this run" $T/err'
echo '{"address":"x","parent":"t1","labels":{}}' > "$FAKE/term.hf-omp-t9"; f clean c
ok "clean leaves a terminal this session did not start alone" '[ -e $FAKE/term.hf-omp-t9 ]'; rm -f "$FAKE/term.hf-omp-t9"
HC_TERMINAL_ID="" f dispatch c; ok "refuses outside Herdr GUI" '[ $rc = 1 ]'
HERDR_ENV=1 f dispatch c; ok "refuses under Herdr TUI" '[ $rc = 1 ]'
HERDR_FLOW_TRANSPORT=nope f status c; ok "an unknown transport is refused" '[ $rc = 1 ] && grep -q "no transport" $T/err'
f mark c codex "AVAILABLE UNKNOWN"; ok "mark rejects two states given as one" '[ $rc = 1 ]'
f mark c hermes AVAILABLE; ok "mark rejects an unsupported backend" '[ $rc = 1 ]'

# --- default location: inside the repository, git-ignored, found again from inside a worktree ---------------
(unset HERDR_FLOW_ROOT; cd "$T/repo" && bash "$FLOW" init dflt --mode plan >"$T/out" 2>"$T/err"); rc=$?
ok "default run folder is <repo>/.claude/flow/<slug>" '[ $rc = 0 ] && [ "$(cat $T/out)" = "$T/repo/.claude/flow/dflt" ] && [ -f $T/repo/.claude/flow/dflt/state.json ]'
git -C "$T/repo" worktree add -q --detach "$T/repo/.claude/worktrees/probe"
(unset HERDR_FLOW_ROOT; cd "$T/repo/.claude/worktrees/probe" && bash "$FLOW" status dflt >"$T/out" 2>"$T/err"); rc=$?
ok "a run is found again from inside a worktree" '[ $rc = 0 ] && grep -q "^run dflt  repo $T/repo$" $T/out'
ok "run and worktree folders stay out of git status" '[ -z "$(git -C $T/repo status --porcelain)" ]'

# --- optional omp model pin ----------------------------------------------------------------------------------
f init pm --mode plan --reviewers omp "$T/repo"; f worktree pm; Wm=$T/repo/.claude/worktrees/plan-pm
commit "$Wm" docs/superpowers/plans/2026-01-01-m.md "plan" "docs: plan"; f round pm plan
HERDR_FLOW_OMP_MODEL=gemini-4-hydrogen f dispatch pm
ok "HERDR_FLOW_OMP_MODEL adds --model to omp only" '[ $rc = 0 ] && grep "name hf-omp-t9" $FAKE/hc.args | tail -1 | grep -q -- "--model=gemini-4-hydrogen --add-dir"'
f clean pm

# --- the engine is the same file in every skill that carries it -----------------------------------------------------
for sib in herdr-plan herdr-tui-plan herdr-tui-build; do d="$HERE/../../$sib/scripts"
  [ -f "$d/herdr-flow.sh" ] && ok "$sib carries the identical engine" 'cmp -s $HERE/herdr-flow.sh $d/herdr-flow.sh'
done
d="$HERE/../../herdr-plan/scripts"
[ -d "$d" ] && ok "herdr-plan carries the identical hc transport and test" 'cmp -s $HERE/transport-hc.sh $d/transport-hc.sh && cmp -s $HERE/test-herdr-flow.sh $d/test-herdr-flow.sh'

echo "$pass passed, $fail failed"; [ "$fail" = 0 ]
