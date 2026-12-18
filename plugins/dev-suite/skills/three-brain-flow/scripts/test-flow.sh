#!/usr/bin/env bash
# Offline self-check of flow.sh: fake hc, gh, glab, codex, agy and omp on PATH. No network, no models.
# The fakes encode a reading of those CLIs; a pass here does not prove a live run.
set -u
FLOW="$(cd "$(dirname "$0")" && pwd)/flow.sh"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
export THREE_BRAIN_FLOW_ROOT=$T/root THREE_BRAIN_FLOW_CONFIG=$T/none HC_TERMINAL_ID=t9 FAKE=$T/fake
unset HERDR_ENV THREE_BRAIN_FLOW_ADAPTIVE THREE_BRAIN_FLOW_DISABLE THREE_BRAIN_FLOW_FAMILY_OMP
export GIT_CONFIG_GLOBAL=$T/gitconfig; git config --global user.email t@t; git config --global user.name t
pass=0; fail=0; rc=0
ok() { if eval "$2"; then pass=$((pass+1)); else echo "FAIL $1"; fail=$((fail+1)); fi; }
f() { bash "$FLOW" "$@" >"$T/out" 2>"$T/err"; rc=$?; }
state() { jq -r "$1" "$THREE_BRAIN_FLOW_ROOT/$2/state.json"; }

mkdir -p "$T/bin" "$FAKE"
cat > "$T/bin/hc" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$FAKE/hc.args"
case "$1" in
  get) [ -f "$FAKE/term.$2" ] || exit 3; cat "$FAKE/term.$2";;
  run) [ -e "$FAKE/run.fail" ] && { rm "$FAKE/run.fail"; exit 1; }
       while [ $# -gt 0 ]; do [ "$1" = --name ] && name=$2; case "$1 ${2:-}" in "--label run="*) run=${2#run=};; esac; shift; done
       printf '{"address":"%s","parent":"%s","labels":{"owner":"three-brain-flow","run":"%s"}}' "$name" "$HC_TERMINAL_ID" "$run" > "$FAKE/term.$name";;
  kill|rm) [ -n "${STUCK:-}" ] || rm -f "$FAKE/term.$2";;
  read) cat "$FAKE/screen.$2" 2>/dev/null;;
esac
EOF
cat > "$T/bin/agy" <<'EOF'
#!/usr/bin/env bash
[ "$1" = usage ] && { printf 'Gemini Models\tWeekly Limit Remaining\t%s%%\tx\nGemini Models\tFive Hour Limit Remaining\t90%%\tx\nClaude and GPT models\tWeekly Limit Remaining\t1%%\tx\n' "$(cat "$FAKE/agy.pct")"; exit 0; }
EOF
printf '#!/usr/bin/env bash\n[ "$1 $2" = "mcp list" ] && echo "[{\\"name\\":\\"gh\\"}]"\n' > "$T/bin/codex"
printf '#!/usr/bin/env bash\n' > "$T/bin/omp"
cat > "$T/bin/gh" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$FAKE/gh.args"
[ -n "${GH_FAIL:-}" ] && [ "$1 $2" = "pr create" ] && { echo "no such host"; exit 1; }
case "$1 $2" in "pr create") echo "https://example.test/pull/7";; "pr view") echo "https://example.test/pull/7";; esac
EOF
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$*" >> "$FAKE/glab.args"\n[ "$1 $2" = "mr create" ] && echo "https://gitlab.test/x/-/merge_requests/3"\nexit 0\n' > "$T/bin/glab"
chmod +x "$T/bin/"*; export PATH="$T/bin:/usr/bin:/bin"
echo 92 > "$FAKE/agy.pct"

git init -q --bare -b main "$T/origin.git"; git clone -q "$T/origin.git" "$T/repo" 2>/dev/null
(cd "$T/repo" && echo hi > README && git add . && git commit -qm init && git push -q origin main && git remote set-head origin --auto >/dev/null)
reply() { printf "echoed prompt: exactly 'VERDICT: READY' if\nBEGIN_FINDINGS_%s\n[major] a.py:1 — bug — pytest — fix\nI would say VERDICT: READY once fixed.\n  • VERDICT: %s  \nEND_FINDINGS_%s\n" "$2" "${3:-READY}" "$2" > "$FAKE/screen.hf-$1-t9"; }

# --- plan round: selection, dispatch, incomplete reviews, cap ------------------------
f init a "$T/repo"; R=$THREE_BRAIN_FLOW_ROOT/a
ok "init prints run folder" '[ $rc = 0 ] && [ "$(cat $T/out)" = "$R" ]'
f init a "$T/repo"; ok "init refuses an existing run" '[ $rc = 1 ]'
f round a plan; ok "round needs plan.md" '[ $rc = 1 ]'
echo "add refresh" > "$R/request.md"; echo "SECRET-PLAN-TEXT" > "$R/plan.md"
f round a plan
ok "round picks codex + agy when agy has quota" '[ $rc = 0 ] && [ "$(cat $T/out)" = "codex + agy" ]'
ok "agy quota is read from the Gemini rows only" '[ "$(state .backends.agy.state a)" = AVAILABLE ] && state .backends.agy.detail a | grep -q 90%'
ok "a CLI with no quota report is UNKNOWN, not a number" '[ "$(state .backends.codex.state a)" = UNKNOWN ] && [ "$(state .backends.omp.state a)" = UNKNOWN ]'
f round a plan; ok "a second round cannot open over an open one" '[ $rc = 1 ]'
f dispatch a
ok "dispatch starts both as labelled bg children" '[ $rc = 0 ] && [ "$(grep -c "^run --bg --name hf-.*--label owner=three-brain-flow --label run=a" $FAKE/hc.args)" = 2 ]'
ok "codex is launched read-only, no daemon, MCP off" 'grep "name hf-codex-t9" $FAKE/hc.args | grep -q -- "--no-daemon --sandbox read-only --ask-for-approval never.*mcp_servers.gh.enabled=false"'
ok "agy is launched with deny rules and a pinned Gemini model" 'grep "name hf-agy-t9" $FAKE/hc.args | grep "write_file" | grep -q -- "agy --model gemini-"'
ok "reviewers get paths, not the plan text" 'grep -q "$R/plan.md" $R/prompt-plan1-secondary.md && ! grep -rq SECRET-PLAN-TEXT $FAKE/hc.args'
ok "the prompt never spells the literal marker" '! grep -q "BEGIN_FINDINGS_" $R/prompt-plan1-adaptive.md'
printf 'BEGIN_FINDINGS_plan1\n[major] half a rev' > "$FAKE/screen.hf-codex-t9"
f collect a codex; ok "an interrupted reply is incomplete (exit 1)" '[ $rc = 1 ] && [ ! -e $R/plan1-codex.md ]'
f rule a clean; ok "no reply cannot be ruled clean" '[ $rc = 1 ]'
printf 'BEGIN_FINDINGS_plan1\nnothing found, VERDICT: READY I think\nEND_FINDINGS_plan1\n' > "$FAKE/screen.hf-codex-t9"
f collect a codex; ok "a reply without an exact verdict line is incomplete" '[ $rc = 1 ] && [ ! -e $R/plan1-codex.md ]'
reply codex plan1; f collect a codex
ok "the verdict is the exact last verdict line, not prose" '[ "$(state .verdicts.codex a)" = READY ]'
ok "collect writes the artifact between the markers" '[ $rc = 0 ] && grep -q "a.py:1" $R/plan1-codex.md && ! grep -q "echoed prompt" $R/plan1-codex.md'
f collect a omp; ok "collect refuses a non-reviewer" '[ $rc = 1 ]'

# --- failover: substitute once, from scratch; second failure degrades ----------------
reply agy plan1; f collect a agy
touch "$FAKE/run.fail"; f failover a agy QUOTA_EXHAUSTED "quota message on screen"
ok "a failed substitute launch changes no slot and spends no budget" '[ $rc = 1 ] && [ "$(state .reviewers.adaptive a)" = agy ] && [ "$(state .failovers a)" = 0 ]'
f failover a agy QUOTA_EXHAUSTED "quota message on screen"
ok "agy -> omp substitution" '[ $rc = 0 ] && grep -q "replacement: omp" $T/out && [ "$(state .reviewers.adaptive a)" = omp ]'
ok "the failed reviewer's partial work is discarded" '[ ! -e $R/plan1-agy.md ] && [ "$(state ".collected|join(\",\")" a)" = codex ]'
ok "omp launched with read-only tools and the same contract" 'grep "name hf-omp-t9" $FAKE/hc.args | grep -q -- "--tools=read,grep,glob" && [ ! -e $FAKE/term.hf-agy-t9 ]'
ok "substitution is recorded for disclosure" 'state ".events[]|select(.disclose)|.msg" a | grep -q "omp takes over"'
ok "an unconfigured omp family is disclosed, not assumed independent" 'state ".events[]|select(.disclose)|.msg" a | grep -q "omp.s model family is not configured"'
f failover a omp RATE_LIMITED
ok "failover budget is one per round" 'grep -q "replacement: none (1 reviewer" $T/out && [ "$(state ".reviewers|length" a)" = 1 ]'
f failover a codex BROKEN; ok "failover rejects a made-up state" '[ $rc = 1 ]'
f rule a blocking "plan misses token expiry"
ok "rule closes the round" '[ $rc = 0 ] && [ "$(state .open a)" = false ]'
f worktree a; ok "worktree refuses an unreviewed plan" '[ $rc = 1 ]'
f round a plan
ok "marked exhaustion sticks; a rate limit is retried" '[ "$(state .backends.agy.state a)" = QUOTA_EXHAUSTED ] && [ "$(cat $T/out)" = "codex + omp" ]'
f dispatch a; reply codex plan2 NOT_READY; f collect a codex; reply omp plan2
f rule a clean; ok "clean needs every reviewer of the round collected" '[ $rc = 1 ] && grep -q "from: omp" $T/err'
f collect a omp; f rule a clean
ok "clean needs every reviewer to say READY" '[ $rc = 1 ] && grep -q "according to: codex" $T/err && [ "$(state .open a)" = true ]'
f rule a blocking; f round a plan; f dispatch a; reply codex plan3; reply omp plan3; f collect a codex; f collect a omp; f rule a clean
ok "all agents READY closes the plan loop" '[ $rc = 0 ] && [ "$(state ".rulings|last|.verdicts.omp" a)" = READY ]'
THREE_BRAIN_FLOW_PLAN_ROUNDS=3 f round a plan; ok "round cap exits 2" '[ $rc = 2 ]'
f round a plan; ok "default cap is 20" '[ $rc = 0 ] && [ "$(state .plan_round a)" = 4 ]'; f rule a blocking
f worktree a; ok "worktree refuses when the latest plan ruling is not clean" '[ $rc = 1 ]'
f round a plan; f dispatch a; reply codex plan5; reply omp plan5; f collect a codex; f collect a omp; f rule a clean
f init x "$T/repo"; cp "$R/request.md" "$R/plan.md" "$THREE_BRAIN_FLOW_ROOT/x/"; f round x plan; reply codex plan1; f collect x codex
ok "a reply in a terminal dispatched for another run is not collected" '[ $rc = 1 ] && [ ! -e $THREE_BRAIN_FLOW_ROOT/x/plan1-codex.md ] && grep -q "not dispatched for this run" $T/err'
f dispatch x; f clean a; ok "clean leaves another run's reviewers open" '[ -e $FAKE/term.hf-codex-t9 ]'
ad=$(state .reviewers.adaptive x); reply codex plan1; reply "$ad" plan1; f collect x codex; f collect x "$ad"
echo edit >> "$THREE_BRAIN_FLOW_ROOT/x/plan.md"; f rule x clean; cp "$R/plan.md" "$THREE_BRAIN_FLOW_ROOT/x/plan.md"; f rule x clean
ok "a target seen moved by rule keeps the round void" '[ $rc = 1 ] && [ "$(state .open x)" = true ]'
f rule x blocking; f round x plan; f dispatch x; ad=$(state .reviewers.adaptive x); reply codex plan2; reply "$ad" plan2; f collect x codex; f collect x "$ad"; f rule x clean
echo late >> "$THREE_BRAIN_FLOW_ROOT/x/plan.md"; f worktree x; ok "a plan edited after sign-off needs the override" '[ $rc = 1 ]'
f worktree x --unreviewed-plan; ok "the override builds on an edited plan and discloses it" '[ $rc = 0 ] && state ".events[]|select(.disclose)|.msg" x | grep -q "without a clean cross-model review"'
echo "and more" >> "$R/request.md"; f worktree a
ok "worktree refuses a request or plan edited after sign-off" '[ $rc = 1 ] && grep -q "changed after" $T/err'
echo "add refresh" > "$R/request.md"
cat "$R/request.md" "$R/plan.md" > "$T/both"; cp "$R/plan.md" "$T/plan.bak"; cp "$T/both" "$R/request.md"; : > "$R/plan.md"; f worktree a
ok "the sign-off tells the request from the plan" '[ $rc = 1 ]'; echo "add refresh" > "$R/request.md"; cp "$T/plan.bak" "$R/plan.md"

# --- selection policy -------------------------------------------------------------------
f init b "$T/repo"; cp "$R/request.md" "$R/plan.md" "$THREE_BRAIN_FLOW_ROOT/b/"
echo 10 > "$FAKE/agy.pct"; f round b plan
ok "low agy quota loses to omp" '[ "$(state .backends.agy.state b)" = QUOTA_LOW ] && [ "$(cat $T/out)" = "codex + omp" ]'
f rule b blocking; THREE_BRAIN_FLOW_FAMILY_OMP=openai f round b plan
ok "model diversity outranks quota: omp on OpenAI loses to low agy" '[ "$(cat $T/out)" = "codex + agy" ]'
f init c "$T/repo"; cp "$R/request.md" "$R/plan.md" "$THREE_BRAIN_FLOW_ROOT/c/"
THREE_BRAIN_FLOW_ADAPTIVE=omp f round c plan; ok "user can pin the adaptive backend" '[ "$(cat $T/out)" = "codex + omp" ]'
f init d "$T/repo"; cp "$R/request.md" "$R/plan.md" "$THREE_BRAIN_FLOW_ROOT/d/"
THREE_BRAIN_FLOW_DISABLE="agy omp" f round d plan
ok "codex alone is disclosed as reduced coverage" '[ "$(cat $T/out)" = codex ] && state ".events[]|select(.disclose)|.msg" d | grep -q "one independent reviewer"'
f init e "$T/repo"; cp "$R/request.md" "$R/plan.md" "$THREE_BRAIN_FLOW_ROOT/e/"
THREE_BRAIN_FLOW_DISABLE="codex agy omp" f round e plan
ok "no qualified reviewer pauses (exit 3) without opening a round" '[ $rc = 3 ] && [ "$(state .open e)" = false ] && [ "$(state .plan_round e)" = 0 ]'
echo '{"address":"x","parent":"t1","labels":{}}' > "$FAKE/term.hf-omp-t9"
f dispatch c; ok "a same-named terminal this session did not start is never touched" '[ $rc = 1 ] && [ -e $FAKE/term.hf-omp-t9 ]'
rm "$FAKE/term.hf-omp-t9"; echo 92 > "$FAKE/agy.pct"

# --- build, code review, ship gates -------------------------------------------------------
f worktree a; W=$T/repo/.claude/worktrees/flow-a
ok "worktree on flow/a from origin/main" '[ $rc = 0 ] && [ "$(git -C $W rev-parse --abbrev-ref HEAD)" = flow/a ] && [ "$(state .base a)" = origin/main ]'
f round a code; ok "code round needs a commit" '[ $rc = 1 ]'
(cd "$W" && echo x > a.py && echo TOKEN=1 > .env && git add -A && git commit -qm "feat: a")
echo dirty > "$W/b.py"; f round a code; ok "code round refuses uncommitted work" '[ $rc = 1 ]'; rm "$W/b.py"
f mark a agy "AVAILABLE UNKNOWN"; ok "mark rejects two states given as one" '[ $rc = 1 ]'
f mark a agy AVAILABLE "user: quota reset"; f round a code
ok "mark lets the user re-enable a backend" '[ $rc = 0 ] && [ "$(cat $T/out)" = "codex + agy" ]'
ok "diff excludes secret-like files and says so" 'grep -q a.py $R/diff.patch && ! grep -q TOKEN $R/diff.patch && state ".events[]|select(.disclose)|.msg" a | grep -q "not reviewed.*\.env"'
f ship a "feat: a"; ok "ship refuses while a round is open" '[ $rc = 1 ]'
f dispatch a; reply codex code1; (cd "$W" && echo y >> a.py && git commit -qam "early edit")
f collect a codex; ok "a target that moved during review voids the round (exit 4)" '[ $rc = 4 ]'
f rule a clean; ok "a moved target cannot be ruled clean" '[ $rc = 1 ]'
(cd "$W" && git reset -q --hard HEAD~1); reply agy code1; f collect a agy; f rule a clean
ok "a void round stays void when the target is put back" '[ $rc = 1 ] && [ "$(state .open a)" = true ]'
f rule a blocking; f ship a "feat: a"; ok "ship refuses a blocking ruling" '[ $rc = 1 ] && [ ! -e $FAKE/gh.args ]'
chmod a-w "$R/diff.patch"; f round a code; ok "a patch that cannot be written does not pass for this round's" '[ $rc = 1 ] && [ "$(state .open a)" = false ]'; chmod u+w "$R/diff.patch"
f round a code; f dispatch a; reply codex code2; reply agy code2; f collect a codex; f collect a agy; f rule a clean
echo "## Summary" > "$R/pr-body.md"
f ship a "feat: a"; ok "ship refuses without a test run" '[ $rc = 1 ]'
f tested a false; ok "a failing test run is recorded as failing" '[ $rc = 1 ]'; f ship a "feat: a"; ok "ship refuses failing tests" '[ $rc = 1 ]'
echo dirty > "$W/b.py"; f tested a true
ok "tested refuses files that are not in the commit" '[ $rc = 1 ] && grep -q "uncommitted or untracked" $T/err && [ "$(state .tested.rc a)" = 1 ]'; rm "$W/b.py"
f tested a test "a b" = "a b"; ok "tested keeps argument boundaries" '[ $rc = 0 ]'
git -C "$W" config status.showUntrackedFiles no; echo junk > "$W/junk.txt"; f tested a true
ok "tested sees untracked files even when git is set to hide them" '[ $rc = 1 ] && grep -q "uncommitted or untracked" $T/err'; rm "$W/junk.txt"; git -C "$W" config --unset status.showUntrackedFiles
f tested a true; f tested a "git commit -q --allow-empty -m sneak"; ok "a test run that moves HEAD is not recorded and clears the older pass" '[ $rc = 1 ] && grep -q "moved" $T/err && [ "$(state .tested a)" = null ]'; (cd "$W" && git reset -q --hard HEAD~1)
f tested a true; f tested a "echo changed >> a.py"; ok "a test run that changes tracked files is not recorded" '[ $rc = 1 ] && grep -q "changed or left files" $T/err && [ "$(state .tested a)" = null ]'; (cd "$W" && git checkout -q a.py)
f tested a true; (cd "$W" && echo z >> a.py && git commit -qam "minor fix")
f tested a true; f ship a "feat: a"; ok "ship refuses commits the reviewers never signed off" '[ $rc = 1 ] && grep -q "never signed off" $T/err'
f round a code; f dispatch a; reply codex code3; reply agy code3; f collect a codex; f collect a agy; f rule a clean
(cd "$W" && git commit -q --allow-empty -m "noop") ; f ship a "feat: a"; ok "ship refuses tests from an older commit" '[ $rc = 1 ] && [ ! -e $FAKE/gh.args ]'
(cd "$W" && git reset -q --hard HEAD~1); f tested a "test -f a.py"
(cd "$W" && git checkout -q --detach); f ship a "feat: a"
ok "ship refuses a worktree that is not on the flow branch" '[ $rc = 1 ] && [ ! -e $FAKE/gh.args ]'; (cd "$W" && git checkout -q flow/a)
f ship a "feat: a"; ok "ship does not push when origin is a local path" '[ $rc = 1 ] && grep -q "local path" $T/err && ! git -C $T/origin.git rev-parse -q --verify flow/a >/dev/null && [ ! -e $FAKE/gh.args ]'
export THREE_BRAIN_FLOW_FORGE=github
printf '{"address":"hf-codex-t9","parent":"t9","labels":{"owner":"three-brain-flow","run":"a"}}' > "$FAKE/term.hf-codex-t9"
GH_FAIL=1 f ship a "feat: a"; ok "a failed PR creation records the push and closes the reviewer terminal" '[ $rc = 1 ] && state ".events[].msg" a | grep -q "^pushed " && [ ! -e $FAKE/term.hf-codex-t9 ]'
f ship a "feat: a"
ok "ship pushes and opens a draft PR from the branch" '[ $rc = 0 ] && grep -q "pr create --draft --head flow/a --base main --title feat: a" $FAKE/gh.args && git -C $T/origin.git rev-parse -q --verify flow/a >/dev/null'
ok "ship leaves the branch tracking its own remote branch" '[ "$(git -C $W rev-parse --abbrev-ref "flow/a@{u}")" = origin/flow/a ]'
ok "ship never merges" '! grep -q "pr merge" $FAKE/gh.args'
ok "PR body discloses substitution, lost coverage and unreviewed commits" 'grep -q "omp takes over" $R/pr-body.final.md && grep -q "not replaced" $R/pr-body.final.md && grep -q "code round 3: clean; reviewer sign-offs: codex READY, agy READY" $R/pr-body.final.md'
THREE_BRAIN_FLOW_FORGE=gitlab f ship a "feat: a"
ok "GitLab: draft MR from the branch, URL reported" '[ $rc = 0 ] && grep -q "mr create --draft --source-branch flow/a --target-branch main --title feat: a --description" $FAKE/glab.args && grep -q merge_requests/3 $T/out'
(cd "$W" && echo fix >> a.py && git commit -qam "fix: review-pr finding")
f push a; ok "push refuses untested fixes" '[ $rc = 1 ]'
f tested a true; f push a
ok "push sends PR-review fixes and refreshes the description" '[ $rc = 0 ] && grep -q "pr edit flow/a --body-file" $FAKE/gh.args && [ "$(git -C $T/origin.git rev-parse flow/a)" = "$(git -C $W rev-parse HEAD)" ]'
ok "the description says how many commits were not cross-model reviewed" 'grep -q "commits after the last cross-model reviewed commit: 1" $R/pr-body.final.md'
ok "ship closes its own terminals" '[ -z "$(ls $FAKE | grep "^term\.hf-.*-t9$")" ]'
f round a code; f rule a blocking; f tested a true; f push a
ok "a later blocking round does not reset the unreviewed-commit count" 'grep -q "commits after the last cross-model reviewed commit: 1" $R/pr-body.final.md'
f clean a; ok "clean removes the worktree and keeps the branch" '[ $rc = 0 ] && [ ! -d $W ] && git -C $T/repo rev-parse -q --verify flow/a >/dev/null'
f worktree a; ok "worktree puts back a worktree that clean removed" '[ $rc = 0 ] && [ "$(git -C $W rev-parse --abbrev-ref HEAD)" = flow/a ]'
echo late >> "$R/plan.md"; f worktree a; ok "an existing worktree still needs the override for an edited plan" '[ $rc = 1 ]'
f worktree a --unreviewed-plan; f worktree a; ok "once disclosed, the override stands and is disclosed once" '[ $rc = 0 ] && [ "$(state ".events[]|select(.disclose)|.msg" a | grep -c "without a clean")" = 1 ]'
f clean a
f dispatch b; STUCK=1 f clean b; ok "clean does not claim terminals closed when they are still there" '! grep -q "closed terminals" $T/err'
printf '#!/usr/bin/env bash\nexit 1\n' > "$T/bin/hc"
f clean b; ok "clean does not claim closed terminals when hc cannot be queried" '! grep -q "closed terminals" $T/err && grep -q "may still be open" $T/err'
HC_TERMINAL_ID="" f dispatch c; ok "refuses outside Herdr GUI" '[ $rc = 1 ]'
HERDR_ENV=1 f dispatch c; ok "refuses under Herdr TUI" '[ $rc = 1 ]'

# --- default location: inside the repository, git-ignored, found again from inside the worktree ---
(unset THREE_BRAIN_FLOW_ROOT; cd "$T/repo" && bash "$FLOW" init dflt >"$T/out" 2>"$T/err"); rc=$?
ok "default run folder is <repo>/.claude/flow/<slug>" '[ $rc = 0 ] && [ "$(cat $T/out)" = "$T/repo/.claude/flow/dflt" ] && [ -f $T/repo/.claude/flow/dflt/state.json ]'
git -C "$T/repo" worktree add -q --detach "$T/repo/.claude/worktrees/probe"
(unset THREE_BRAIN_FLOW_ROOT; cd "$T/repo/.claude/worktrees/probe" && bash "$FLOW" status dflt >"$T/out" 2>"$T/err"); rc=$?
ok "a run is found again from inside the build worktree" '[ $rc = 0 ] && grep -q "^run dflt  repo $T/repo$" $T/out'
ok "the build worktree is inside the repository" 'case $(state .worktree a) in $T/repo/.claude/worktrees/*) true;; *) false;; esac'
ok "run and worktree folders stay out of git status" '[ -z "$(git -C $T/repo status --porcelain)" ]'

echo "$pass passed, $fail failed"; [ "$fail" = 0 ]
