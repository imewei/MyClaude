#!/usr/bin/env bash
# two-brain-flow: deterministic state for plan -> build -> review -> ship in Herdr GUI (hc).
# The lead (Claude) builds; codex is the only reviewer, read-only, as an hc child terminal.
# Round caps, the reviewer's state and the PR gate live here, not in a prompt.
# Derived from three-brain-flow's flow.sh, without agy and OMP. Verdict/round discipline adapted
# from henrywang/herdr-workflow (MIT).
#
#   flow.sh init     <slug> [repo]              run folder + state.json; prints the run folder
#   flow.sh round    <slug> plan|code           freeze target, check that codex can review
#   flow.sh dispatch <slug>                     start this round's codex reviewer (hc run --bg)
#   flow.sh collect  <slug>                     screen reply -> artifact file; prints its path
#   flow.sh mark     <slug> <STATE> [reason]    record codex's state; a failure discards its partial review
#   flow.sh rule     <slug> clean|blocking [note]        close the round with the lead's ruling
#   flow.sh worktree <slug> [--unreviewed-plan] branch flow/<slug> in <repo>/.claude/worktrees/flow-<slug>
#   flow.sh tested   <slug> <command...>        run tests in the worktree, record rc + commit
#   flow.sh ship     <slug> [--ready] <title>   gates, push, draft PR (GitHub) or MR (GitLab); never merges
#   flow.sh push     <slug>                     after PR-review fixes: tests gate, push, refresh the description
#   flow.sh clean    <slug>                     close own terminal, remove the worktree
#   flow.sh status   <slug>
#
# Exit codes: 0 ok · 1 error/incomplete · 2 round cap · 3 codex cannot review · 4 target moved.
set -uo pipefail

CFG="${TWO_BRAIN_FLOW_CONFIG:-$HOME/.config/two-brain-flow/env}"   # KEY=value lines; explicit env wins
# shellcheck disable=SC1090
[ -f "$CFG" ] && { _saved=$(export -p | grep ' TWO_BRAIN_FLOW_'); set -a; . "$CFG"; set +a; eval "$_saved"; }

ROOT="${TWO_BRAIN_FLOW_ROOT:-}"   # default <repo>/.claude/flow, resolved per command by use(): inside the repo, git-ignored, never under .git (agy asks before reading there)
MAX_PLAN="${TWO_BRAIN_FLOW_PLAN_ROUNDS:-20}"
MAX_CODE="${TWO_BRAIN_FLOW_CODE_ROUNDS:-20}"
READ_LINES="${TWO_BRAIN_FLOW_READ_LINES:-400}"
FAIL_STATES="QUOTA_EXHAUSTED RATE_LIMITED AUTH_REQUIRED UNAVAILABLE"

die() { echo "flow: $1" >&2; [ -n "${2:-}" ] && echo "  fix: $2" >&2; exit "${3:-1}"; }
log() { echo "[flow] $*" >&2; }


# The main checkout of the repository, also when called from inside one of its linked worktrees.
main_repo() { local c; c=$(git -C "$1" rev-parse --path-format=absolute --git-common-dir 2>/dev/null) || return 1
  case $c in */.git) echo "${c%/.git}";; *) git -C "$1" rev-parse --show-toplevel;; esac; }
# Keep a repo-local folder out of `git status` without touching the tracked .gitignore.
hide() { git -C "$1" check-ignore -q "$2/x" 2>/dev/null ||
  echo "/$2/" >> "$(git -C "$1" rev-parse --path-format=absolute --git-path info/exclude)" || log "could not git-ignore $2 in $1"; }

use() {
  [[ "${1:-}" =~ ^[a-z0-9][a-z0-9_-]{0,31}$ ]] || die "invalid slug '${1:-}'" "use 1-32 of [a-z0-9_-], e.g. auth-refresh"
  SLUG=$1; local base=$ROOT r
  if [ -z "$base" ]; then r=$(main_repo "${2:-.}") || die "not in a git repository" "run flow.sh inside the repository, or set TWO_BRAIN_FLOW_ROOT"; base=$r/.claude/flow; fi
  RUN="$base/$SLUG"; S="$RUN/state.json"
}
load() { use "${1:-}"; [ -f "$S" ] || die "no run '$SLUG'" "flow.sh init $SLUG [repo]"; }
st() { jq -r "$1" "$S"; }
upd() { local t="$S.tmp.$$"; jq "$@" "$S" > "$t" && mv "$t" "$S" || die "state update failed"; }
# disclose=true events are copied into the PR body: substitutions and lost coverage are never silent.
event() { upd --arg m "$1" --arg t "$(date -u +%FT%TZ)" --argjson d "${2:-false}" '.events += [{t:$t,msg:$m,disclose:$d}]'; log "$1"; }
need_hc() {
  [ -n "${HC_TERMINAL_ID:-}" ] && [ "${HERDR_ENV:-}" != 1 ] && command -v hc >/dev/null ||
    die "not inside Herdr GUI (HC_TERMINAL_ID unset, HERDR_ENV=1, or hc missing)" "run this session in a Herdr GUI terminal"
}
term() { echo "tf-codex-$HC_TERMINAL_ID"; }
tag() { echo "$(st .kind)$(st ".$(st .kind)_round")"; }

# --- backends -----------------------------------------------------------------------
set_backend() { upd --arg b "$1" --arg s "$2" --arg d "$3" --argjson m "$4" '.backends[$b]={state:$s,detail:$d,marked:$m}'; }

probe() { # never invents a quota: codex reports none, so an installed codex is UNKNOWN
  # circuit breaker: a failure the lead marked stays for the run; only a rate limit is retried
  [ "$(st .backends.codex.marked)" = true ] && [ "$(st .backends.codex.state)" != RATE_LIMITED ] && return 0
  if command -v codex >/dev/null; then set_backend codex UNKNOWN "installed; quota not read from this CLI" false
  else set_backend codex UNAVAILABLE "not installed" false; fi
}
eligible() { case $(st .backends.codex.state) in AVAILABLE|UNKNOWN) return 0;; esac; return 1; }

# --- terminals ----------------------------------------------------------------------
drop_terminal() { # only a terminal this session started under this skill's label
  local j addr rc; j=$(hc get "$1" --json 2>/dev/null); rc=$?
  [ "$rc" = 3 ] && return 0   # not_found
  [ "$rc" = 0 ] || die "cannot query terminal '$1' (hc exit $rc): it may still be running" "if hc reports a read-only file system, rerun this command outside the Bash sandbox"
  # $2 = own: the name is shared by every run of this session, so leave another run's reviewer alone
  [ "${2:-}" = own ] && jq -e --arg me "$HC_TERMINAL_ID" --arg r "$SLUG" '.parent == $me and .labels.owner == "two-brain-flow" and .labels.run != $r' <<<"$j" >/dev/null && return 0
  addr=$(jq -r --arg me "$HC_TERMINAL_ID" 'select(.parent == $me and .labels.owner == "two-brain-flow") | .address' <<<"$j")
  [ -n "$addr" ] || die "terminal '$1' exists but this session did not start it" "leave it alone and tell the user"
  hc kill "$addr" >/dev/null 2>&1; hc rm "$addr" >/dev/null 2>&1
  hc get "$1" --json >/dev/null 2>&1; [ $? = 3 ] || die "terminal '$1' did not close" "close it in the Herdr GUI"
  return 0
}
drop_all() { # best effort, but never claims a terminal closed when it could not check
  [ -n "${HC_TERMINAL_ID:-}" ] || return 0
  (drop_terminal "$(term)" own) && return 0
  log "the reviewer terminal may still be open: check hc ls --label run=$SLUG"; return 1
}

write_prompt() { # Paths, not pastes. One reviewer, so it covers both lenses.
  local kind t repo f lens target ready; kind=$(st .kind); t=$(tag); repo=$(st .repo); f="$RUN/prompt-$t.md"
  lens="You are the only independent reviewer, so cover both lenses. Correctness: algorithms and numerics, boundary conditions, failure modes and error handling, regression risk, missing tests. Structure and contracts: type and state invariants, API and interface contracts, callers and module boundaries, configuration assumptions, plan-to-code parity, simpler alternatives."
  if [ "$kind" = plan ]; then
    target="Challenge the implementation plan at $RUN/plan.md against the request at $RUN/request.md. Repository: $repo. Look for wrong assumptions, missing edge cases, missing tests, and a simpler approach."
    ready="the request and the plan are ready for implementation"
  else
    target="Review the diff at $RUN/diff.patch (base $(st .base_sha)) against the plan at $RUN/plan.md. Worktree: $(st .worktree). Test log: $RUN/test.log. Read worktree files only where the diff alone cannot settle a point."
    ready="the implementation is complete, correct and accurate against the plan"
  fi
  {
    echo "You are an adversarial reviewer of a frozen target. Work strictly READ-ONLY: do not edit, create or delete files, do not run git commands that change state, do not run tests or builds, do not start subagents, worktrees or threads, and do not use web or MCP tools. Stay inside the repository and $RUN. Do not open or quote secret files (.env*, *.env, secrets/, *credential*, .netrc, id_rsa*, id_ed25519*, *.pem, *.key, *.p12, *.pfx)."
    echo; echo "$target"; echo; echo "$lens"
    [ -s "$RUN/verdicts.md" ] && { echo; echo "The lead's rulings on earlier rounds are in $RUN/verdicts.md. For a finding ruled rejected, accept the ruling or dispute it with new evidence; do not repeat it unchanged."; }
    echo
    echo "Start your reply with one line holding the words BEGIN, FINDINGS and the tag $t, joined by underscores."
    echo "Report at most 10 findings, most severe first, one line each:"
    echo "[blocker|major|minor] file:line — claim — reproduction command or proof — proposed fix"
    echo "Report only what you can point to. If you find nothing, say so and list what you checked."
    echo "After the findings, write one line that is exactly 'VERDICT: READY' if $ready with no blocker or major finding open, otherwise exactly 'VERDICT: NOT_READY'. Do not soften it: READY is your own sign-off."
    echo "End your reply with one line holding the words END, FINDINGS and the tag $t, joined by underscores."
  } > "$f"
  echo "$f"
}

launch() { # $1 prompt file. Every flag is explained in two-brain-gui/references/launch-flags.md
  local p=$1 name cwd json s; need_hc; name=$(term); drop_terminal "$name"
  cwd=$(st .worktree); { [ "$(st .kind)" = plan ] || [ -z "$cwd" ]; } && cwd=$(st .repo)
  json=$(codex mcp list --json) && jq -es 'length == 1 and (.[0] | type == "array" and all(.[]; .name | type == "string"))' <<<"$json" >/dev/null ||
    die "cannot read the codex MCP server list: codex not started"
  local cmd=(codex --no-daemon --sandbox read-only --ask-for-approval never --no-alt-screen -c 'web_search="disabled"')
  for s in hooks apps plugins browser_use browser_use_external computer_use in_app_browser image_generation; do cmd+=(--disable "$s"); done
  for s in $(jq -r '.[].name' <<<"$json"); do
    case $s in *[!A-Za-z0-9_-]*) die "unsafe MCP server name: $s";; esac
    cmd+=(-c "mcp_servers.$s.enabled=false")
  done
  cmd+=("$(cat "$p")")
  hc run --bg --name "$name" --label owner=two-brain-flow --label "run=$SLUG" --cwd "$cwd" env "PATH=$PATH" "${cmd[@]}" >/dev/null ||
    die "launch failed for codex" "if hc reports a read-only file system, rerun this command outside the Bash sandbox"
  log "started $name"
}

# --- commands -----------------------------------------------------------------------
cmd_init() {
  local repo; use "${1:-}" "${2:-.}"; repo=$(main_repo "${2:-.}") || die "not a git repository: ${2:-.}"
  [ -f "$S" ] && die "run '$SLUG' already exists" "flow.sh status $SLUG, or pick another slug"
  [ -n "$ROOT" ] || hide "$repo" .claude/flow
  mkdir -p "$(dirname "$RUN")" && (umask 077; mkdir "$RUN") || die "cannot create $RUN"
  jq -n --arg slug "$SLUG" --arg repo "$repo" --arg run "$RUN" '{slug:$slug, repo:$repo, run:$run, worktree:"", branch:"", base:"", base_sha:"",
    plan_round:0, code_round:0, kind:"", frozen:"", open:false, reviewers:{}, collected:[], verdicts:{}, void:false,
    backends:{}, rulings:[], tested:null, pr:"", events:[]}' > "$S"
  echo "$RUN"
}

# what is uncommitted or untracked; a git failure or a setting that hides untracked files never reads as clean
tree_state() { git -C "$1" status --porcelain --untracked-files=normal || echo "?? git status failed in $1"; }
plan_id() { sha256sum "$RUN/request.md" "$RUN/plan.md" | cut -d' ' -f1 | sha256sum | cut -d' ' -f1; }   # the prompt asks about both files

freeze() { # $1 kind; prints the frozen id
  if [ "$1" = plan ]; then
    [ -s "$RUN/plan.md" ] && [ -s "$RUN/request.md" ] || die "need $RUN/request.md and $RUN/plan.md"
    plan_id; return
  fi
  local wt base head p all sent skipped; wt=$(st .worktree); base=$(st .base_sha)
  [ -d "$wt" ] || die "no worktree" "flow.sh worktree $SLUG"
  [ -z "$(tree_state "$wt")" ] || die "uncommitted or untracked files in $wt: $(tree_state "$wt" | head -n 5 | tr '\n' ' ')" "commit them (reviewers get the committed diff), or add test caches and build output to .gitignore"
  head=$(git -C "$wt" rev-parse HEAD); [ "$head" != "$base" ] || die "no commits on $(st .branch) yet"
  local ex=(); for p in '.env*' '*.env' 'secrets/**' 'secrets.y*ml' 'secrets.toml' 'secrets.json' 'secrets.ini' \
    '*credential*' '*credential*/**' '.netrc' 'id_rsa*' 'id_ed25519*' '*.pem' '*.key' '*.p12' '*.pfx'; do ex+=(":(exclude,glob,icase)**/$p"); done
  git -C "$wt" diff "$base...$head" -- . "${ex[@]}" > "$RUN/diff.patch" || die "cannot write $RUN/diff.patch: an older patch must not pass for this round's"
  all=$(git -C "$wt" diff --name-only "$base...$head") && sent=$(git -C "$wt" diff --name-only "$base...$head" -- . "${ex[@]}") || die "cannot list the changed files"
  all=$(sort <<<"$all"); sent=$(sort <<<"$sent")
  skipped=$(comm -23 <(echo "$all") <(echo "$sent") | tr '\n' ' ')
  [ -s "$RUN/diff.patch" ] || die "the diff is empty after secret-file exclusions: nothing to send"
  [ -n "${skipped// /}" ] && event "not reviewed (secret-like names, kept from providers): $skipped" true
  echo "$head"
}

cmd_round() {
  load "${1:-}"; local kind=${2:-} n max frozen
  case $kind in plan) max=$MAX_PLAN;; code) max=$MAX_CODE;; *) die "round kind must be plan or code";; esac
  [ "$(st .open)" = true ] && die "a round is still open" "collect it, then: flow.sh rule $SLUG clean|blocking"
  n=$(( $(st ".${kind}_round") + 1 ))
  [ "$n" -gt "$max" ] && { log "$kind round cap ($max) reached: this is the user's decision, not another round"; exit 2; }
  frozen=$(freeze "$kind") || exit 1
  probe
  if ! eligible; then
    event "codex cannot review ($(st .backends.codex.state): $(st .backends.codex.detail)): paused, there is no independent reviewer" true
    exit 3
  fi
  upd --arg k "$kind" --argjson n "$n" --arg f "$frozen" \
    '.kind=$k | .[$k+"_round"]=$n | .frozen=$f | .reviewers={reviewer:"codex"} | .collected=[] | .verdicts={} | .void=false | .open=true'
  event "$kind round $n: reviewer codex"
  echo codex
}

cmd_dispatch() {
  load "${1:-}"; need_hc; [ "$(st .open)" = true ] || die "no open round" "flow.sh round $SLUG plan|code"
  [ "$(st '.reviewers|length')" = 1 ] || die "codex was marked failed in this round" "flow.sh rule $SLUG blocking, then a new round once codex is back"
  launch "$(write_prompt)"
  echo "$(term)  wait: hc wait $(term) --output END_FINDINGS_$(tag) --timeout 100"
}

check_frozen() {
  local now
  if [ "$(st .kind)" = plan ]; then now=$(plan_id)
  else now=$(git -C "$(st .worktree)" rev-parse HEAD); [ -z "$(tree_state "$(st .worktree)")" ] || now="$now+dirty"; fi
  [ "$now" = "$(st .frozen)" ]
}

cmd_collect() {
  load "${1:-}"; need_hc; local b=codex t screen block out v
  [ "$(st .open)" = true ] || die "no open round"
  [ "$(st '.reviewers|length')" = 1 ] || die "codex was marked failed in this round: there is nothing to collect"
  # the terminal name is per session, not per run: another run's reply must never pass for this one
  hc get "$(term)" --json 2>/dev/null | jq -e --arg me "$HC_TERMINAL_ID" --arg r "$SLUG" '.parent == $me and .labels.owner == "two-brain-flow" and .labels.run == $r' >/dev/null ||
    die "$(term) was not dispatched for this run: its screen is not this round's review" "flow.sh dispatch $SLUG"
  t=$(tag); screen=$(hc read "$(term)" --lines "$READ_LINES") || die "cannot read $(term)"
  # the last complete BEGIN..END pair for this round's tag; anything less is not a review
  block=$(awk -v b="BEGIN_FINDINGS_$t" -v e="END_FINDINGS_$t" '
    index($0, b) { buf = ""; on = 1; next }
    on && index($0, e) { last = buf; got = 1; on = 0; next }
    on { buf = buf $0 "\n" }
    END { if (got) printf "%s", last; else exit 1 }' <<<"$screen") && [ -n "$block" ] ||
    { log "$b: reply incomplete (no BEGIN/END_FINDINGS_$t pair). An incomplete review is not an approval: wait again, read the screen, or mark codex failed."; exit 1; }
  # the reviewer's own sign-off: the last line that is exactly a verdict (TUI bullets and padding stripped)
  v=$(sed -e 's/^[^A-Z]*//' -e 's/[[:space:]]*$//' <<<"$block" | grep -x -E 'VERDICT: (READY|NOT_READY)' | tail -n1)
  [ -n "$v" ] || { log "$b: findings present but no 'VERDICT: READY|NOT_READY' line. Without its sign-off the review is incomplete: ask it to repeat the reply in the required format."; exit 1; }
  out="$RUN/$t-$b.md"; printf '%s' "$block" > "$out"
  upd --arg b "$b" --arg v "${v#VERDICT: }" '.collected = (.collected + [$b] | unique) | .verdicts[$b]=$v'
  check_frozen || { upd '.void=true'; event "target changed while $b reviewed it (a reviewer wrote, or the lead edited early): round is void" true; echo "$out  ${v}"; exit 4; }
  echo "$out  ${v}"
}

cmd_mark() { # the lead's reading of codex's state. A failure in an open round discards the partial review.
  load "${1:-}"; local s=${2:-} why=${3:-} m=true
  [[ "$s" =~ ^[A-Z_]+$ ]] || die "unknown state '$s'" "one of: AVAILABLE UNKNOWN $FAIL_STATES"
  case " AVAILABLE UNKNOWN $FAIL_STATES " in *" $s "*) ;; *) die "unknown state '$s'" "one of: AVAILABLE UNKNOWN $FAIL_STATES";; esac
  case $s in AVAILABLE|UNKNOWN) m=false;; esac
  set_backend codex "$s" "${why:-set by the lead}" "$m"
  if [ "$m" = true ] && [ "$(st .open)" = true ]; then
    upd '.collected=[] | .verdicts={} | .reviewers={}'; rm -f "$RUN/$(tag)-codex.md"   # never counted, never inherited
    [ -n "${HC_TERMINAL_ID:-}" ] && (drop_terminal "$(term)" own)
    event "$(tag): codex $s${why:+ ($why)}; no independent reviewer this round" true
    echo "no reviewer left: flow.sh rule $SLUG blocking, then a new round once codex is back"
  else event "codex marked $s${why:+: $why}"; fi
}

cmd_rule() {
  load "${1:-}"; local v=${2:-} kind n
  case $v in clean|blocking) ;; *) die "ruling must be clean or blocking";; esac
  [ "$(st .open)" = true ] || die "no open round to rule"
  [ "$v" = clean ] && [ "$(st '.collected|length')" = 0 ] && die "codex did not reply this round: that is not a clean round" "wait and collect, or rule blocking and tell the user that the round had no review"
  if [ "$v" = clean ]; then   # clean = the lead (this call) and every reviewer of the round say READY
    local missing notready
    missing=$(st '[.reviewers[]] - .collected | join(", ")'); notready=$(st '[.verdicts|to_entries[]|select(.value!="READY")|.key]|join(", ")')
    [ -z "$missing" ] || die "no complete reply yet from: $missing" "collect it, or mark codex failed if it cannot finish"
    [ -z "$notready" ] || die "not ready according to: $notready" "rule blocking; fix the confirmed findings, record rejected ones with reasons in $RUN/verdicts.md, and run another round"
  fi
  [ "$v" = clean ] && ! check_frozen && upd '.void=true'   # seen once, void for good: putting the target back does not undo it
  [ "$v" = clean ] && [ "$(st '.void // false')" = true ] && die "the target changed during the round: it cannot be ruled clean" "flow.sh rule $SLUG blocking, then run another round"
  kind=$(st .kind); n=$(st ".${kind}_round")
  upd --arg v "$v" --arg note "${3:-}" '.rulings += [{kind:.kind, round:.[.kind+"_round"], verdict:$v, reviewers:.collected, verdicts:.verdicts, frozen:.frozen, note:$note}] | .open=false'
  log "$kind round $n ruled $v (reviewers heard: $(st '.rulings|last|.reviewers|join(", ")'))"
  [ "$v" = blocking ] && [ "$n" -ge "$([ "$kind" = plan ] && echo "$MAX_PLAN" || echo "$MAX_CODE")" ] && log "cap reached: list the open items for the user and stop"
  return 0
}

cmd_worktree() {
  load "${1:-}"; local repo base wt
  local why=""
  if [ "$(st '[.rulings[]|select(.kind=="plan")]|last|.verdict // ""')" != clean ]; then why="the plan has no clean ruling"
  elif [ "$(plan_id)" != "$(st '[.rulings[]|select(.kind=="plan")]|last|.frozen')" ]; then why="request.md or plan.md changed after the plan was signed off"; fi
  [ -z "$why" ] || grep -qF "building on a plan without a clean" "$S" || { # asked for and disclosed once
    [ "${2:-}" = --unreviewed-plan ] || die "$why" "finish a plan round, or pass --unreviewed-plan if the user chose to build anyway"
    event "building on a plan without a clean cross-model review (user's decision)" true
  }
  wt=$(st .worktree)
  if [ -n "$wt" ]; then # already created: return it, putting it back on the kept branch if clean removed it
    [ -d "$wt" ] || git -C "$(st .repo)" worktree add "$wt" "$(st .branch)" >&2 ||
      die "cannot put the worktree back on $(st .branch)" "inside the Bash sandbox .git/worktrees is read-only: rerun this command outside it"
    echo "$wt"; return 0
  fi
  repo=$(st .repo)
  if git -C "$repo" remote get-url origin >/dev/null 2>&1; then
    git -C "$repo" fetch origin >&2 || die "git fetch failed" "a stale base gives a diff nobody should review"
    base=$(git -C "$repo" symbolic-ref --quiet --short refs/remotes/origin/HEAD 2>/dev/null) ||
      { base=""; for b in main master; do git -C "$repo" rev-parse --verify --quiet "origin/$b^{commit}" >/dev/null && { base="origin/$b"; break; }; done; }
    [ -n "$base" ] || die "cannot tell what to branch from" "git -C $repo remote set-head origin --auto"
  else base=$(git -C "$repo" symbolic-ref --quiet --short HEAD) || die "detached HEAD and no origin: no base branch"; fi
  hide "$repo" .claude/worktrees
  wt="$repo/.claude/worktrees/flow-$SLUG"
  git -C "$repo" worktree add -b "flow/$SLUG" "$wt" "$base" >&2 ||
    die "git worktree add failed" "inside the Bash sandbox .git/worktrees is read-only: rerun this command outside it"
  upd --arg wt "$wt" --arg b "flow/$SLUG" --arg base "$base" --arg sha "$(git -C "$wt" rev-parse HEAD)" '.worktree=$wt | .branch=$b | .base=$base | .base_sha=$sha'
  echo "$wt"
}

cmd_tested() {
  load "${1:-}"; shift; [ $# -gt 0 ] || die "give the test command" "flow.sh tested $SLUG uv run pytest"
  local wt rc h0; wt=$(st .worktree); [ -d "$wt" ] || die "no worktree"; h0=$(git -C "$wt" rev-parse HEAD)
  [ -z "$(tree_state "$wt")" ] || die "uncommitted or untracked files in $wt: the tests would not run on the commit that ships" "commit them, or add test caches and build output to .gitignore"
  # one argument is a shell line; several are run as given
  (cd "$wt" && if [ $# -eq 1 ]; then bash -c "$1"; else "$@"; fi) > "$RUN/test.log" 2>&1; rc=$?
  # a run that cannot be tied to one commit also clears an older pass
  [ "$(git -C "$wt" rev-parse HEAD)" = "$h0" ] || { upd '.tested=null'; die "HEAD moved during the test run: the result belongs to no commit" "rerun flow.sh tested $SLUG <test command>"; }
  [ -z "$(tree_state "$wt")" ] || { upd '.tested=null'; die "the test run changed or left files in $wt: the result belongs to no commit" "make the tests leave the tree alone, or add their output to .gitignore"; }
  upd --argjson rc "$rc" --arg h "$h0" --arg c "$*" '.tested={rc:$rc, head:$h, cmd:$c}'
  tail -n 5 "$RUN/test.log"; log "tests exited $rc (full log: $RUN/test.log)"; return "$rc"
}

forge() { # github or gitlab, from TWO_BRAIN_FLOW_FORGE or the origin URL
  local f=${TWO_BRAIN_FLOW_FORGE:-}
  [ -n "$f" ] || case $(git -C "$(st .repo)" remote get-url origin 2>/dev/null) in
    /*|./*|../*|~*|file://*) die "origin is a local path: there is no GitHub or GitLab to open a pull request on" "push the branch $(st .branch) yourself, or set TWO_BRAIN_FLOW_FORGE if origin mirrors a real host";;
    *gitlab*) f=gitlab;;
    *) f=github;; esac
  case $f in github) command -v gh >/dev/null || die "gh is not installed";; gitlab) command -v glab >/dev/null || die "glab is not installed";;
    *) die "TWO_BRAIN_FLOW_FORGE must be github or gitlab";; esac
  echo "$f"
}

deliverable() { # shared gates for ship and push; prints HEAD
  local wt head; wt=$(st .worktree); [ -d "$wt" ] || die "no worktree"
  [ "$(st .open)" = true ] && die "a review round is still open"
  [ -z "$(tree_state "$wt")" ] || die "uncommitted changes in $wt"
  # ship and push send the branch, so the checked HEAD must be that branch
  [ "$(git -C "$wt" symbolic-ref -q --short HEAD)" = "$(st .branch)" ] || die "the worktree is not on $(st .branch)" "git -C $wt switch $(st .branch)"
  head=$(git -C "$wt" rev-parse HEAD)
  [ "$(st '.tested.rc // 1')" = 0 ] && [ "$(st '.tested.head // ""')" = "$head" ] || die "no passing test run recorded at $head" "flow.sh tested $SLUG <test command>"
  [ -s "$RUN/pr-body.md" ] || die "write $RUN/pr-body.md first"
  echo "$head"
}

write_body() { # $1 HEAD. The description always carries what was and was not independently reviewed.
  local after; after=$(git -C "$(st .worktree)" rev-list --count "$(st '[.rulings[]|select(.kind=="code" and .verdict=="clean")]|last|.frozen')..$1")
  { cat "$RUN/pr-body.md"; echo; echo "## Review coverage"; echo
    echo "- reviewer: Codex only, read-only (its model is whatever its own configuration names; not checked here); Claude led and wrote the change"
    jq -r '.rulings[] | "- \(.kind) round \(.round): \(.verdict); reviewer sign-offs: \(if (.verdicts|length)>0 then [.verdicts|to_entries[]|"\(.key) \(.value)"]|join(", ") else "none" end)"' "$S"
    jq -r '.events[] | select(.disclose) | "- \(.msg)"' "$S"
    echo "- commits after the last cross-model reviewed commit: $after"
    echo "- tests: \`$(st .tested.cmd)\` passed at $1"
  } > "$RUN/pr-body.final.md"
}

cmd_ship() {
  load "${1:-}"; shift; local draft=--draft; [ "${1:-}" = --ready ] && { draft=""; shift; }
  local title=${1:-} wt head branch base_branch out url fg
  [ -n "$title" ] || die "give the PR title" "flow.sh ship $SLUG \"feat: ...\""
  [ "$(st '[.rulings[]|select(.kind=="code")]|last|.verdict // ""')" = clean ] || die "the last code review round is not ruled clean" "never ship over an open finding: fix and re-review, or ask the user"
  head=$(deliverable) || exit 1; wt=$(st .worktree); branch=$(st .branch)
  [ "$head" = "$(st '[.rulings[]|select(.kind=="code")]|last|.frozen')" ] || die "HEAD has commits the reviewers never signed off" "flow.sh round $SLUG code"
  fg=$(forge) || exit 1; write_body "$head"
  git -C "$wt" remote get-url origin >/dev/null 2>&1 || die "the repository has no 'origin' remote: nothing to push to" "add one, or deliver the branch $branch by hand"
  base_branch=$(st .base); base_branch=${base_branch#origin/}
  git -C "$wt" push origin "$head:refs/heads/$branch" >&2 || die "push failed" "the Bash sandbox hides git credentials: rerun this command outside it"
  git -C "$wt" branch -q --set-upstream-to="origin/$branch" "$branch" >&2 || log "pushed, but $branch does not track origin/$branch"
  event "pushed $head to origin/$branch"
  if [ "$fg" = github ]; then
    out=$(cd "$wt" && gh pr create $draft --head "$branch" --base "$base_branch" --title "$title" --body-file "$RUN/pr-body.final.md" 2>&1) ||
      { [[ "$out" == *"already exists"* ]] || { drop_all || true; die "could not open the PR: $out" "the branch is pushed; rerun flow.sh ship $SLUG once the host accepts it"; }; }
    url=$(cd "$wt" && gh pr view "$branch" --json url -q .url 2>/dev/null) || url=$out
  else
    out=$(cd "$wt" && glab mr create $draft --source-branch "$branch" --target-branch "$base_branch" --title "$title" --description "$(cat "$RUN/pr-body.final.md")" --yes 2>&1) ||
      { [[ "$out" == *"already exists"* ]] || { drop_all || true; die "could not open the MR: $out" "the branch is pushed; rerun flow.sh ship $SLUG once the host accepts it"; }; }
    url=$(grep -o 'https://[^[:space:]]*' <<<"$out" | head -n1); [ -n "$url" ] || url="merge request for $branch (glab mr view $branch)"   # shortcut: URL scraped from glab's output, use its JSON once the installed glab has it
  fi
  upd --arg u "$url" '.pr=$u'; drop_all || true
  echo "$url"
}

cmd_push() { # fixes made after the PR/MR was opened (e.g. from /dev-suite:review-pr)
  load "${1:-}"; local head wt branch fg
  [ -n "$(st .pr)" ] || die "nothing shipped yet" "flow.sh ship $SLUG \"<title>\""
  head=$(deliverable) || exit 1; wt=$(st .worktree); branch=$(st .branch); fg=$(forge) || exit 1; write_body "$head"
  git -C "$wt" push origin "$head:refs/heads/$branch" >&2 || die "push failed" "the Bash sandbox hides git credentials: rerun this command outside it"
  if [ "$fg" = github ]; then (cd "$wt" && gh pr edit "$branch" --body-file "$RUN/pr-body.final.md" >/dev/null)
  else (cd "$wt" && glab mr update "$branch" --description "$(cat "$RUN/pr-body.final.md")" >/dev/null); fi ||
    log "pushed, but the description was not refreshed: paste $RUN/pr-body.final.md by hand"
  st .pr
}

cmd_clean() {
  load "${1:-}"; local wt closed="closed the reviewer terminal and "; drop_all || closed=""; wt=$(st .worktree)
  if [ -n "$wt" ] && [ -d "$wt" ]; then
    git -C "$(st .repo)" worktree remove "$wt" >&2 || die "worktree not removed (uncommitted work?)" "commit or discard it yourself, then rerun"
    git -C "$(st .repo)" worktree prune
  fi
  log "${closed}removed the worktree; branch $(st .branch) and $RUN are kept"
}

cmd_status() {
  load "${1:-}"
  jq -r '"run \(.slug)  repo \(.repo)\nworktree \(.worktree) (\(.branch) from \(.base))\nrounds: plan \(.plan_round), code \(.code_round); open: \(.open) \(.kind) \(.reviewers|tostring)\nbackends: " + ([.backends|to_entries[]|"\(.key)=\(.value.state) [\(.value.detail)]"]|join("; ")) +
    "\nrulings: " + ([.rulings[]|"\(.kind)\(.round)=\(.verdict)"]|join(" ")) + "\ntested: \(.tested|tostring)\npr: \(.pr)\nevents:\n" + ([.events[]|"  \(.t) \(.msg)"]|join("\n"))' "$S"
}

command -v jq >/dev/null || die "jq is not installed"
c=${1:-}; [ $# -gt 0 ] && shift
case $c in
  init|round|dispatch|collect|rule|worktree|tested|ship|push|mark|clean|status) "cmd_$c" "$@";;
  *) sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 1;;
esac
