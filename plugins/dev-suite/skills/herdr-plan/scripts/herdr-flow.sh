#!/usr/bin/env bash
# herdr-flow: deterministic state for herdr-plan and herdr-build.
# The lead (Claude) writes and builds; the roster (codex by default, plus agy and/or omp when the user
# names them) reviews read-only in terminals the transport starts. Every reviewer gets the same full lens.
# Round caps, the verdict gate, the roster and the PR gate live here, not in a prompt.
# Verdict/round discipline adapted from henrywang/herdr-workflow (MIT) and the earlier three-brain-flow skill (removed; see git history).
#
#   herdr-flow.sh init     <slug> --mode plan|build [--reviewers codex,agy,omp] [--plan FILE] [--request FILE] [repo]
#   herdr-flow.sh worktree <slug>                  branch <mode>/<slug> in <repo>/.claude/worktrees/<mode>-<slug>
#   herdr-flow.sh round    <slug> plan|task|final [title] [--reviewers a,b]   freeze, probe, pick the reviewers
#   herdr-flow.sh dispatch <slug>                  start this round's reviewers
#   herdr-flow.sh collect  <slug> <backend>        screen reply -> artifact file; prints its path and verdict
#   herdr-flow.sh failover <slug> <backend> <STATE> [reason]   drop a reviewer that cannot finish (never replaced)
#   herdr-flow.sh rule     <slug> clean|blocking [note]        close the round with the lead's ruling
#   herdr-flow.sh tested   <slug> <command...>     build: run tests in the worktree, record rc + commit
#   herdr-flow.sh ship     <slug> [--ready] <title>   gates, push, draft PR (GitHub) or MR (GitLab); never merges
#   herdr-flow.sh push     <slug>                  after PR-review fixes: gates, push, refresh the description
#   herdr-flow.sh mark     <slug> <backend> <STATE> [reason]   user override of a backend's state
#   herdr-flow.sh clean    <slug>                  close own terminals, remove the worktree
#   herdr-flow.sh status   <slug>
#   herdr-flow.sh next     <slug>                  what happens next: WAIT, ACT, or STOP-USER (STOP-USER is where the loop hands back to the user)
#
# plan mode reviews the docs/superpowers/ commits of the worktree; build mode reviews one task at a time
# (task_base..HEAD, advanced on each clean ruling) and optionally the whole branch ("final").
# Exit codes: 0 ok · 1 error/incomplete · 2 round cap · 3 no qualified reviewer · 4 target moved.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CFG="${HERDR_FLOW_CONFIG:-$HOME/.config/herdr-flow/env}"   # KEY=value lines; explicit env wins
# shellcheck disable=SC1090
[ -f "$CFG" ] && { _saved=$(export -p | grep ' HERDR_FLOW_'); set -a; . "$CFG"; set +a; eval "$_saved"; }

ROOT="${HERDR_FLOW_ROOT:-}"   # default <repo>/.claude/flow, resolved per command by use(): inside the repo, git-ignored, never under .git
MAX_ROUNDS="${HERDR_FLOW_ROUNDS:-20}"                      # per scope: plan, each task, final
DISABLE=" ${HERDR_FLOW_DISABLE:-} "
LOW="${HERDR_FLOW_QUOTA_LOW:-20}"                          # percent remaining
AGY_POOL="${HERDR_FLOW_AGY_POOL:-Gemini}"                  # which `agy usage` rows count
# shellcheck disable=SC2034
AGY_MODEL="${HERDR_FLOW_AGY_MODEL:-gemini-4-neon-high}"    # pinned: agy's saved default may be a Claude model, the author's family   # used by the transport
# shellcheck disable=SC2034
OMP_MODEL="${HERDR_FLOW_OMP_MODEL:-}"   # empty: omp keeps its own default model; set a model omp has a key for when that default is gone
READ_LINES="${HERDR_FLOW_READ_LINES:-400}"
SUPPORTED="codex agy omp"
FAIL_STATES="QUOTA_EXHAUSTED RATE_LIMITED AUTH_REQUIRED UNAVAILABLE"
PLAN_DIR="docs/superpowers"

die() { echo "herdr-flow: $1" >&2; [ -n "${2:-}" ] && echo "  fix: $2" >&2
  [ -n "${S:-}" ] && [ -f "$S" ] && echo "[herdr-flow] NEXT: $(next_line 2>/dev/null)" >&2
  exit "${3:-1}"; }
log() { echo "[herdr-flow] $*" >&2; }

# Model family per backend, for diversity disclosure. omp's depends on its config.
family() { case $1 in
  codex) echo "${HERDR_FLOW_FAMILY_CODEX:-openai}";; agy) echo "${HERDR_FLOW_FAMILY_AGY:-google}";;
  omp) echo "${HERDR_FLOW_FAMILY_OMP:-unknown}";; esac; }

# The main checkout of the repository, also when called from inside one of its linked worktrees.
main_repo() { local c; c=$(git -C "$1" rev-parse --path-format=absolute --git-common-dir 2>/dev/null) || return 1
  case $c in */.git) echo "${c%/.git}";; *) git -C "$1" rev-parse --show-toplevel;; esac; }
# Keep a repo-local folder out of `git status` without touching the tracked .gitignore.
hide() { git -C "$1" check-ignore -q "$2/x" 2>/dev/null ||
  echo "/$2/" >> "$(git -C "$1" rev-parse --path-format=absolute --git-path info/exclude)" || log "could not git-ignore $2 in $1"; }

use() {
  [[ "${1:-}" =~ ^[a-z0-9][a-z0-9_-]{0,31}$ ]] || die "invalid slug '${1:-}'" "use 1-32 of [a-z0-9_-], e.g. auth-refresh"
  SLUG=$1; local base=$ROOT r
  if [ -z "$base" ]; then r=$(main_repo "${2:-.}") || die "not in a git repository" "run herdr-flow.sh inside the repository, or set HERDR_FLOW_ROOT"; base=$r/.claude/flow; fi
  RUN="$base/$SLUG"; S="$RUN/state.json"
}
load() { use "${1:-}"; [ -f "$S" ] || die "no run '$SLUG'" "herdr-flow.sh init $SLUG --mode plan|build"; }
st() { jq -r "$1" "$S"; }
upd() { local t="$S.tmp.$$"; jq "$@" "$S" > "$t" && mv "$t" "$S" || die "state update failed"; }
# disclose=true events are copied into the PR body: dropped reviewers and lost coverage are never silent.
event() { upd --arg m "$1" --arg t "$(date -u +%FT%TZ)" --argjson d "${2:-false}" '.events += [{t:$t,msg:$m,disclose:$d}]'; log "$1"; }
tag() { echo "$(st .scope)r$(st ".rounds[\"$(st .scope)\"]")"; }

# --- transport: transport-hc.sh, next to this script -------
TRANSPORT="${HERDR_FLOW_TRANSPORT:-}"
[ -n "$TRANSPORT" ] || for _t in hc herdr; do [ -f "$HERE/transport-$_t.sh" ] && { TRANSPORT=$_t; break; }; done
# shellcheck disable=SC1090
[ -f "$HERE/transport-$TRANSPORT.sh" ] && . "$HERE/transport-$TRANSPORT.sh" || die "no transport '$TRANSPORT' next to this script"

# --- backends -----------------------------------------------------------------------
set_backend() { upd --arg b "$1" --arg s "$2" --arg d "$3" --argjson m "$4" '.backends[$b]={state:$s,detail:$d,marked:$m}'; }

probe_one() { # never invents a quota: a CLI that reports none is UNKNOWN
  local b=$1 out pct
  # circuit breaker: a failure the lead marked stays for the run; only a rate limit is retried
  [ "$(st ".backends.$b.marked // false")" = true ] && [ "$(st ".backends.$b.state")" != RATE_LIMITED ] && return
  if [[ "$DISABLE" == *" $b "* ]]; then set_backend "$b" UNAVAILABLE "disabled by HERDR_FLOW_DISABLE" false
  elif ! command -v "$b" >/dev/null; then set_backend "$b" UNAVAILABLE "not installed" false
  elif [ "$b" = agy ]; then
    out=$(agy usage 2>/dev/null) || out=""
    pct=$(awk -F'\t' -v p="$AGY_POOL" '$1 ~ p { gsub(/%/,"",$3); if ($3 ~ /^[0-9]+$/ && (m == "" || $3+0 < m)) m = $3+0 } END { print m }' <<<"$out")
    if [ -z "$pct" ]; then set_backend agy UNKNOWN "agy usage gave no '$AGY_POOL' rows" false
    elif [ "$pct" -eq 0 ]; then set_backend agy QUOTA_EXHAUSTED "$AGY_POOL: 0% remaining" false
    elif [ "$pct" -lt "$LOW" ]; then set_backend agy QUOTA_LOW "$AGY_POOL: ${pct}% remaining" false
    else set_backend agy AVAILABLE "$AGY_POOL: ${pct}% remaining" false; fi
  else set_backend "$b" UNKNOWN "installed; quota not read from this CLI" false   # shortcut: codex/omp quota unparsed, add when a stable usage format exists
  fi
}
usable() { case $(st ".backends.$1.state") in AVAILABLE|UNKNOWN|QUOTA_LOW) return 0;; *) return 1;; esac; }

valid_roster() { # $1 = comma list; prints it space-separated, or dies
  local b out=""; [ -n "$1" ] || die "empty reviewer list"
  for b in ${1//,/ }; do
    case " $SUPPORTED " in *" $b "*) ;; *) die "reviewer '$b' is not supported yet" "supported: ${SUPPORTED// /, }";; esac
    case " $out " in *" $b "*) ;; *) out="$out $b";; esac
  done
  echo "${out# }"
}

diversity_notes() { # one disclosure per reviewer whose independence from the others or the lead is unverified
  local b f seen=" anthropic "
  for b in $1; do f=$(family "$b")
    if [ "$f" = unknown ]; then event "$(tag): $b's model family is not configured (HERDR_FLOW_FAMILY_$(echo "$b" | tr a-z A-Z)); its independence is unverified" true
    elif [[ "$seen" == *" $f "* ]]; then event "$(tag): $b runs a '$f' model, the same family as another participant; reduced model diversity" true; fi
    seen="$seen$f "
  done
}

drop_all() { # best effort, but never claims a terminal closed when it could not check
  local b bad=0
  for b in $SUPPORTED; do (tp_drop "$(tp_term "$b")" own) || bad=1; done
  [ "$bad" = 0 ] || log "some reviewer terminals may still be open: $(tp_list_hint)"
  return "$bad"
}

write_prompt() { # $1 backend. Paths, not pastes; the same contract and lens for every reviewer.
  local b=$1 scope t repo f target ready wt plan title; scope=$(st .scope); t=$(tag); repo=$(st .repo); wt=$(st .worktree); f="$RUN/prompt-$t-$b.md"
  plan="$RUN/plan.md"; title=$(st .task_title)
  case $scope in
    plan) target="Challenge the spec and the implementation plan committed under $PLAN_DIR/ in the worktree $wt (the diff is $RUN/diff.patch, base $(st .base_sha)). The request, if any, is at $RUN/request.md. Look for wrong assumptions, missing edge cases, gaps between spec and plan, missing tests, vague steps and a simpler approach."
          ready="the spec and the plan are complete, correct and ready for implementation";;
    final) target="Review the whole branch diff at $RUN/diff.patch (base $(st .base_sha)) against the plan at $plan. Worktree: $wt. Test log: $RUN/test.log. Read worktree files only where the diff alone cannot settle a point."
           ready="the implementation is complete, correct and accurate against the plan";;
    *) target="Review the diff at $RUN/diff.patch against the plan at $plan. It covers ONE task only: \"$title\" (base $(st .task_base)); ignore the rest of the plan except for context. Worktree: $wt. Test log: $RUN/test.log. Read worktree files only where the diff alone cannot settle a point."
       ready="this task's implementation is complete, correct and accurate against the plan";;
  esac
  {
    echo "You are an adversarial reviewer of a frozen target. Work strictly READ-ONLY: do not edit, create or delete files, do not run git commands that change state, do not run tests or builds, do not start subagents, worktrees or threads, and do not use web or MCP tools. Stay inside the repository $repo and $RUN. Do not open or quote secret files (.env*, *.env, secrets/, *credential*, .netrc, id_rsa*, id_ed25519*, *.pem, *.key, *.p12, *.pfx)."
    echo; echo "$target"
    { [ "$scope" != plan ] && [ -s "$RUN/request.md" ]; } && echo "The spec this plan implements is at $RUN/request.md."
    echo
    echo "You review the whole target on your own; assume no one else is looking at any part of it. Cover correctness (algorithms and numerics, boundary conditions, failure modes and error handling, regression risk, missing tests) and structure and contracts (type and state invariants, API and interface contracts, callers and module boundaries, configuration assumptions, plan-to-code parity, simpler alternatives)."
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

# --- commands -----------------------------------------------------------------------
cmd_init() {
  local slug=${1:-} mode="" rev=codex plan="" req="" repo=. roster; shift || true
  while [ $# -gt 0 ]; do case $1 in
    --mode) mode=${2:-}; shift 2;; --reviewers) rev=${2:-}; shift 2;; --plan) plan=${2:-}; shift 2;; --request) req=${2:-}; shift 2;;
    -*) die "unknown option $1";; *) repo=$1; shift;; esac; done
  case $mode in plan|build) ;; *) die "--mode plan|build is required";; esac
  [ "$mode" = build ] && { [ -s "$plan" ] || die "build mode needs --plan FILE (the plan to implement)" "herdr-flow.sh init $slug --mode build --plan docs/superpowers/plans/<plan>.md"; }
  roster=$(valid_roster "$rev") || exit 1
  use "$slug" "$repo"; repo=$(main_repo "$repo") || die "not a git repository: $repo"
  [ -f "$S" ] && die "run '$SLUG' already exists" "herdr-flow.sh status $SLUG, or pick another slug"
  [ -n "$ROOT" ] || hide "$repo" .claude/flow
  mkdir -p "$(dirname "$RUN")" && (umask 077; mkdir "$RUN") || die "cannot create $RUN"
  jq -n --arg slug "$SLUG" --arg repo "$repo" --arg run "$RUN" --arg mode "$mode" --arg roster "$roster" \
    '{slug:$slug, repo:$repo, run:$run, mode:$mode, roster:($roster|split(" ")), worktree:"", branch:"", base:"", base_sha:"",
      scope:"", rounds:{}, task_n:1, task_base:"", task_title:"", tasks:[], frozen:"", open:false, reviewers:[], collected:[], verdicts:{}, void:false,
      backends:{}, rulings:[], tested:null, pr:"", events:[]}' > "$S"
  [ -n "$req" ] && { cp "$req" "$RUN/request.md" || die "cannot read --request $req"; }
  if [ "$mode" = build ]; then
    cp "$plan" "$RUN/plan.md" || die "cannot read --plan $plan"
    event "plan taken as given (sha256 $(sha256sum "$RUN/plan.md" | cut -c1-12)); it was reviewed outside this run" true
  fi
  nextlog; echo "$RUN"
}

# what is uncommitted or untracked; a git failure or a setting that hides untracked files never reads as clean
tree_state() { git -C "$1" status --porcelain --untracked-files=normal || echo "?? git status failed in $1"; }

freeze() { # $1 scope; prints the frozen HEAD
  local scope=$1 wt base head p all sent skipped paths=(); wt=$(st .worktree)
  [ -d "$wt" ] || die "no worktree" "herdr-flow.sh worktree $SLUG"
  [ -z "$(tree_state "$wt")" ] || die "uncommitted or untracked files in $wt: $(tree_state "$wt" | head -n 5 | tr '\n' ' ')" "commit them (reviewers get the committed diff), or add test caches and build output to .gitignore"
  case $scope in task*) base=$(st .task_base);; *) base=$(st .base_sha);; esac
  [ "$scope" = plan ] && paths=("$PLAN_DIR")
  head=$(git -C "$wt" rev-parse HEAD)
  [ "$head" != "$base" ] || die "no new commits on $(st .branch) since ${base:0:10}" "commit the work first"
  local ex=(); for p in '.env*' '*.env' 'secrets/**' 'secrets.y*ml' 'secrets.toml' 'secrets.json' 'secrets.ini' \
    '*credential*' '*credential*/**' '.netrc' 'id_rsa*' 'id_ed25519*' '*.pem' '*.key' '*.p12' '*.pfx'; do ex+=(":(exclude,glob,icase)**/$p"); done
  git -C "$wt" diff "$base...$head" -- "${paths[@]:-.}" "${ex[@]}" > "$RUN/diff.patch" || die "cannot write $RUN/diff.patch: an older patch must not pass for this round's"
  all=$(git -C "$wt" diff --name-only "$base...$head" -- "${paths[@]:-.}") && sent=$(git -C "$wt" diff --name-only "$base...$head" -- "${paths[@]:-.}" "${ex[@]}") || die "cannot list the changed files"
  all=$(sort <<<"$all"); sent=$(sort <<<"$sent")
  skipped=$(comm -23 <(echo "$all") <(echo "$sent") | tr '\n' ' ')
  [ -s "$RUN/diff.patch" ] || die "the diff is empty$([ "$scope" = plan ] && echo " under $PLAN_DIR/ or after secret-file exclusions"): nothing to send" "$([ "$scope" = plan ] && echo "commit the spec and plan under $PLAN_DIR/specs and $PLAN_DIR/plans")"
  [ -n "${skipped// /}" ] && event "not reviewed (secret-like names, kept from providers): $skipped" true
  echo "$head"
}

cmd_round() {
  local slug=${1:-} kind=${2:-} title="" over="" scope n frozen b picked=() want; shift 2 || true
  while [ $# -gt 0 ]; do case $1 in --reviewers) over=${2:-}; shift 2;; *) title="${title:+$title }$1"; shift;; esac; done
  load "$slug"
  case "$(st .mode):$kind" in plan:plan|build:task|build:final) ;; *) die "a $(st .mode)-mode run takes round kind $([ "$(st .mode)" = plan ] && echo plan || echo "task or final"), not '$kind'";; esac
  [ "$(st .open)" = true ] && die "a round is still open" "collect it, then: herdr-flow.sh rule $SLUG clean|blocking"
  case $kind in task) scope="task$(st .task_n)";; *) scope=$kind;; esac
  if [ "$kind" = task ]; then   # a title given on a later round of the same task is ignored: the first one names it
    [ "$(st ".rounds[\"$scope\"] // 0")" = 0 ] || title=""
    [ -n "$title$(st .task_title)" ] || die "name the task" "herdr-flow.sh round $SLUG task \"<task title>\""
  fi
  n=$(( $(st ".rounds[\"$scope\"] // 0") + 1 ))
  [ "$n" -gt "$MAX_ROUNDS" ] && { log "$scope round cap ($MAX_ROUNDS) reached: this is the user's decision, not another round"; nextlog "STOP-USER send a PushNotification, list the open items and who holds which position, ask the user."; exit 2; }
  frozen=$(freeze "$scope") || exit 1
  want=$(st '.roster|join(" ")'); [ -z "$over" ] || want=$(valid_roster "$over") || exit 1
  for b in $want; do probe_one "$b"; usable "$b" && picked+=("$b"); done
  if [ "${#picked[@]}" = 0 ]; then
    event "no qualified reviewer ($(for b in $want; do printf '%s: %s, ' "$b" "$(st ".backends.$b.state")"; done | sed 's/, $//')): paused" true
    nextlog "STOP-USER no qualified reviewer: send a PushNotification and tell the user; local analysis alone is not cross-model review."; exit 3
  fi
  [ -n "$title" ] && upd --arg t "$title" '.task_title=$t'
  upd --arg s "$scope" --argjson n "$n" --arg f "$frozen" --arg r "${picked[*]}" \
    '.scope=$s | .rounds[$s]=$n | .frozen=$f | .reviewers=($r|split(" ")) | .collected=[] | .verdicts={} | .void=false | .open=true | .dispatched=false | .tries={} | .pushed=false'
  local names; names=$(IFS=+; echo "${picked[*]}" | sed 's/+/ + /g')
  if [ "${#picked[@]}" = "$(wc -w <<<"$want")" ]; then event "$scope round $n: reviewers $names"
  else event "$scope round $n: only $names available of ${want// /, } ($(for b in $want; do printf '%s %s, ' "$b" "$(st ".backends.$b.state")"; done | sed 's/, $//')); reduced coverage" true; fi
  diversity_notes "${picked[*]}"
  echo "$names"; nextlog
}

cmd_dispatch() {
  load "${1:-}"; tp_need; [ "$(st .open)" = true ] || die "no open round" "herdr-flow.sh round $SLUG plan|task|final"
  local b p
  for b in $(st '[.reviewers[]]|reverse|join(" ")'); do   # the roster is started slowest-first: agy and omp take longer to come up
    p=$(write_prompt "$b"); tp_launch "$b" "$p"
    echo "$(tp_term "$b")  $(tp_wait_hint "$b" "END_FINDINGS_$(tag)")"
  done
  upd '.dispatched=true'; nextlog
}

check_frozen() {
  local wt; wt=$(st .worktree)
  [ "$(git -C "$wt" rev-parse HEAD)" = "$(st .frozen)" ] && [ -z "$(tree_state "$wt")" ]
}

cmd_collect() {
  load "${1:-}"; tp_need; local b=${2:-} t screen block out v
  [ "$(st .open)" = true ] || die "no open round"
  grep -qx "$b" <<<"$(st '.reviewers[]')" || die "'$b' is not a reviewer in this round"
  tp_owned "$(tp_term "$b")" || die "$(tp_term "$b") was not dispatched for this run: its screen is not this round's review" "herdr-flow.sh dispatch $SLUG"
  t=$(tag); screen=$(tp_read "$(tp_term "$b")" "$READ_LINES") || die "cannot read $(tp_term "$b")"
  # the last complete BEGIN..END pair for this round's tag; anything less is not a review
  block=$(awk -v b="BEGIN_FINDINGS_$t" -v e="END_FINDINGS_$t" '
    index($0, b) { buf = ""; on = 1; next }
    on && index($0, e) { last = buf; got = 1; on = 0; next }
    on { buf = buf $0 "\n" }
    END { if (got) printf "%s", last; else exit 1 }' <<<"$screen") && [ -n "$block" ] ||
    { log "$b: reply incomplete (no BEGIN/END_FINDINGS_$t pair). An incomplete review is not an approval: wait again, read the screen, or failover."; upd --arg b "$b" '.tries[$b]=((.tries[$b] // 0)+1)'; nextlog; exit 1; }
  # the reviewer's own sign-off: the last line that is exactly a verdict (TUI bullets and padding stripped)
  v=$(sed -e 's/^[^A-Z]*//' -e 's/[[:space:]]*$//' <<<"$block" | grep -x -E 'VERDICT: (READY|NOT_READY)' | tail -n1)
  [ -n "$v" ] || { log "$b: findings present but no 'VERDICT: READY|NOT_READY' line. Without its sign-off the review is incomplete: ask it to repeat the reply in the required format."; upd --arg b "$b" '.tries[$b]=((.tries[$b] // 0)+1)'; nextlog; exit 1; }
  out="$RUN/$t-$b.md"; printf '%s' "$block" > "$out"
  upd --arg b "$b" --arg v "${v#VERDICT: }" '.collected = (.collected + [$b] | unique) | .verdicts[$b]=$v'
  check_frozen || { upd '.void=true'; event "target changed while $b reviewed it (a reviewer wrote, or the lead edited early): round is void" true; echo "$out  ${v}"; nextlog; exit 4; }
  echo "$out  ${v}"; nextlog
}

cmd_mark() {
  load "${1:-}"; local b=${2:-} s=${3:-}
  case " $SUPPORTED " in *" $b "*) ;; *) die "unknown backend '$b'";; esac
  [[ "$s" =~ ^[A-Z_]+$ ]] && case " AVAILABLE UNKNOWN QUOTA_LOW $FAIL_STATES " in *" $s "*) ;; *) false;; esac ||
    die "unknown state '$s'" "one of: AVAILABLE UNKNOWN QUOTA_LOW $FAIL_STATES"
  local m=true; case $s in AVAILABLE|UNKNOWN|QUOTA_LOW) m=false;; esac
  set_backend "$b" "$s" "${4:-set by the lead}" "$m"; event "$b marked $s${4:+: $4}"; nextlog
}

cmd_failover() { # the roster is the user's choice: a failed reviewer is dropped and disclosed, never replaced
  load "${1:-}"; local b=${2:-} s=${3:-} why=${4:-} left
  [[ "$s" =~ ^[A-Z_]+$ ]] && case " $FAIL_STATES " in *" $s "*) ;; *) false;; esac || die "failover needs a failure state" "one of: $FAIL_STATES"
  [ "$(st .open)" = true ] || die "no open round"
  grep -qx "$b" <<<"$(st '.reviewers[]')" || die "'$b' is not a reviewer in this round"
  set_backend "$b" "$s" "${why:-classified by the lead}" true
  upd --arg b "$b" '.collected -= [$b] | del(.verdicts[$b]) | .reviewers -= [$b]'; rm -f "$RUN/$(tag)-$b.md"   # a partial review is discarded, never inherited
  (tp_drop "$(tp_term "$b")" own) || true
  left=$(st '.reviewers|length')
  event "$(tag): $b $s${why:+ ($why)}; not replaced; $left independent reviewer(s) left this round" true
  echo "dropped: $b ($left reviewer(s) left)"; nextlog
}

cmd_rule() {
  load "${1:-}"; local v=${2:-} scope n head
  case $v in clean|blocking) ;; *) die "ruling must be clean or blocking";; esac
  [ "$(st .open)" = true ] || die "no open round to rule"
  [ "$v" = clean ] && [ "$(st '.collected|length')" = 0 ] && die "no reviewer replied this round: that is not a clean round" "wait, failover, or tell the user coverage was lost"
  if [ "$v" = clean ]; then   # clean = the lead (this call) and every reviewer of the round say READY
    local missing notready
    missing=$(st '[.reviewers[]] - .collected | join(", ")'); notready=$(st '[.verdicts|to_entries[]|select(.value!="READY")|.key]|join(", ")')
    [ -z "$missing" ] || die "no complete reply yet from: $missing" "collect it, or failover if it cannot finish"
    [ -z "$notready" ] || die "not ready according to: $notready" "rule blocking; fix the confirmed findings, record rejected ones with reasons in $RUN/verdicts.md, and run another round"
  fi
  [ "$v" = clean ] && ! check_frozen && upd '.void=true'   # seen once, void for good: putting the target back does not undo it
  [ "$v" = clean ] && [ "$(st '.void // false')" = true ] && die "the target changed during the round: it cannot be ruled clean" "herdr-flow.sh rule $SLUG blocking, then run another round"
  scope=$(st .scope); n=$(st ".rounds[\"$scope\"]"); head=$(st .frozen)
  upd --arg v "$v" --arg note "${3:-}" '.rulings += [{scope:.scope, kind:(.scope|sub("[0-9]+$";"")), round:.rounds[.scope], verdict:$v, reviewers:.collected, verdicts:.verdicts, frozen:.frozen, title:.task_title, note:$note}] | .open=false'
  if [ "$v" = clean ] && [ "$(st .mode)" = build ] && [ "$(st .scope)" != final ]; then   # the signed-off task is closed; the next one starts from its commit
    upd --arg h "$head" '.tasks += [{n:.task_n, title:.task_title, head:$h}] | .task_n+=1 | .task_base=$h | .task_title=""'
    log "task $(( $(st .task_n) - 1 )) signed off at ${head:0:10}; next task is $(st .task_n)"
  fi
  log "$scope round $n ruled $v (reviewers heard: $(st '.rulings|last|.reviewers|join(", ")'))"
  [ "$v" = blocking ] && [ "$n" -ge "$MAX_ROUNDS" ] && log "cap reached: list the open items for the user and stop"
  nextlog; return 0
}

cmd_worktree() {
  load "${1:-}"; local repo base wt mode b; mode=$(st .mode)
  wt=$(st .worktree)
  if [ -n "$wt" ]; then # already created: return it, putting it back on the kept branch if clean removed it
    [ -d "$wt" ] || git -C "$(st .repo)" worktree add "$wt" "$(st .branch)" >&2 ||
      die "cannot put the worktree back on $(st .branch)" "inside the Bash sandbox .git/worktrees is read-only: rerun this command outside it"
    nextlog; echo "$wt"; return 0
  fi
  repo=$(st .repo)
  if git -C "$repo" remote get-url origin >/dev/null 2>&1; then
    git -C "$repo" fetch origin >&2 || die "git fetch failed" "a stale base gives a diff nobody should review"
    base=$(git -C "$repo" symbolic-ref --quiet --short refs/remotes/origin/HEAD 2>/dev/null) ||
      { base=""; for b in main master; do git -C "$repo" rev-parse --verify --quiet "origin/$b^{commit}" >/dev/null && { base="origin/$b"; break; }; done; }
    [ -n "$base" ] || die "cannot tell what to branch from" "git -C $repo remote set-head origin --auto"
  else base=$(git -C "$repo" symbolic-ref --quiet --short HEAD) || die "detached HEAD and no origin: no base branch"; fi
  hide "$repo" .claude/worktrees
  wt="$repo/.claude/worktrees/$mode-$SLUG"
  git -C "$repo" worktree add -b "$mode/$SLUG" "$wt" "$base" >&2 ||
    die "git worktree add failed" "inside the Bash sandbox .git/worktrees is read-only: rerun this command outside it"
  local sha; sha=$(git -C "$wt" rev-parse HEAD)
  upd --arg wt "$wt" --arg b "$mode/$SLUG" --arg base "$base" --arg sha "$sha" '.worktree=$wt | .branch=$b | .base=$base | .base_sha=$sha | .task_base=$sha'
  nextlog; echo "$wt"
}

cmd_tested() {
  load "${1:-}"; shift; [ "$(st .mode)" = build ] || die "tested is a build-mode command"
  [ $# -gt 0 ] || die "give the test command" "herdr-flow.sh tested $SLUG uv run pytest"
  local wt rc h0; wt=$(st .worktree); [ -d "$wt" ] || die "no worktree"; h0=$(git -C "$wt" rev-parse HEAD)
  [ -z "$(tree_state "$wt")" ] || die "uncommitted or untracked files in $wt: the tests would not run on the commit that ships" "commit them (a test cache or build output belongs in .gitignore: commit that entry as part of this task), then rerun tested"
  # one argument is a shell line; several are run as given
  (cd "$wt" && if [ $# -eq 1 ]; then bash -c "$1"; else "$@"; fi) > "$RUN/test.log" 2>&1; rc=$?
  # a run that cannot be tied to one commit also clears an older pass
  [ "$(git -C "$wt" rev-parse HEAD)" = "$h0" ] || { upd '.tested=null'; die "HEAD moved during the test run: the result belongs to no commit" "rerun herdr-flow.sh tested $SLUG <test command>"; }
  [ -z "$(tree_state "$wt")" ] || { upd '.tested=null'; die "the test run changed or left files in $wt: the result belongs to no commit" "make the tests leave the tree alone, or add their output to .gitignore"; }
  upd --argjson rc "$rc" --arg h "$h0" --arg c "$*" '.tested={rc:$rc, head:$h, cmd:$c}'
  tail -n 5 "$RUN/test.log"; log "tests exited $rc (full log: $RUN/test.log)"
  nextlog
  return "$rc"
}

forge() { # github or gitlab, from HERDR_FLOW_FORGE or the origin URL
  local f=${HERDR_FLOW_FORGE:-}
  [ -n "$f" ] || case $(git -C "$(st .repo)" remote get-url origin 2>/dev/null) in
    /*|./*|../*|~*|file://*) die "origin is a local path: there is no GitHub or GitLab to open a pull request on" "push the branch $(st .branch) yourself, or set HERDR_FLOW_FORGE if origin mirrors a real host";;
    *gitlab*) f=gitlab;;
    *) f=github;; esac
  case $f in github) command -v gh >/dev/null || die "gh is not installed";; gitlab) command -v glab >/dev/null || die "glab is not installed";;
    *) die "HERDR_FLOW_FORGE must be github or gitlab";; esac
  echo "$f"
}

signed_head() { # the commit the last clean ruling of this mode signed off, or empty
  if [ "$(st .mode)" = plan ]; then st '[.rulings[]|select(.kind=="plan" and .verdict=="clean")]|last|.frozen // ""'
  else st '[.rulings[]|select((.kind=="task" or .kind=="final") and .verdict=="clean")]|last|.frozen // ""'; fi
}

deliverable() { # shared gates for ship and push; prints HEAD
  local wt head outside; wt=$(st .worktree); [ -d "$wt" ] || die "no worktree"
  [ "$(st .open)" = true ] && die "a review round is still open"
  [ -z "$(tree_state "$wt")" ] || die "uncommitted changes in $wt"
  # ship and push send the branch, so the checked HEAD must be that branch
  [ "$(git -C "$wt" symbolic-ref -q --short HEAD)" = "$(st .branch)" ] || die "the worktree is not on $(st .branch)" "git -C $wt switch $(st .branch)"
  head=$(git -C "$wt" rev-parse HEAD)
  if [ "$(st .mode)" = plan ]; then   # a plan PR carries documents only
    outside=$(git -C "$wt" diff --name-only "$(st .base_sha)...$head" | grep -v "^$PLAN_DIR/" | head -n 5 | tr '\n' ' ')
    [ -z "$outside" ] || die "the plan branch changes files outside $PLAN_DIR/: $outside" "move them to a build run, or drop them from the branch"
  else
    [ "$(st '.tested.rc // 1')" = 0 ] && [ "$(st '.tested.head // ""')" = "$head" ] || die "no passing test run recorded at $head" "herdr-flow.sh tested $SLUG <test command>"
  fi
  [ -s "$RUN/pr-body.md" ] || die "write $RUN/pr-body.md first"
  echo "$head"
}

write_body() { # $1 HEAD. The description always carries what was and was not independently reviewed.
  local after last; last=$(signed_head); after=$(git -C "$(st .worktree)" rev-list --count "$last..$1")
  { cat "$RUN/pr-body.md"; echo; echo "## Review coverage"; echo
    st '"- roster: claude (lead) + " + (.roster|join(", "))'
    jq -r '.rulings[] | "- \(.scope)\(if .title != "" then " (\(.title))" else "" end) round \(.round): \(.verdict); reviewer sign-offs: \(if (.verdicts|length)>0 then [.verdicts|to_entries[]|"\(.key) \(.value)"]|join(", ") else "none" end)"' "$S"
    jq -r '.events[] | select(.disclose) | "- \(.msg)"' "$S"
    echo "- commits after the last cross-model reviewed commit: $after"
    [ "$(st .mode)" = build ] && echo "- tests: \`$(st .tested.cmd)\` passed at $1"
  } > "$RUN/pr-body.final.md"
}

cmd_ship() {
  load "${1:-}"; shift; local draft=--draft; [ "${1:-}" = --ready ] && { draft=""; shift; }
  local title=${1:-} wt head branch base_branch out url fg
  [ -n "$title" ] || die "give the PR title" "herdr-flow.sh ship $SLUG \"feat: ...\""
  [ -n "$(signed_head)" ] || die "no clean review ruling yet" "never ship over an open finding: fix and re-review, or ask the user"
  head=$(deliverable) || exit 1; wt=$(st .worktree); branch=$(st .branch)
  [ "$head" = "$(signed_head)" ] || die "HEAD has commits the reviewers never signed off" "herdr-flow.sh round $SLUG $([ "$(st .mode)" = plan ] && echo plan || echo "task|final")"
  fg=$(forge) || exit 1; write_body "$head"
  git -C "$wt" remote get-url origin >/dev/null 2>&1 || die "the repository has no 'origin' remote: nothing to push to" "add one, or deliver the branch $branch by hand"
  base_branch=$(st .base); base_branch=${base_branch#origin/}
  git -C "$wt" push origin "$head:refs/heads/$branch" >&2 || die "push failed" "the Bash sandbox hides git credentials: rerun this command outside it"
  git -C "$wt" branch -q --set-upstream-to="origin/$branch" "$branch" >&2 || log "pushed, but $branch does not track origin/$branch"
  event "pushed $head to origin/$branch"
  if [ "$fg" = github ]; then
    out=$(cd "$wt" && gh pr create $draft --head "$branch" --base "$base_branch" --title "$title" --body-file "$RUN/pr-body.final.md" 2>&1) ||
      { [[ "$out" == *"already exists"* ]] || { drop_all || true; die "could not open the PR: $out" "the branch is pushed; rerun herdr-flow.sh ship $SLUG once the host accepts it"; }; }
    url=$(cd "$wt" && gh pr view "$branch" --json url -q .url 2>/dev/null) || url=$out
  else
    out=$(cd "$wt" && glab mr create $draft --source-branch "$branch" --target-branch "$base_branch" --title "$title" --description "$(cat "$RUN/pr-body.final.md")" --yes 2>&1) ||
      { [[ "$out" == *"already exists"* ]] || { drop_all || true; die "could not open the MR: $out" "the branch is pushed; rerun herdr-flow.sh ship $SLUG once the host accepts it"; }; }
    url=$(grep -o 'https://[^[:space:]]*' <<<"$out" | head -n1); [ -n "$url" ] || url="merge request for $branch (glab mr view $branch)"   # shortcut: URL scraped from glab's output, use its JSON once the installed glab has it
  fi
  upd --arg u "$url" '.pr=$u'; drop_all || true
  nextlog; echo "$url"
}

cmd_push() { # fixes made after the PR/MR was opened (e.g. from /dev-suite:review-pr)
  load "${1:-}"; local head wt branch fg
  [ -n "$(st .pr)" ] || die "nothing shipped yet" "herdr-flow.sh ship $SLUG \"<title>\""
  head=$(deliverable) || exit 1; wt=$(st .worktree); branch=$(st .branch); fg=$(forge) || exit 1; write_body "$head"
  git -C "$wt" push origin "$head:refs/heads/$branch" >&2 || die "push failed" "the Bash sandbox hides git credentials: rerun this command outside it"
  if [ "$fg" = github ]; then (cd "$wt" && gh pr edit "$branch" --body-file "$RUN/pr-body.final.md" >/dev/null)
  else (cd "$wt" && glab mr update "$branch" --description "$(cat "$RUN/pr-body.final.md")" >/dev/null); fi ||
    log "pushed, but the description was not refreshed: paste $RUN/pr-body.final.md by hand"
  upd '.pushed=true'; nextlog; st .pr
}

cmd_clean() {
  load "${1:-}"; local wt closed="closed terminals and "; drop_all || closed=""; wt=$(st .worktree)
  if [ -n "$wt" ] && [ -d "$wt" ]; then
    git -C "$(st .repo)" worktree remove "$wt" >&2 || die "worktree not removed (uncommitted work?)" "commit or discard it yourself, then rerun"
    git -C "$(st .repo)" worktree prune
  fi
  log "${closed}removed the worktree; branch $(st .branch) and $RUN are kept"
}

# What happens next, so the lead never has to hold the sequence in its head. The first word is the kind:
# ACT = the lead's own move (the Stop hook blocks one stop here); WAIT = a reviewer is working, and a
# background wait in flight is the one legitimate reason to yield; STOP-USER = the only places the loop hands
# control to the user; it also ends a run. nextlog stores the line in state.json for the Stop hook.
next_line() {
  local m n last scope=$(st .scope) mode=$(st .mode) kind pr b hints="" slow
  kind=${scope%%[0-9]*}; pr=$(st '.pr // ""')
  [ -n "$(st '.worktree // ""')" ] || { echo "ACT herdr-flow.sh worktree $SLUG"; return; }
  if [ "$(st .open)" = true ]; then
    m=$(st '[.reviewers[]] - .collected | join(" ")')
    if [ "$(st '.dispatched // false')" != true ]; then echo "ACT herdr-flow.sh dispatch $SLUG"
    elif [ "$(st '.void // false')" = true ]; then echo "ACT the target moved: herdr-flow.sh rule $SLUG blocking, then start another round."
    elif [ "$(st '.reviewers|length')" = 0 ]; then echo "ACT no reviewer is left: herdr-flow.sh rule $SLUG blocking, then round again (exit 3 means STOP-USER: tell the user coverage was lost)."
    elif [ -n "$m" ]; then
      slow=$(st '([.reviewers[]] - .collected) as $m | [(.tries // {}) | to_entries[] | select(.value >= 3 and ([.key] | inside($m))) | .key] | join(" ")')
      if [ -n "$slow" ]; then echo "ACT $slow gave no complete reply in 3 collects: read its screen, classify it with references/failure-modes.md, then herdr-flow.sh failover $SLUG <backend> <STATE> \"<what the screen said>\". A folder-trust question: run scripts/trust-folder.sh <terminal>, no failover. A login or permission question is a STOP-USER."
      else
        for b in $m; do hints="$hints | $(tp_wait_hint "$b" "END_FINDINGS_$(tag)" 2>/dev/null || true)"; done
        echo "WAIT for $m: herdr-flow.sh collect $SLUG <backend> first (a reply already on screen needs no wait). On exit 1, start its wait in a background Bash call (run_in_background) and yield:${hints# |}"
      fi
    else echo "ACT check every finding, write the rulings to $RUN/verdicts.md, then herdr-flow.sh rule $SLUG clean|blocking."; fi
    return
  fi
  [ "$(st '.tested.rc // 0')" = 0 ] || { echo "ACT the tests failed: read $RUN/test.log, fix the cause (superpowers:systematic-debugging), commit, rerun herdr-flow.sh tested $SLUG <test command>. Not a stop."; return; }
  last=$(st '.rulings|last|.verdict // empty')
  case $last in
    "") if [ "$mode" = plan ]; then echo "ACT finish the spec and the plan (Stages 2 and 3), commit them, then herdr-flow.sh round $SLUG plan"
        else echo "ACT build task $(st '.task_n // 1') in the worktree and commit it, run dev-suite:code-review on its diff, herdr-flow.sh tested $SLUG <test command>, then herdr-flow.sh round $SLUG task \"<task title>\""; fi;;
    blocking)
      n=$(st ".rounds[\"$scope\"] // 0")
      if [ "$n" -ge "$MAX_ROUNDS" ]; then echo "STOP-USER round cap reached: send a PushNotification (or print the reason as your last line), list the open items and who holds which position, ask the user."
      else echo "ACT fix every confirmed finding in the worktree, commit$([ "$mode" = build ] && echo ", herdr-flow.sh tested $SLUG <test command>"), then herdr-flow.sh round $SLUG $kind. Do not stop to report."; fi;;
    *)
      if [ -n "$pr" ] && [ "$mode" = plan ]; then echo "STOP-USER shipped: report $pr and the review coverage to the user (PushNotification, or print it as your last line); herdr-build builds the plan once it is merged."
      elif [ -n "$pr" ] && [ "$(st '.pushed // false')" != true ]; then echo "ACT the PR is open ($pr): run dev-suite:review-pr on it, fix every confirmed finding in the worktree, commit, herdr-flow.sh tested $SLUG <test command>, herdr-flow.sh push $SLUG. A fix beyond a small local correction needs another round first."
      elif [ -n "$pr" ]; then echo "STOP-USER pushed fixes to $pr: if dev-suite:review-pr still reports a confirmable finding, fix it and run herdr-flow.sh push again; otherwise report $pr, the review coverage and any dropped reviewer to the user."
      elif [ "$mode" = plan ] || [ "$scope" = final ]; then echo "STOP-USER signed off: write $RUN/pr-body.md, send a PushNotification (or print the reason as your last line), ask the user whether to ship."
      else echo "ACT task $((10#$(st .task_n) - 1)) is signed off: build the next task the same way (commit, dev-suite:code-review, tested, round task). With none left: run the full tests with herdr-flow.sh tested, run herdr-flow.sh round $SLUG final when the tasks interact, write $RUN/pr-body.md, then STOP-USER to ask whether to ship. Fixes after the last task go through round final."; fi;;
  esac
}
nextlog() { local t=${1:-}; [ -n "$t" ] || t=$(next_line)   # an exit path passes its own line, so state.next matches what was printed
  case ${t%% *} in ACT|WAIT|STOP-USER) ;; *) die "bad NEXT kind '${t%% *}'";; esac
  log "NEXT: $t"; upd --arg t "$t" --arg o "${HC_TERMINAL_ID:-${HERDR_PANE_ID:-}}" '.owner=$o | .next={kind:($t|split(" ")[0]), text:$t}'; }
cmd_next() { load "${1:-}"; echo "NEXT: $(next_line)"; }

cmd_status() {   # writes nothing: a look must not take the run over or restart the Stop hook's WAIT clock
  load "${1:-}"
  log "NEXT: $(next_line)"
  jq -r '"run \(.slug)  repo \(.repo)\nmode \(.mode)  roster \(.roster|join(", "))\nworktree \(.worktree) (\(.branch) from \(.base))\nscope \(.scope)  rounds \(.rounds|tostring)  next task \(.task_n)  open: \(.open) \(.reviewers|tostring)\nbackends: " + ([.backends|to_entries[]|"\(.key)=\(.value.state) [\(.value.detail)]"]|join("; ")) +
    "\nrulings: " + ([.rulings[]|"\(.scope)r\(.round)=\(.verdict)"]|join(" ")) + "\ntasks signed off: " + ([.tasks[]|"\(.n) \(.title)"]|join("; ")) + "\ntested: \(.tested|tostring)\npr: \(.pr)\nevents:\n" + ([.events[]|"  \(.t) \(.msg)"]|join("\n"))' "$S"
}

command -v jq >/dev/null || die "jq is not installed"
c=${1:-}; [ $# -gt 0 ] && shift
case $c in
  init|round|dispatch|collect|failover|rule|worktree|tested|ship|push|mark|clean|status|next) "cmd_$c" "$@";;
  *) sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit 1;;
esac
