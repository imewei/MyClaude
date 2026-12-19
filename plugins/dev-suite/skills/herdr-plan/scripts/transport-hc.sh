# shellcheck shell=bash
# herdr-flow transport for the Herdr GUI (herdr-core `hc`). Sourced by herdr-flow.sh; not run directly.
# Contract (the TUI skills ship transport-herdr.sh with the same functions):
#   tp_need                      runtime gate; dies when this is not the right Herdr
#   tp_term <backend>            the terminal's name for this session
#   tp_owned <name>              0 if that terminal was started by this session for this run
#   tp_launch <backend> <file>   start the reviewer read-only with the prompt file as its task
#   tp_read <name> <lines>       the terminal's screen text
#   tp_drop <name> [own]         close a terminal this session started; own = leave another run's alone
#   tp_wait_hint <backend> <marker>   the command that waits for the reply marker
#   tp_list_hint                 how the user can list leftover terminals
# Run `hc --skill` first: it is the manual for the installed version and wins over this file on syntax.

tp_need() {
  [ -n "${HC_TERMINAL_ID:-}" ] && [ "${HERDR_ENV:-}" != 1 ] && command -v hc >/dev/null ||
    die "not inside Herdr GUI (HC_TERMINAL_ID unset, HERDR_ENV=1, or hc missing)" "run this session in a Herdr GUI terminal, or use the herdr-tui-* skills under the Herdr TUI"
}
tp_term() { echo "hf-$1-$HC_TERMINAL_ID"; }
tp_wait_hint() { echo "wait: hc wait $(tp_term "$1") --output $2 --timeout 900   # run with run_in_background: the harness wakes you when it ends"; }
tp_list_hint() { echo "hc ls --label run=$SLUG"; }

tp_owned() { # terminal names are per session, not per run: another run's reply must never pass for this one
  hc get "$1" --json 2>/dev/null | jq -e --arg me "$HC_TERMINAL_ID" --arg r "$SLUG" '.parent == $me and .labels.owner == "herdr-flow" and .labels.run == $r' >/dev/null
}
tp_read() { hc read "$1" --lines "$2"; }

tp_drop() { # only a terminal this session started under this skill's label
  local j addr rc; j=$(hc get "$1" --json 2>/dev/null); rc=$?
  [ "$rc" = 3 ] && return 0   # not_found
  [ "$rc" = 0 ] || die "cannot query terminal '$1' (hc exit $rc): it may still be running" "if hc reports a read-only file system, rerun this command outside the Bash sandbox"
  # $2 = own: the name is shared by every run of this session, so leave another run's reviewer alone
  [ "${2:-}" = own ] && jq -e --arg me "$HC_TERMINAL_ID" --arg r "$SLUG" '.parent == $me and .labels.owner == "herdr-flow" and .labels.run != $r' <<<"$j" >/dev/null && return 0
  addr=$(jq -r --arg me "$HC_TERMINAL_ID" 'select(.parent == $me and .labels.owner == "herdr-flow") | .address' <<<"$j")
  [ -n "$addr" ] || die "terminal '$1' exists but this session did not start it" "leave it alone and tell the user"
  hc kill "$addr" >/dev/null 2>&1; hc rm "$addr" >/dev/null 2>&1
  hc get "$1" --json >/dev/null 2>&1; [ $? = 3 ] || die "terminal '$1' did not close" "close it in the Herdr GUI"
  return 0
}

tp_launch() { # $1 backend, $2 prompt file. Same flags as herdr-review/references/launch.md
  local b=$1 p=$2 name cwd json s; tp_need; name=$(tp_term "$b"); tp_drop "$name"
  cwd=$(st .worktree); [ -n "$cwd" ] || cwd=$(st .repo)
  local cmd=()
  case $b in
    codex)
      json=$(codex mcp list --json) && jq -es 'length == 1 and (.[0] | type == "array" and all(.[]; .name | type == "string"))' <<<"$json" >/dev/null ||
        die "cannot read the codex MCP server list: codex not started"
      cmd=(codex --no-daemon --sandbox read-only --ask-for-approval never --no-alt-screen -c 'web_search="disabled"')
      for s in hooks apps plugins browser_use browser_use_external computer_use in_app_browser image_generation; do cmd+=(--disable "$s"); done
      for s in $(jq -r '.[] | select(.enabled != false) | .name' <<<"$json"); do
        case $s in *[!A-Za-z0-9_-]*) die "unsafe MCP server name: $s";; esac
        # bundled app servers (codex_app, cua_repl) are not in config.toml: an enabled=false override makes Codex 0.179 reject them as "invalid transport"
        grep -q "^\[mcp_servers\.$s\]" "${CODEX_HOME:-$HOME/.codex}/config.toml" 2>/dev/null || continue
        cmd+=(-c "mcp_servers.$s.enabled=false")
      done
      cmd+=("$(cat "$p")");;
    agy)
      cmd=(agy --model "$AGY_MODEL" --add-dir "$RUN" --settings '{"agentMode":"","toolPermission":"request-review","allowNonWorkspaceAccess":false,"permissions":{"deny":["write_file(*)","command(*)","unsandboxed(*)","mcp(*)","read_url(*)","execute_url(*)","download_url(*)"]}}' -i "$(cat "$p")");;
    omp) # ran once under hc (started, took the prompt); no --model unless HERDR_FLOW_OMP_MODEL is set, so omp uses its own default
      cmd=(omp "--tools=read,grep,glob" --no-lsp --only-mcp=herdr-flow-none ${OMP_MODEL:+"--model=$OMP_MODEL"} --add-dir "$RUN" "$(cat "$p")");;
  esac
  hc run --bg --name "$name" --label owner=herdr-flow --label "run=$SLUG" --cwd "$cwd" env "PATH=$PATH" "${cmd[@]}" >/dev/null ||
    die "launch failed for $b" "if hc reports a read-only file system, rerun this command outside the Bash sandbox"
  log "started $name"
}
