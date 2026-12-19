# shellcheck shell=bash
# herdr-flow transport for the Herdr TUI (the `herdr` CLI). Sourced by herdr-flow.sh; not run directly.
# Same contract as transport-hc.sh. Source of the syntax: https://herdr.dev/tui/docs/cli-reference/ (0.9.5).
# Not run on a cluster yet: the installed version may differ, so check `herdr --help` if a command is rejected.
# Never run bare `herdr` (it launches the TUI) and never `herdr server stop`.
#
# Panes this session starts are recorded in the git directory, so a run survives between commands and
# nothing but our own panes is ever closed. One line per pane, six tab-separated fields:
#   host  socket  lead-pane  pane  kind  name
# A line is ours only if host, socket and lead pane match this shell.

tp_need() {
  [ "${HERDR_ENV:-}" = 1 ] && [ -z "${HC_TERMINAL_ID:-}" ] && command -v herdr >/dev/null ||
    die "not inside Herdr TUI (HERDR_ENV unset, HC_TERMINAL_ID set, or herdr missing)" "run this session in a Herdr TUI pane, or use the herdr-* skills under the Herdr GUI"
}
# Names match [a-z][a-z0-9_-]{0,31} and are unique on the server: a hash of the run and the lead pane keeps them
# short, stable between commands, and distinct for another run or another lead session.
tp_term() { echo "hf-$1-$(printf '%s:%s' "$SLUG" "${HERDR_PANE_ID:-}" | sha256sum | cut -c1-10)"; }
tp_wait_hint() { echo "wait: herdr agent wait $(tp_term "$1") --timeout 600000   # run with run_in_background: the harness wakes you when it ends; then collect (a settled state is not a reply)"; }
tp_list_hint() { echo "herdr agent list"; }

tp_recfile() { echo "$(git -C "$(st .repo)" rev-parse --absolute-git-dir)/herdr-flow-panes"; }
tp_me() { printf '%s\t%s\t%s' "$(hostname)" "${HERDR_SOCKET_PATH:--}" "${HERDR_PANE_ID:-}"; }
tp_rec() { # our record line for an agent name, or nothing
  local f; f=$(tp_recfile); [ -f "$f" ] || return 0
  awk -F'\t' -v me="$(tp_me)" -v n="$1" 'BEGIN { OFS = "\t" } ($1 OFS $2 OFS $3) == me && $6 == n { print; exit }' "$f"
}
tp_count() { # how many panes this session has recorded
  local f; f=$(tp_recfile); [ -f "$f" ] || { echo 0; return; }
  awk -F'\t' -v me="$(tp_me)" 'BEGIN { OFS = "\t" } ($1 OFS $2 OFS $3) == me { n++ } END { print n+0 }' "$f"
}
tp_forget() { # drop our record line for a name
  local f t; f=$(tp_recfile); [ -f "$f" ] || return 0; t="$f.tmp.$$"
  awk -F'\t' -v me="$(tp_me)" -v n="$1" 'BEGIN { OFS = "\t" } !(($1 OFS $2 OFS $3) == me && $6 == n)' "$f" > "$t" && mv "$t" "$f"
}
tp_live() { local out; out=$(herdr agent list 2>/dev/null); grep -q -- "$1" <<<"$out"; }   # captured first: grep -q would SIGPIPE the writer under pipefail # shortcut: the list format is not documented, so any mention of the name counts

tp_owned() { # the record says this session started it, and the agent still lives on that pane
  local rec pane; rec=$(tp_rec "$1"); [ -n "$rec" ] || return 1
  pane=$(cut -f4 <<<"$rec"); rec=$(herdr agent get "$1" 2>/dev/null); grep -q -- "$pane" <<<"$rec"
}
tp_read() { herdr agent read "$1" --source recent-unwrapped --lines "$2"; }

tp_drop() { # only a pane this session recorded, and only while it still holds the recorded agent
  local rec pane
  rec=$(tp_rec "$1")
  if [ -z "$rec" ]; then   # no record: it is not ours
    herdr agent get "$1" >/dev/null 2>&1 && die "agent '$1' exists but this session did not start it" "leave it alone and tell the user"
    return 0
  fi
  pane=$(cut -f4 <<<"$rec")
  if tp_live "$1"; then   # a recorded pane with a different agent, or a plain shell, may be the user's: never closed
    herdr pane close "$pane" >/dev/null 2>&1 || die "pane $pane did not close" "close it in the Herdr TUI"
  fi
  tp_forget "$1"; return 0
}

tp_nospace() { case $1 in *[[:space:]]*|*\"*|*\'*) die "$2 contains a space or quote: Herdr does not document how it passes arguments after --" "use a repository path without spaces";; esac; }

tp_launch() { # $1 backend, $2 prompt file
  local b=$1 p=$2 name cwd dir json pane s have f omphelp rec; tp_need; name=$(tp_term "$b"); tp_drop "$name"
  cwd=$(st .worktree); [ -n "$cwd" ] || cwd=$(st .repo)
  tp_nospace "$cwd" "the worktree path"; tp_nospace "$RUN" "the run folder"; tp_nospace "$p" "the prompt path"
  # alternate right and down so the panes stay readable
  dir=right; [ $(( $(tp_count) % 2 )) = 1 ] && dir=down
  json=$(herdr pane split --current --direction "$dir" --cwd "$cwd" --no-focus) || die "pane split failed for $b"
  pane=$(jq -r '.result.pane.pane_id // empty' <<<"$json"); [ -n "$pane" ] || die "no pane id in the split reply for $b" "never guess ids; read the reply: $json"
  # record before `agent start`, so a failed start does not leak the pane
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(hostname)" "${HERDR_SOCKET_PATH:--}" "${HERDR_PANE_ID:-}" "$pane" "$b" "$name" >> "$(tp_recfile)"
  local args=()
  case $b in
    codex)   # connectors, hooks, web search and MCP servers run outside its sandbox: switch them off, as far as this version has them
      have=$(codex features list | awk '{print $1}') || die "cannot list codex features: codex not started"
      json=$(codex mcp list --json) && jq -es 'length == 1 and (.[0] | type == "array" and all(.[]; .name | type == "string"))' <<<"$json" >/dev/null ||
        die "cannot read the codex MCP server list: codex not started"
      args=(--no-daemon --sandbox read-only --ask-for-approval never --no-alt-screen -c web_search=disabled)
      for f in hooks apps plugins browser_use browser_use_external computer_use in_app_browser image_generation; do
        if grep -qx "$f" <<<"$have"; then args+=(--disable "$f"); else log "not a codex feature here: $f"; fi
      done
      for s in $(jq -r '.[].name' <<<"$json"); do
        case $s in *[!A-Za-z0-9_-]*) die "unsafe MCP server name: $s";; esac
        args+=(-c "mcp_servers.$s.enabled=false")
      done;;
    agy)   # deny rules hold in every mode; --settings takes a file path, so no quotes go after --
      printf '%s' '{"agentMode":"","toolPermission":"request-review","allowNonWorkspaceAccess":false,"permissions":{"deny":["write_file(*)","command(*)","unsandboxed(*)","mcp(*)","read_url(*)","execute_url(*)","download_url(*)"]}}' > "$RUN/agy-settings.json"
      args=(--model "$AGY_MODEL" --add-dir "$RUN" --settings "$RUN/agy-settings.json");;
    omp)   # add only the flags the installed version has; --no-tools and --no-extensions would break Herdr's OMP integration
      omphelp=$(omp --help) || die "cannot read omp --help: omp not started"
      args=(--tools=read,grep,glob)
      [ -z "$OMP_MODEL" ] || { tp_nospace "$OMP_MODEL" "HERDR_FLOW_OMP_MODEL"; args+=("--model=$OMP_MODEL"); }   # unset: omp keeps its own default
      for f in --only-mcp=herdr-flow-none --no-lsp; do
        if grep -qe "${f%%=*}" <<<"$omphelp"; then args+=("$f"); else log "not an omp flag here: ${f%%=*}"; fi
      done
      grep -qe "--add-dir" <<<"$omphelp" && args+=(--add-dir "$RUN");;
  esac
  herdr agent start "$name" --kind "$b" --pane "$pane" -- "${args[@]}" >/dev/null ||
    die "agent start failed for $b" "agent_not_ready usually means a startup dialog (login, directory trust): read the pane with herdr pane read $pane and show the user"
  herdr agent prompt "$name" "Read $p and follow it." >/dev/null || die "prompt failed for $b" "agent_blocked: a dialog is open; read the pane and show the user"
  log "started $name on pane $pane"
}
