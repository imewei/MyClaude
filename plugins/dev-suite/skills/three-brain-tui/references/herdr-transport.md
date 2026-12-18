# Herdr TUI transport

Commands for driving the Codex and OMP panes. Source: https://herdr.dev/tui/docs/cli-reference/ (0.9.5). The installed version may differ: if a command is rejected, check `herdr --help`. Never run bare `herdr` (it launches the TUI) and never `herdr server stop`.

Only the lead session runs `herdr` commands. Do not delegate them to subagents, because `--current` resolves against the calling pane.

## Preflight on a cluster

```bash
command -v codex; command -v omp
codex --help | grep -c -- --no-daemon   # 0: this Codex is too old for the launch line below
test -f "${PI_CODING_AGENT_DIR:-$HOME/.omp/agent}/extensions/herdr-omp-agent-state.ts" && echo "omp integration ok"
```

- A missing CLI is often a `module load` or PATH setup that a new pane also needs. Say so and stop for that agent.
- Herdr reads OMP's status from its integration. If the file is missing, ask the user to run `herdr integration install omp` once on the cluster. Do not install it yourself.
- The Herdr server lives on one node. If expected panes are gone after reconnecting, compare `hostname` (round-robin logins) before starting new ones.
- Agents need network access to their model APIs, which compute nodes often lack. Keep agent panes on the node where they can reach it, and send only test jobs to the scheduler.

## Start the auditors

Always start fresh panes, and never prompt a pane this task did not start: it carries its owner's permissions and context. First close your own panes left from an earlier task (Clean up). A `blocked` pane has an approval dialog open: read it, show the user, never answer it yourself.

One new pane per agent. Take each pane id from `.result.pane.pane_id`; never guess ids.

```bash
herdr pane split --current --direction right --cwd "<review worktree>" --no-focus   # Codex pane
herdr pane split --current --direction down --cwd "<review worktree>" --no-focus    # OMP pane
```

Record each pane (below), then start the agents. Codex's connectors, hooks, web search and MCP servers run outside its sandbox, so switch them off. The arrays do not survive between Bash calls, so run this block in one call:

```bash
list=$(codex features list) || { echo "cannot list features: Codex not started"; exit 1; }
have=$(awk '{print $1}' <<<"$list"); OFF=()
for f in hooks apps plugins browser_use browser_use_external computer_use in_app_browser image_generation; do
  if grep -qx "$f" <<<"$have"; then OFF+=(--disable "$f"); else echo "not a feature here: $f"; fi
done
json=$(codex mcp list --json) && jq -es 'length == 1 and (.[0] | type == "array" and all(.[]; .name | type == "string"))' <<<"$json" >/dev/null ||
  { echo "cannot read the MCP server list: Codex not started"; exit 1; }
MCP=()
for s in $(jq -r '.[].name' <<<"$json"); do
  case $s in *[!A-Za-z0-9_-]*) echo "unsafe MCP server name: $s"; exit 1;; esac
  MCP+=(-c "mcp_servers.$s.enabled=false")
done
herdr agent start codex-<slug>-<HHMMSS> --kind codex --pane <pane1> -- --no-daemon --sandbox read-only --ask-for-approval never --no-alt-screen "${OFF[@]}" "${MCP[@]}" -c web_search=disabled
```

For OMP, add only the flags the installed version has:

```bash
omphelp=$(omp --help) || { echo "cannot read omp --help: OMP not started"; exit 1; }
OMPF=(--tools=read,grep,glob)
for f in --only-mcp=three-brain-tui-none --no-lsp; do
  if grep -qe "${f%%=*}" <<<"$omphelp"; then OMPF+=("$f"); else echo "not a flag here: ${f%%=*}"; fi
done
herdr agent start omp-<slug>-<HHMMSS> --kind omp --pane <pane2> -- "${OMPF[@]}"
```

`--only-mcp` loads only the named servers, so a name that matches none should load none. This has not been confirmed on a cluster: check it on first use.

Herdr does not document how it passes the arguments after `--`, so keep every one free of spaces and quotes. A restriction that cannot be applied (feature missing, flag rejected) goes in the report. Never relaunch with fewer restrictions without telling the user.

- Names must match `[a-z][a-z0-9_-]{0,31}` and be unique on the server, so keep `<slug>` lowercase and at most 19 characters; the time suffix keeps a second lead's agents distinct.
- Right after each split, and before `agent start`, record the pane so that a failed start does not leak it. The record lives in the git directory, so it survives between rounds without touching the worktree:

  ```bash
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(hostname)" "${HERDR_SOCKET_PATH:--}" "$HERDR_PANE_ID" <pane> <kind> <name> \
    >> "$(git rev-parse --git-dir)/three-brain-panes"
  ```

- `--no-alt-screen` keeps Codex's scrollback readable. `--no-daemon` stops Codex from using a shared background server, so the launch flags apply to this pane.
- `--disable hooks` also turns off Herdr's own Codex hook. Herdr's docs say that hook only records the session identity and that Codex's state is read from the screen; not confirmed in a live run.
- `--tools` limits OMP's built-in tools to reading, so it has no shell to run `git` and the diff is prepared as a file.
- **Known limits:** neither agent is confined to the repository for reading. OMP extensions and custom tools may still load. Do not add `--no-tools` or `--no-extensions`: Herdr reads OMP's state through an extension. Codex keeps its own thread, worktree and subagent tools. The prompt forbids their use and the tree fingerprint is the check, within the limits `SKILL.md` section 4 lists.
- If Codex's sandbox fails to start (possible on older cluster kernels), do not switch to `danger-full-access`. Tell the user and ask.
- `agent_not_ready` usually means a startup dialog (login, directory trust). Read the pane and show the user.

## Dispatch

Prompts are files, so there is no shell quoting and the run is reproducible. `--wait` blocks until that agent settles, so start both and wait for both. Run this as one background Bash call:

```bash
REVIEW="<review worktree>"; RUN="$REVIEW/.run"
[ -s "$RUN/codex.md" ] && [ -s "$RUN/omp.md" ] || { echo "missing prompt file in RUN=$RUN: nothing sent"; exit 1; }
herdr agent prompt <codex> "Read $RUN/codex.md and follow it." --wait --timeout 900000 > "$RUN/codex.status.json" 2>&1 & c=$!
herdr agent prompt <omp>   "Read $RUN/omp.md and follow it."   --wait --timeout 900000 > "$RUN/omp.status.json" 2>&1 & o=$!
wait "$c"; echo "codex exit=$?"
wait "$o"; echo "omp exit=$?"
```

When dispatching only one auditor, drop the other's lines. A non-zero exit: read that agent's status file and use this table.

| Error | Meaning | Do |
|---|---|---|
| `agent_blocked` | A dialog was already open; nothing was sent | Show it to the user |
| `agent_prompt_stalled` | Submitted, no activity seen | `herdr agent get <target>` and read before deciding |
| `timeout` | The prompt may still have arrived | Inspect; do not resubmit blindly |

Always pass `--timeout`; `agent wait` otherwise waits forever. A settled state is not success: read the reply.

## Read

```bash
herdr agent read <target> --source recent-unwrapped --lines 400
```

Each request to a pane has a number `<n>`: 1 for the first, one higher for each follow-up. A complete reply holds both `BEGIN <run-id>-<n>` and `END <run-id>-<n>`; earlier replies stay on screen, so no other pair counts. No end line: unfinished. No begin line: the top is cut off, so read more lines. An idle agent with neither may have hit a quota or login error: read the pane. Once the agent is idle, ask for the findings again in pages ("repeat findings 1-5 only, between BEGIN and END lines for <run-id>-<n>", with the next `<n>`). Do not ask a read-only agent to write its reply to a file. Save what you read to `$RUN/<agent>.reply.md`.

Retry a weak answer by narrowing the question, not by restarting the pane. After two failed retries, report that auditor as failed.

When an auditor cannot answer, the outcome decides what to do:

| On the pane | Do |
|---|---|
| still working | wait again with `herdr agent wait <target> --timeout 600000`; do not resubmit |
| a quota, rate-limit or usage message, no reply | report the message, continue with the other auditor, and state the lost coverage |
| a login or expired-token message | the same; tell the user, who must sign in on the cluster |
| an approval, permission or directory-trust dialog | show it to the user; never answer it yourself |
| a crash, or the agent is gone | report it and continue with the other auditor; never relaunch with fewer restrictions |

An auditor that did not answer is never counted as having approved, and the lead does not stand in for it.

## Clean up

Each line of `$(git rev-parse --git-dir)/three-brain-panes` has six tab-separated fields: host, socket, lead pane, pane, kind, name. A line is yours only if the first three match `hostname`, `${HERDR_SOCKET_PATH:--}` and `$HERDR_PANE_ID`. Any other line belongs to another login node, Herdr server or lead session: leave its pane and its line alone, and treat that agent as the user's.

For each of your lines, `herdr agent list` must show that pane still holding the recorded name. Then:

```bash
herdr pane close <pane>
```

A recorded pane with a different agent is not yours any more. A recorded pane with no agent may now be the user's shell (ids can be reused after a server restart), so show it and ask before closing. The one exception is a pane you split in this round whose `agent start` failed.

Delete a line after its pane is closed. No line means no close. Keep started panes only if the user wants another round; say which are still open.
