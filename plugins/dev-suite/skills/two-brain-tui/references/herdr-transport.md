# Herdr TUI transport

Commands for driving the Codex pane. Source: https://herdr.dev/tui/docs/cli-reference/ (0.9.5). The installed version may differ: if a command is rejected, check `herdr --help`. Never run bare `herdr` (it launches the TUI) and never `herdr server stop`.

Only the lead session runs `herdr` commands. Do not delegate them to subagents, because `--current` resolves against the calling pane.

## Preflight on a cluster

```bash
command -v codex
codex --help | grep -c -- --no-daemon   # 0: this Codex is too old for the launch line below
```

- A missing CLI is often a `module load` or PATH setup that a new pane also needs. Say so and stop.
- The Herdr server lives on one node. If expected panes are gone after reconnecting, compare `hostname` (round-robin logins) before starting new ones.
- Agents need network access to their model APIs, which compute nodes often lack. Keep agent panes on the node where they can reach it, and send only test jobs to the scheduler.

## Start the auditor

Always start a fresh pane, and never prompt a pane this task did not start: it carries its owner's permissions and context. First close your own pane left from an earlier task (Clean up). A `blocked` pane has an approval dialog open: read it, show the user, never answer it yourself.

Take the pane id from `.result.pane.pane_id`; never guess ids.

```bash
herdr pane split --current --direction right --cwd "<review worktree>" --no-focus
```

Record the pane (below), then start Codex. Codex's connectors, hooks, web search and MCP servers run outside its sandbox, so switch them off. The arrays do not survive between Bash calls, so run this block in one call:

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
herdr agent start codex-<slug>-<HHMMSS> --kind codex --pane <pane> -- --no-daemon --sandbox read-only --ask-for-approval never --no-alt-screen "${OFF[@]}" "${MCP[@]}" -c web_search=disabled
```

Herdr does not document how it passes the arguments after `--`, so keep every one free of spaces and quotes. A restriction that cannot be applied (feature missing, flag rejected) goes in the report. Never relaunch with fewer restrictions without telling the user.

- Names must match `[a-z][a-z0-9_-]{0,31}` and be unique on the server, so keep `<slug>` lowercase and at most 19 characters; the time suffix keeps a second lead's agents distinct.
- Right after each split, and before `agent start`, record the pane so that a failed start does not leak it. The record lives in the git directory, so it survives between rounds without touching the worktree:

  ```bash
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(hostname)" "${HERDR_SOCKET_PATH:--}" "$HERDR_PANE_ID" <pane> <kind> <name> \
    >> "$(git rev-parse --git-dir)/two-brain-panes"
  ```

- `--no-alt-screen` keeps Codex's scrollback readable. `--no-daemon` stops Codex from using a shared background server, so the launch flags apply to this pane.
- `--disable hooks` also turns off Herdr's own Codex hook. Herdr's docs say that hook only records the session identity and that Codex's state is read from the screen; not confirmed in a live run.
- **Known limits:** Codex is not confined to the repository for reading. It keeps its own thread, worktree and subagent tools. The prompt forbids their use and the tree fingerprint is the check, within the limits `SKILL.md` section 4 lists.
- If Codex's sandbox fails to start (possible on older cluster kernels), do not switch to `danger-full-access`. Tell the user and ask.
- `agent_not_ready` usually means a startup dialog (login, directory trust). Read the pane and show the user.

## Dispatch

Prompts are files, so there is no shell quoting and the run is reproducible. `--wait` blocks until Codex settles. Run this as one background Bash call:

```bash
REVIEW="<review worktree>"; RUN="$REVIEW/.run"
[ -s "$RUN/codex.md" ] || { echo "missing prompt file in RUN=$RUN: nothing sent"; exit 1; }
herdr agent prompt <codex> "Read $RUN/codex.md and follow it." --wait --timeout 900000 > "$RUN/codex.status.json" 2>&1; rc=$?
echo "codex exit=$rc"; exit "$rc"
```

A non-zero exit: read the status file and use this table.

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

Each request to a pane has a number `<n>`: 1 for the first, one higher for each follow-up. A complete reply holds both `BEGIN <run-id>-<n>` and `END <run-id>-<n>`; earlier replies stay on screen, so no other pair counts. No end line: unfinished. No begin line: the top is cut off, so read more lines. An idle agent with neither may have hit a quota or login error: read the pane, and if it shows one, use the table below instead of asking again. For a reply that is only cut off, once the agent is idle, ask for the findings again in pages ("repeat findings 1-5 only, between BEGIN and END lines for <run-id>-<n>", with the next `<n>`). Do not ask a read-only agent to write its reply to a file. Save what you read to `$RUN/codex.reply.md`.

Retry a weak answer by narrowing the question, not by restarting the pane. After two failed retries, report Codex as failed.

When Codex cannot answer, the outcome decides what to do:

| On the pane | Do |
|---|---|
| still working | wait again with `herdr agent wait <target> --timeout 600000`; do not resubmit |
| a quota, rate-limit or usage message, no reply | report the message; the round has no reply (`SKILL.md`, "Repeat until clean") |
| a login or expired-token message | the same; tell the user, who must sign in on the cluster |
| an approval, permission or directory-trust dialog | show it to the user; never answer it yourself |
| a crash, or the agent is gone | report it; the round has no reply. Never relaunch with fewer restrictions |

A Codex that did not answer is never counted as having approved, and the lead does not stand in for it.

## Clean up

Each line of `$(git rev-parse --git-dir)/two-brain-panes` has six tab-separated fields: host, socket, lead pane, pane, kind, name. A line is yours only if the first three match `hostname`, `${HERDR_SOCKET_PATH:--}` and `$HERDR_PANE_ID`. Any other line belongs to another login node, Herdr server or lead session: leave its pane and its line alone, and treat that agent as the user's.

For each of your lines, `herdr agent list` must show that pane still holding the recorded name. Then:

```bash
herdr pane close <pane>
```

A recorded pane with a different agent is not yours any more. A recorded pane with no agent may now be the user's shell (ids can be reused after a server restart), so show it and ask before closing. The one exception is a pane you split in this round whose `agent start` failed.

Delete a line after its pane is closed. No line means no close. Keep started panes only if the user wants another round; say which are still open.
