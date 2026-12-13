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

## Discover

```bash
herdr agent list | bash <skill-dir>/scripts/find-agents.sh      # kind, count, handle
```

`<skill-dir>` is this skill's base directory. The script matches the agent kind, requires the pane's cwd to equal the repository root, and excludes the calling pane.

| Count | Do |
|---|---|
| 1 | Use that handle if its status allows (below) |
| 0 | Start one |
| 2+ | Ask the user which |

A non-zero exit means discovery failed, which is not the same as "no agent". Do not start one on an error.

| `agent_status` | Do |
|---|---|
| `idle`, `done` | Ready |
| `working` | Busy with someone else's turn: `herdr agent wait <target> --timeout 600000`, or ask |
| `blocked` | An approval dialog is open. Read it, show the user, never answer it yourself |
| `unknown` | Not proof it is free. Read the pane first |

An adopted pane may be in the middle of unrelated work. Read its last lines before prompting it.

## Start a missing agent with restricted tools

One new pane per agent. Take each pane id from `.result.pane.pane_id`; never guess ids.

```bash
herdr pane split --current --direction right --cwd "$PWD" --no-focus   # Codex pane
herdr pane split --current --direction down --cwd "$PWD" --no-focus    # OMP pane
```

Record each pane (below), then start the agents. Codex's connectors, hooks, web search and MCP servers run outside its sandbox, so switch them off. The arrays do not survive between Bash calls, so run this block in one call:

```bash
list=$(codex features list) || { echo "cannot list features: Codex not started"; exit 1; }
have=$(awk '{print $1}' <<<"$list"); OFF=()
for f in hooks apps plugins browser_use browser_use_external computer_use in_app_browser image_generation; do
  if grep -qx "$f" <<<"$have"; then OFF+=(--disable "$f"); else echo "not a feature here: $f"; fi
done
json=$(codex mcp list --json) || { echo "cannot list MCP servers: Codex not started"; exit 1; }
MCP=()
for s in $(jq -r '.[].name' <<<"$json"); do
  case $s in *[!A-Za-z0-9_-]*) echo "unsafe MCP server name: $s"; exit 1;; esac
  MCP+=(-c "mcp_servers.$s.enabled=false")
done
herdr agent start codex-<slug>-<HHMMSS> --kind codex --pane <pane1> -- --no-daemon --sandbox read-only --ask-for-approval never --no-alt-screen "${OFF[@]}" "${MCP[@]}" -c web_search=disabled
```

For OMP, check which of these flags the installed version has, and pass only those it prints:

```bash
omp --help | grep -oE -- '--(only-mcp|no-lsp)' | sort -u
herdr agent start omp-<slug>-<HHMMSS> --kind omp --pane <pane2> -- --tools=read,grep,glob --only-mcp=three-brain-tui-none --no-lsp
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
- **Known limits:** OMP extensions and custom tools may still load. Do not add `--no-tools` or `--no-extensions`: Herdr reads OMP's state through an extension. Codex keeps its own thread, worktree and subagent tools. The prompt forbids their use and the tree fingerprint is the check, within the limits `SKILL.md` section 4 lists.
- An adopted pane has whatever permissions the user gave it. For it, read-only is only an instruction, and the tree snapshot is the check.
- If Codex's sandbox fails to start (possible on older cluster kernels), do not switch to `danger-full-access`. Tell the user and ask.
- `agent_not_ready` usually means a startup dialog (login, directory trust). Read the pane and show the user.

## Dispatch

Prompts are files, so there is no shell quoting and the run is reproducible. `--wait` blocks until that agent settles, so start both and wait for both. Run this as one background Bash call:

```bash
herdr agent prompt <codex> "Read $RUN/codex.md and follow it." --wait --timeout 900000 > "$RUN/codex.status.json" 2>&1 &
herdr agent prompt <omp>   "Read $RUN/omp.md and follow it."   --wait --timeout 900000 > "$RUN/omp.status.json" 2>&1 &
wait
```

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

A complete reply holds both `BEGIN <run-id>` and `END <run-id>`. No end line: unfinished. No begin line: the top is cut off, so read more lines. An idle agent with neither may have hit a quota or login error: read the pane. Once the agent is idle, ask for the findings again in pages ("repeat findings 1-5 only, then END <run-id>"). Do not ask a read-only agent to write its reply to a file. Save what you read to `$RUN/<agent>.reply.md`.

Retry a weak answer by narrowing the question, not by restarting the pane. After two failed retries, report that auditor as failed.

## Clean up

Each line of `$(git rev-parse --git-dir)/three-brain-panes` has six tab-separated fields: host, socket, lead pane, pane, kind, name. A line is yours only if the first three match `hostname`, `${HERDR_SOCKET_PATH:--}` and `$HERDR_PANE_ID`. Any other line belongs to another login node, Herdr server or lead session: leave its pane and its line alone, and treat that agent as a user pane.

For each of your lines, `herdr agent list` must show that pane still holding the recorded name. Then:

```bash
herdr pane close <pane>
```

A recorded pane with a different agent is not yours any more. A recorded pane with no agent may now be the user's shell (ids can be reused after a server restart), so show it and ask before closing. The one exception is a pane you split in this round whose `agent start` failed.

Delete a line after its pane is closed. No line means no close. Keep started panes only if the user wants another round; say which are still open.
