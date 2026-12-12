# Herdr TUI transport

Commands for driving the Codex and OMP panes. Source: https://herdr.dev/tui/docs/cli-reference/ (0.9.5). The installed version may differ: if a command is rejected, check `herdr --help`. Never run bare `herdr` (it launches the TUI) and never `herdr server stop`.

Only the lead session runs `herdr` commands. Do not delegate them to subagents, because `--current` resolves against the calling pane.

## Preflight on a cluster

```bash
command -v codex; command -v omp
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
herdr pane split --current --direction right --cwd "$PWD" --no-focus
herdr agent start codex-<slug> --kind codex --pane <pane1> -- --sandbox read-only --ask-for-approval never --no-alt-screen

herdr pane split --current --direction down --cwd "$PWD" --no-focus
herdr agent start omp-<slug> --kind omp --pane <pane2> -- --tools=read,grep,glob
```

- Names must match `[a-z][a-z0-9_-]{0,31}` and be unique on the server.
- Right after each split, and before `agent start`, record the pane so that a failed start does not leak it. The record lives in the git directory, so it survives between rounds without touching the worktree:

  ```bash
  echo "<pane> <kind> <name>" >> "$(git rev-parse --git-dir)/three-brain-panes"
  ```
- `--no-alt-screen` keeps Codex's scrollback readable. `--tools` limits OMP's built-in tools to reading, so it has no shell to run `git` and the diff is prepared as a file. MCP or extension tools configured for OMP may still load (not verified), so for OMP the tree snapshot is the real check. Do not add `--no-tools`: it also drops the extension Herdr reads OMP's state through.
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

A complete reply ends with the line `END <run-id>`. If it is missing, the reply is unfinished or truncated. Once the agent is idle, ask for the findings again in pages ("repeat findings 1-5 only, then END <run-id>"). Do not ask a read-only agent to write its reply to a file. Save what you read to `$RUN/<agent>.reply.md`.

Retry a weak answer by narrowing the question, not by restarting the pane. After two failed retries, report that auditor as failed.

## Clean up

Read `$(git rev-parse --git-dir)/three-brain-panes`. A pane listed there is one this skill started, in this round or an earlier one, so reuse it as its own rather than as a user pane. Before closing, `herdr pane get <pane>` and `herdr agent list` must show that it still holds the recorded agent name, or no agent at all. Then:

```bash
herdr pane close <pane>
```

Delete the line after a successful close. No entry means no close. Keep started panes only if the user wants another round; say which are still open.
