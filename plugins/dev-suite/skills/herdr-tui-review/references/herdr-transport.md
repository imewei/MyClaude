# Herdr TUI transport

Commands for driving the reviewer panes. Source: the Herdr TUI CLI reference, https://herdr.dev/tui/docs/cli-reference/ (checked against 0.9.5). The installed version may differ: if a command is rejected, check `herdr --help`. Never run bare `herdr` (it launches the TUI) and never `herdr server stop`.

Only the lead session runs `herdr` commands. Do not delegate them to subagents, because `--current` resolves against the calling pane.

Contents: Preflight · Start the reviewers · Dispatch · Read · Clean up · Tests on a cluster

## Preflight

Check only the reviewers in the roster:

```bash
command -v codex; command -v agy; command -v omp
codex --help | grep -c -- --no-daemon   # 0: this Codex is too old for the launch line below
test -f "${PI_CODING_AGENT_DIR:-$HOME/.omp/agent}/extensions/herdr-omp-agent-state.ts" && echo "omp integration ok"
herdr integration status
```

- A missing CLI is often a `module load` or PATH setup that a new pane also needs. Say so and stop for that reviewer.
- Herdr reads OMP's and `agy`'s status through integrations. If one is missing, ask the user to run `herdr integration install omp` or `herdr integration install antigravity-cli` once on the cluster. Do not install them yourself.
- The Herdr server lives on one node. If expected panes are gone after reconnecting, compare `hostname` (round-robin logins) before starting new ones.
- Agents need network access to their model APIs, which compute nodes often lack. Keep reviewer panes on the node where they can reach it, and send only test jobs to the scheduler.

## Start the reviewers

Always start fresh panes, and never prompt a pane this task did not start: it carries its owner's permissions and context. First close your own panes left from an earlier task (Clean up). A `blocked` pane has an approval dialog open: read it, show the user, never answer it yourself.

One new pane per reviewer in the roster. Take each pane id from `.result.pane.pane_id`; never guess ids. Alternate `right` and `down` so the panes stay readable:

```bash
herdr pane split --current --direction right --cwd "<review worktree>" --no-focus   # first reviewer
herdr pane split --current --direction down --cwd "<review worktree>" --no-focus    # second
```

Right after each split, and before `agent start`, record the pane so that a failed start does not leak it. The record lives in the git directory, so it survives between rounds without touching the worktree:

```bash
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(hostname)" "${HERDR_SOCKET_PATH:--}" "$HERDR_PANE_ID" <pane> <kind> <name> \
  >> "$(git rev-parse --git-dir)/herdr-review-panes"
```

Names match `[a-z][a-z0-9_-]{0,31}` and are unique on the server: use `<kind>-<slug>-<HHMMSS>` with `<slug>` lowercase and at most 19 characters. Herdr does not document how it passes the arguments after `--`, so keep every one free of spaces and quotes (that is why `agy` takes its settings as a file path). A restriction that cannot be applied (feature missing, flag rejected) goes in the report. Never relaunch with fewer restrictions without telling the user.

### codex

Its connectors, hooks, web search and MCP servers run outside its sandbox, so switch them off. The arrays do not survive between Bash calls: run this block in one call.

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

`--no-alt-screen` keeps scrollback readable. `--no-daemon` stops Codex from using a shared background server, so the flags apply to this pane. `--disable hooks` also turns off Herdr's own Codex hook, which only records the session identity; not confirmed in a live run. If Codex's sandbox fails to start (possible on older cluster kernels), do not switch to `danger-full-access`: tell the user and ask.

### agy

The user's saved `agy` settings may auto-approve everything. Deny rules hold in every mode, and `--settings` applies to this session only and takes a file path. Not run live under Herdr TUI: check the first launch on screen.

```bash
REVIEW="<review worktree>"; RUN="$REVIEW/.run"
printf '%s' '{"agentMode":"","toolPermission":"request-review","allowNonWorkspaceAccess":false,"permissions":{"deny":["write_file(*)","command(*)","unsandboxed(*)","mcp(*)","read_url(*)","execute_url(*)","download_url(*)"]}}' > "$RUN/agy-settings.json"
herdr agent start agy-<slug>-<HHMMSS> --kind agy --pane <pane> -- --settings "$RUN/agy-settings.json"
```

If `$RUN` contains a space, stop and tell the user. `agy` may default to a Claude model, the lead's own family: add `--model <a non-Anthropic model>` if the user wants diversity, and say which in the report.

### omp

Add only the flags the installed version has:

```bash
omphelp=$(omp --help) || { echo "cannot read omp --help: OMP not started"; exit 1; }
OMPF=(--tools=read,grep,glob)
for f in --only-mcp=herdr-tui-review-none --no-lsp; do
  if grep -qe "${f%%=*}" <<<"$omphelp"; then OMPF+=("$f"); else echo "not a flag here: ${f%%=*}"; fi
done
herdr agent start omp-<slug>-<HHMMSS> --kind omp --pane <pane> -- "${OMPF[@]}"
```
No `--model` is passed, so OMP uses its own default. If that model is gone (`410 Gone`) or has no API key, add `--model=<value>` (no spaces) to `OMPF` for a model OMP has credentials for. OMP has no list-models flag: ask the user, and do not guess.

`--tools` limits OMP's built-in tools to reading, so it has no shell to run `git` and the diff is prepared as a file. `--only-mcp` loads only the named servers, so a name that matches none should load none; not confirmed on a cluster. Do not add `--no-tools` or `--no-extensions`: Herdr reads OMP's state through an extension. OMP extensions and custom tools may still load.

**Known limits:** no reviewer is confined to the repository for reading. Codex keeps its own thread, worktree and subagent tools. The prompt forbids them and the tree fingerprint is the check. `agent_not_ready` usually means a startup dialog (login, directory trust): read the pane and show the user.

## Dispatch

Prompts are files, so there is no shell quoting and the run is reproducible. `--wait` blocks until that agent settles, so start every reviewer and wait for every one. Run this as one background Bash call, with one line pair per reviewer in the roster:

```bash
REVIEW="<review worktree>"; RUN="$REVIEW/.run"
[ -s "$RUN/codex.md" ] || { echo "missing prompt file in RUN=$RUN: nothing sent"; exit 1; }
herdr agent prompt <codex> "Read $RUN/codex.md and follow it." --wait --timeout 900000 > "$RUN/codex.status.json" 2>&1 & c=$!
herdr agent prompt <agy>   "Read $RUN/agy.md and follow it."   --wait --timeout 900000 > "$RUN/agy.status.json" 2>&1 & a=$!
herdr agent prompt <omp>   "Read $RUN/omp.md and follow it."   --wait --timeout 900000 > "$RUN/omp.status.json" 2>&1 & o=$!
wait "$c"; echo "codex exit=$?"
wait "$a"; echo "agy exit=$?"
wait "$o"; echo "omp exit=$?"
```

Drop the lines of any reviewer that is not in the roster (and its prompt file from the check). A non-zero exit: read that agent's status file.

| Error | Meaning | Do |
|---|---|---|
| `agent_blocked` | A dialog was already open; nothing was sent | Show it to the user |
| `agent_prompt_stalled` | Submitted, no activity seen | `herdr agent get <target>` and read before deciding |
| `agent_not_ready` | A startup dialog is open | Read the pane and show the user |
| `timeout` | The prompt may still have arrived | Inspect; do not resubmit blindly |

Always pass `--timeout`; `agent wait` otherwise waits forever. A settled state is not success: read the reply.

## Read

```bash
herdr agent read <target> --source recent-unwrapped --lines 400
```

A complete reply holds both `BEGIN <run-id>-<n>` and `END <run-id>-<n>`; earlier replies stay on screen, so no other pair counts. No end line: unfinished. No begin line: the top is cut off, so read more lines. An idle agent with neither may have hit a quota or login error: read the pane. Once the agent is idle, ask for the findings again in pages ("repeat findings 1-5 only, between BEGIN and END lines for <run-id>-<n>", with the next `<n>`). Do not ask a read-only agent to write its reply to a file. Save what you read to `$RUN/<agent>.reply.md`.

Retry a weak answer by narrowing the question, not by restarting the pane. After two failed retries, report that reviewer as failed. When a reviewer cannot answer, the pane decides:

| On the pane | Do |
|---|---|
| still working | `herdr agent wait <target> --timeout 600000`; do not resubmit |
| a quota, rate-limit or usage message, no reply | report the message, continue with the others, and state the lost coverage |
| a login or expired-token message | the same; tell the user, who must sign in on the cluster |
| an approval, permission or directory-trust dialog | show it to the user; never answer it yourself |
| a crash, or the agent is gone | report it and continue with the others; never relaunch with fewer restrictions |

A reviewer that did not answer is never counted as having approved, and the lead does not stand in for it.

## Clean up

Each line of `$(git rev-parse --git-dir)/herdr-review-panes` has six tab-separated fields: host, socket, lead pane, pane, kind, name. A line is yours only if the first three match `hostname`, `${HERDR_SOCKET_PATH:--}` and `$HERDR_PANE_ID`. Any other line belongs to another login node, Herdr server or lead session: leave its pane and its line alone, and treat that agent as the user's.

For each of your lines, `herdr agent list` must show that pane still holding the recorded name. Then `herdr pane close <pane>`.

A recorded pane with a different agent is not yours any more. A recorded pane with no agent may now be the user's shell (ids can be reused after a server restart), so show it and ask before closing. The one exception is a pane you split in this round whose `agent start` failed. Delete a line after its pane is closed; no line means no close. Keep started panes only if the user wants another round, and say which are still open.

## Tests on a cluster

Do not run heavy, GPU or MPI tests or compute kernels on a login node; run quick lint and unit tests there only if the site and project allow it. Check where the shell is:

```bash
command -v sbatch qsub bsub
job="${SLURM_JOB_ID:-${PBS_JOBID:-${LSB_JOBID:-${SGE_ROOT:+${JOB_ID:-}}}}}"; echo "${job:-not in an allocation}"
```

With a scheduler and no allocation, submit the project's job script with a blocking submit (SLURM `sbatch --wait`, PBS `qsub -W block=true`, Grid Engine `qsub -sync y`, LSF `bsub -K`) as a background Bash call, and take the job's exit code and log as the gate. If none of these commands exists but the host looks like a login node, ask which scheduler the site uses. A successful submission is not a passing test. If there is no job script, ask for the partition and account rather than guessing. Copy the result to `$RUN/test.log`.
