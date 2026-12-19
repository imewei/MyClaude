# Failure modes of reviewer panes under the Herdr TUI

Read this when a reviewer does not produce a complete reply, or before changing how reviewers are launched or collected. Source: the Herdr TUI CLI reference (https://herdr.dev/tui/docs/cli-reference/, 0.9.5) and the herdr-tui-review skill's transport notes. Nothing here has run on a cluster yet.

## Classify a reviewer that did not finish

`herdr agent wait <name>` returned, or timed out, and `herdr-flow.sh collect` exited 1. Check `herdr agent get <name>` and read the pane: `herdr agent read <name> --source recent-unwrapped --lines 80`.

| On the pane | Meaning | Do |
|---|---|---|
| still working | still reviewing | `herdr agent wait <name> --timeout 600000` again, in a background Bash call; do not resubmit |
| a quota or usage-limit message, no reply | quota gone | `herdr-flow.sh failover … QUOTA_EXHAUSTED` |
| a "rate limit" or "try again in" message | temporary limit | `failover … RATE_LIMITED` |
| a login or expired-token message | needs the user, who must sign in on the cluster | `failover … AUTH_REQUIRED`, and tell the user |
| an approval, permission or directory-trust dialog (`agent_blocked`, `agent_not_ready`) | a person must decide | show it to the user; never answer it yourself |
| a crash, or the agent is gone | backend broken | `failover … UNAVAILABLE`; never relaunch with fewer restrictions |
| a model or API error such as `410 Gone` (the model reached end of life) | that CLI's model is gone, or the CLI fell back to it because its own default has no API key in this terminal (seen under the GUI series with omp: `GEMINI_API_KEY` was exported only in `.zshrc`, so `hc` terminals lacked it) | `failover … UNAVAILABLE`, then tell the user to get the key into the terminal's environment (omp `/login`, or start Herdr from a shell that exports it) |
| idle, BEGIN marker cut off the top | reply longer than the read | rerun `collect` with `HERDR_FLOW_READ_LINES=1000` |
| idle, reply present but no markers, or no `VERDICT:` line | the reviewer ignored the format | `herdr agent prompt <name> "Repeat your findings in the required format, with both marker lines."`, then `collect` |
| `agent_prompt_stalled` | submitted, no activity seen | `herdr agent get <name>` and read the pane before deciding |
| `timeout` | the prompt may still have arrived | inspect; do not resubmit blindly |

Do not guess a state from the status word alone: read the pane. A rate limit must not be recorded as exhaustion: a rate limit is retried next round, the others stick for the run until the user runs `herdr-flow.sh mark`.

## Why the design is what it is

| Behaviour | Consequence here |
|---|---|
| Herdr does not document how it passes the arguments after `--`. | Every launch argument is free of spaces and quotes; `agy` takes its deny rules as a settings file, and the script refuses a path with a space. |
| An agent's state is read from its screen or an integration. | Completion is the END marker on the pane plus `collect`, never a status word. |
| Herdr reads OMP's and `agy`'s status through integrations. | If one is missing, ask the user to run `herdr integration install omp` or `herdr integration install antigravity-cli` once on the cluster. Do not install them yourself. |
| Reviewers are launched read-only (Codex sandbox, `agy` deny rules, OMP read tools only). | They cannot write a findings file. The reply is read from the pane between two markers and `collect` turns it into the artifact file. |
| The prompt is echoed on the reviewer's pane. | The prompt spells the markers in words, so the echo cannot pass for a reply. |
| Names are unique on the server and `herdr agent list` shows the user's other work. | Agents are `hf-<backend>-<hash of run and lead pane>`; the script closes only a pane recorded in `<git-dir>/herdr-flow-panes` by this lead (host, socket, lead pane) that still holds the recorded name. |
| Pane ids can be reused after a server restart. | A recorded pane that no longer holds its agent is forgotten, never closed. |
| The Herdr server lives on one node. | After reconnecting through a round-robin login, compare `hostname` before starting new panes. |
| Agents need their model APIs, which compute nodes often lack. | Keep reviewer panes on the node that can reach them; send only test jobs to the scheduler (`references/cluster-tests.md`). |
| Read-only stops writes, not reads; reviewers send what they read off the cluster to OpenAI, Google or OMP's provider. | `round` leaves secret-like file names out of the diff and names them. If the code may not leave the cluster (export-controlled, licensed, embargoed), add the backend to `HERDR_FLOW_DISABLE`. |
| Codex keeps its own thread, worktree and subagent tools. | The prompt forbids them and `collect` checks that the commit and tree did not move. |
| `gh pr create` from the wrong checkout targets the wrong branch. | `ship` passes `--head` and `--base` and runs in the worktree. |
| A merge cannot be undone. | `ship` opens a draft PR and stops. |

## Not yet verified against live tools

- Nothing in the TUI series has run on a cluster. The CLI syntax is taken from the 0.9.5 reference; if a command is rejected, check `herdr --help`.
- The format of `herdr agent list` and `herdr agent get` is not documented: the transport checks only that the recorded name and pane id appear in them.
- The OMP launch line and `agy`'s `--settings` file under Herdr TUI have not been run; read the first launch on screen.
- `scripts/test-transport-herdr.sh` uses a fake `herdr`; it proves the transport logic, not the CLI.
