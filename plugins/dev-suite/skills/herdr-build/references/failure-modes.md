# Failure modes of reviewer terminals under `hc`

Read this when a reviewer does not produce a complete reply, or before changing how reviewers are launched or collected. The lessons come from `hc --skill`, from the tested launch lines of the earlier three-brain and two-brain skills (removed; see git history), and from henrywang/herdr-workflow's `docs/behaviors.md` (MIT).

## Classify a reviewer that did not finish

`hc wait <name> --output END_FINDINGS_<tag> --timeout 100` ended and `herdr-flow.sh collect` exited 1. Check `hc get <name>` and the screen.

| `status` and screen | Meaning | Do |
|---|---|---|
| `working`, or `idle` with `turn: 0` | still starting or still reviewing | wait again in a new tool call |
| `idle` or `done`, no markers, a quota or usage-limit message | quota gone | `failover … QUOTA_EXHAUSTED` |
| a "rate limit" or "try again in" message | temporary limit | `herdr-flow.sh failover … RATE_LIMITED` |
| `blocked` with `Sign in required` right after an `agy` launch | `agy` signing in; clears by itself | collect the other reviewer, then check again |
| `blocked` or `error` on a login or expired-token message | needs the user | `herdr-flow.sh failover … AUTH_REQUIRED`, and tell the user |
| `blocked` on a trust or permission question | a person must decide | ask the user; never `hc send --force` |
| terminal finished, crash text, launch rejected | backend broken | `herdr-flow.sh failover … UNAVAILABLE` |
| `idle` or `done`, BEGIN marker cut off the top | reply longer than the read | rerun `collect` with `HERDR_FLOW_READ_LINES=1000` |
| `idle` or `done`, reply present but no markers, or no `VERDICT:` line | the reviewer ignored the format | `hc send --wait <name> "Repeat your findings in the required format, with both marker lines."`, then `collect` |

Do not guess a state from the status word alone: read the screen. The four failure states have different recoveries (a rate limit is retried next round; the others stick for the run until the user runs `herdr-flow.sh mark`), so a rate limit must not be recorded as exhaustion.

## Why the design is what it is

| Behaviour | Consequence here |
|---|---|
| A send to a booting agent can be dropped. | The task is on the `hc run` launch line; follow-ups use `hc send --wait`. |
| Status right after launch is `idle`, `turn: 0`, so a status wait returns at once. | Completion is the END marker on screen plus `collect`, never a status word. |
| A folder-trust dialog swallows the launch prompt's turn. Seen live: `agy` asks once per folder, so once for the repository (plan round) and again for the worktree (first code round), and reports `blocked` with `Trust this folder?`. Codex asks once per repository, shows no status at all while asking (`hc ls` lists it as `env`, `running`), and did not ask again for the worktree. | `hc` leaves the screen alone. Read it, ask the user, and only on their yes press `hc keys <name> enter`; the launch prompt then runs by itself. A Codex that stays `running` with no reply is probably at this dialog. |
| Reviewers are launched read-only (Codex sandbox, `agy` deny rules, OMP read tools only). | They cannot write a findings file or run `hc send`. The reply is read from the screen between two markers and `collect` turns it into the artifact file. |
| The prompt is echoed on the reviewer's screen. | The prompt spells the markers in words, so the echo cannot pass for a reply. |
| `hc read` is lossy for long output. | Replies are capped at 10 one-line findings; a missing BEGIN marker fails `collect` instead of yielding half a review. |
| `hc send` waits up to 60 s for a person's unfinished draft. | Reviewers run in their own `--bg` terminals; do not type in them during a round. |
| `hc` starts programs with its login environment. | Launch lines pass `env PATH=$PATH`. |
| Codex without `--no-daemon` runs commands outside `hc`; hooks, apps, plugins, web search and MCP servers run outside its sandbox. | All are switched off on the launch line. Codex still has its own thread and subagent tools: the prompt forbids them, and `collect` checks that the commit and tree did not move. |
| Names are unique among live terminals, and `hc ls` shows the user's other work. | Terminals are `hf-<backend>-$HC_TERMINAL_ID`, labelled `owner=herdr-flow`; the script only closes a terminal whose parent is this session and whose label matches. |
| Children end when the parent ends. | A run does not survive closing the lead's terminal; `herdr-flow.sh status` shows where to resume. |
| `hc exec` stops at 60 s (600 at most); the Bash tool at 120 s. | Long test suites: `hc run --bg --name tests …` then `hc wait tests`, or a background Bash call. |
| Read-only stops writes, not reads; reviewers send what they read to OpenAI, Google or OMP's provider. | `round` leaves secret-like file names out of the diff and names them. If the code may not be shared with a provider, add it to `HERDR_FLOW_DISABLE`. |
| `gh pr create` from the wrong checkout targets the wrong branch. | `ship` passes `--head` and `--base` and runs in the worktree. |
| A merge cannot be undone. | `ship` opens a draft PR and stops. |

## Not yet verified against live tools

- Nothing in `herdr-flow.sh` has run live. Its launch lines and state machine come from the earlier `three-brain-flow` skill (removed; see git history), which ran live once (scratch repository, 2026-12-13): `round`, `dispatch`, `collect`, `rule`, `worktree`, `tested` and the `ship` gates, with real Codex and `agy` reviewers on a plan round and a code round. Not run live there: failover, OMP, a push, a PR or MR. New here and never run live: per-task rounds, three-reviewer rounds, the plan-mode PR.
- The OMP launch line (`--tools=read,grep,glob --no-lsp --only-mcp=herdr-flow-none`) has not been run under `hc`. On first use, read its screen: confirm it started, took the prompt, and reports a status. If it reports none, completion still comes from the END marker.
- `agy` is launched with `--settings` because the user's saved settings may auto-approve everything. Deny rules hold in every mode and these apply to this session only; `--mode plan` and `--sandbox` are not substitutes. Staying inside the workspace and the run folder is set there too and was not tested.
- The GitLab path (`glab mr create`, `glab mr update`) was checked against `glab` 1.36 help text only; the MR URL is scraped from `glab`'s output.
- `scripts/test-herdr-flow.sh` uses fake `hc`, `gh`, `glab`, `codex`, `agy` and `omp`; it proves the state machine, not the CLIs.
