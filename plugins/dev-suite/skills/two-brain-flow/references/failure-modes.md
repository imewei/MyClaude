# Failure modes of the Codex reviewer terminal under `hc`

Read this when Codex does not produce a complete reply, or before changing how it is launched or collected. The lessons come from `hc --skill`, from `two-brain-gui`'s tested launch lines, and from henrywang/herdr-workflow's `docs/behaviors.md` (MIT).

## Classify a review that did not finish

`hc wait <name> --output END_FINDINGS_<tag> --timeout 100` ended and `flow.sh collect` exited 1. Check `hc get <name>` and the screen.

| `status` and screen | Meaning | Do |
|---|---|---|
| `working`, or `idle` with `turn: 0` | still starting or still reviewing | wait again in a new tool call |
| `idle` or `done`, no markers, a quota or usage-limit message | quota gone | `mark … QUOTA_EXHAUSTED` |
| a "rate limit" or "try again in" message | temporary limit | `mark … RATE_LIMITED` |
| `blocked` or `error` on a login or expired-token message | needs the user | `mark … AUTH_REQUIRED`, and tell the user |
| `blocked` on a trust or permission question | a person must decide | ask the user; never `hc send --force` |
| terminal finished, crash text, launch rejected | Codex broken | `mark … UNAVAILABLE` |
| `idle` or `done`, BEGIN marker cut off the top | reply longer than the read | rerun `collect` with `TWO_BRAIN_FLOW_READ_LINES=1000` |
| `idle` or `done`, reply present but no markers, or no `VERDICT:` line | the reviewer ignored the format | `hc send --wait <name> "Repeat your findings in the required format, with both marker lines."`, then `collect` |

Do not guess a state from the status word alone: read the screen. The four failure states have different recoveries (`references/reviewer.md`), so a rate limit must not be recorded as exhaustion.

## Why the design is what it is

| Behaviour | Consequence here |
|---|---|
| A send to a booting agent can be dropped. | The task is on the `hc run` launch line; follow-ups use `hc send --wait`. |
| Status right after launch is `idle`, `turn: 0`, so a status wait returns at once. | Completion is the END marker on screen plus `collect`, never a status word. |
| A folder-trust dialog swallows the launch prompt's turn. Seen live in three-brain-flow: Codex asks once per repository, shows no status at all while asking (`hc ls` lists it as `env`, `running`), and did not ask again for the worktree. | `hc` leaves the screen alone. Read it, ask the user, and only on their yes press `hc keys <name> enter`; the launch prompt then runs by itself. A Codex that stays `running` with no reply is probably at this dialog. |
| Codex is launched read-only (its sandbox). | It cannot write a findings file or run `hc send`. The reply is read from the screen between two markers and `collect` turns it into the artifact file. |
| The prompt is echoed on the reviewer's screen. | The prompt spells the markers in words, so the echo cannot pass for a reply. |
| `hc read` is lossy for long output. | Replies are capped at 10 one-line findings; a missing BEGIN marker fails `collect` instead of yielding half a review. |
| `hc send` waits up to 60 s for a person's unfinished draft. | The reviewer runs in its own `--bg` terminal; do not type in it during a round. |
| `hc` starts programs with its login environment. | Launch lines pass `env PATH=$PATH`. |
| Codex without `--no-daemon` runs commands outside `hc`; hooks, apps, plugins, web search and MCP servers run outside its sandbox. | All are switched off on the launch line. Codex still has its own thread and subagent tools: the prompt forbids them, and `collect` checks that the commit and tree did not move. |
| Names are unique among live terminals, and `hc ls` shows the user's other work. | The terminal is `tf-codex-$HC_TERMINAL_ID`, labelled `owner=two-brain-flow`; the script only closes a terminal whose parent is this session and whose label matches. |
| Children end when the parent ends. | A run does not survive closing the lead's terminal; `flow.sh status` shows where to resume. |
| `hc exec` stops at 60 s (600 at most); the Bash tool at 120 s. | Long test suites: `hc run --bg --name tests …` then `hc wait tests`, or a background Bash call. |
| Read-only stops writes, not reads; Codex sends what it reads to OpenAI. | `round` leaves secret-like file names out of the diff and names them. If the code may not be shared with OpenAI, do not use this skill for it. |
| `gh pr create` from the wrong checkout targets the wrong branch. | `ship` passes `--head` and `--base` and runs in the worktree. |
| A merge cannot be undone. | `ship` opens a draft PR and stops. |

## Not yet verified against live tools

- `flow.sh` is three-brain-flow's script with `agy` and OMP removed. The Codex launch line is unchanged from three-brain-flow, which ran it live (scratch repository, 2026-12-13). This skill's own script was run live for a full run with a real Codex reviewer (scratch repository with a local remote, 2026-12-13): plan and code rounds, the folder-trust prompt, `worktree`, `tested`, `mark` in an open round, and `ship` up to and including its push. Not run live: opening or updating a pull request (`gh`), the `push` command, and the GitLab path.
- The GitLab path (`glab mr create`, `glab mr update`) was checked against `glab` 1.36 help text only; the MR URL is scraped from `glab`'s output.
- `scripts/test-flow.sh` uses fake `hc`, `gh`, `glab` and `codex`; it proves the state machine, not the CLIs.
