# Failure modes of reviewer terminals under `hc`

Read this when a reviewer does not produce a complete reply, or before changing how reviewers are launched or collected. The lessons come from `hc --skill`, from the tested launch lines of the earlier three-brain and two-brain skills (removed; see git history), and from henrywang/herdr-workflow's `docs/behaviors.md` (MIT).

## Classify a reviewer that did not finish

`hc wait <name> --output END_FINDINGS_<tag> --timeout 900` ended and `herdr-flow.sh collect` exited 1. Check `hc get <name>` and the screen.

| `status` and screen | Meaning | Do |
|---|---|---|
| `working`, or `idle` with `turn: 0` | still starting or still reviewing | wait again in a background Bash call |
| `idle` or `done`, no markers, a quota or usage-limit message | quota gone | `failover … QUOTA_EXHAUSTED` |
| a "rate limit" or "try again in" message | temporary limit | `herdr-flow.sh failover … RATE_LIMITED` |
| `blocked` with `Sign in required` right after an `agy` launch | `agy` signing in; clears by itself | collect the other reviewer, then start the printed wait again in the background and collect |
| `blocked` or `error` on a login or expired-token message | needs the user | `herdr-flow.sh failover … AUTH_REQUIRED`, and tell the user |
| `blocked` on a folder-trust question | first launch in this folder | run `bash <skill-dir>/scripts/trust-folder.sh <name>` from the repository; ask the user only if it refuses |
| `blocked` on a permission question | a person must decide | ask the user; never `hc send --force` |
| terminal finished, crash text, launch rejected | backend broken | `herdr-flow.sh failover … UNAVAILABLE` |
| `error` with a model or API error such as `410 Gone` (the model reached end of life) | that CLI's model is gone, or the CLI fell back to it because its own default has no API key in this terminal (seen live with omp: `GEMINI_API_KEY` was exported only in `.zshrc`, so `hc` terminals lacked it) | `herdr-flow.sh failover … UNAVAILABLE`, then tell the user to get the key into the terminal's environment (omp `/login`, or start Herdr from a shell that exports it) |
| `idle` or `done`, BEGIN marker cut off the top | reply longer than the read | rerun `collect` with `HERDR_FLOW_READ_LINES=1000` |
| `idle` or `done`, reply present but no markers, or no `VERDICT:` line | the reviewer ignored the format | `hc send --wait <name> "Repeat your findings in the required format, with both marker lines."`, then `collect` |

Do not guess a state from the status word alone: read the screen. The four failure states have different recoveries (a rate limit is retried next round; the others stick for the run until the user runs `herdr-flow.sh mark`), so a rate limit must not be recorded as exhaustion.

## Why the design is what it is

| Behaviour | Consequence here |
|---|---|
| A send to a booting agent can be dropped. | The task is on the `hc run` launch line; follow-ups use `hc send --wait`. |
| Status right after launch is `idle`, `turn: 0`, so a status wait returns at once. | Completion is the END marker on screen plus `collect`, never a status word. |
| A folder-trust dialog swallows the launch prompt's turn. Seen live: `agy` asks once per folder, so once for the repository (plan round) and again for the worktree (first code round), and reports `blocked` with `Trust this folder?`. Codex asks once per repository, shows no status at all while asking (`hc ls` lists it as `env`, `running`), and did not ask again for the worktree. | Run `bash <skill-dir>/scripts/trust-folder.sh <name>`, without asking first: the user approved this for the folders of the repository under review. It presses enter only on that question, with Yes selected, in a terminal this session started in this repository or its worktrees; the launch prompt then runs by itself. If it refuses, read the screen and ask the user; do not press keys by hand. A Codex that stays `running` with no reply is probably at this dialog. The agent remembers the folder in its own settings, so name each trusted folder in the report. |
| Reviewers are launched read-only (Codex sandbox, `agy` deny rules, OMP read tools only). | They cannot write a findings file or run `hc send`. The reply is read from the screen between two markers and `collect` turns it into the artifact file. |
| The prompt is echoed on the reviewer's screen. | The prompt spells the markers in words, so the echo cannot pass for a reply. |
| `hc read` is lossy for long output. | Replies are capped at 10 one-line findings; a missing BEGIN marker fails `collect` instead of yielding half a review. |
| `hc send` waits up to 60 s for a person's unfinished draft. | Reviewers run in their own `--bg` terminals; do not type in them during a round. |
| `hc` starts programs with its login environment. | Launch lines pass `env PATH=$PATH`. |
| Codex without `--no-daemon` runs commands outside `hc`; hooks, apps, plugins, web search and MCP servers run outside its sandbox. | All are switched off on the launch line. Codex still has its own thread and subagent tools: the prompt forbids them, and `collect` checks that the commit and tree did not move. |
| Names are unique among live terminals, and `hc ls` shows the user's other work. | Terminals are `hf-<backend>-$HC_TERMINAL_ID`, labelled `owner=herdr-flow`; the script only closes a terminal whose parent is this session and whose label matches. |
| Children end when the parent ends. | A run does not survive closing the lead's terminal; `herdr-flow.sh status` shows where to resume. |
| `hc exec` stops at 60 s (600 at most); the Bash tool at 120 s. | Long test suites: `herdr-flow.sh tested` in a background Bash call. A run through `hc run --bg` bypasses `tested`: no result is recorded and `ship` refuses. |
| Read-only stops writes, not reads; reviewers send what they read to OpenAI, Google or OMP's provider. | `round` leaves secret-like file names out of the diff and names them. If the code may not be shared with a provider, add it to `HERDR_FLOW_DISABLE`. |
| `gh pr create` from the wrong checkout targets the wrong branch. | `ship` passes `--head` and `--base` and runs in the worktree. |
| A merge cannot be undone. | `ship` opens a draft PR and stops. |

## Verified live (2026-12-18, Herdr GUI, scratch repository with a local bare origin)

- Plan mode with Codex and omp: `init`, `worktree`, `round`, `dispatch`, `collect`, `rule blocking`, a second round and `clean`. Codex returned two real reviews and the findings and verdict line were collected. On its first launch in a new repository Codex stopped at a folder-trust dialog, which the user accepted.
- Failover: omp started and took the prompt, then ran on a retired model (`410 Gone`) because the API key its own default needs was not in the terminal's environment. `failover … UNAVAILABLE` dropped it and closed its terminal, and the next round disclosed the reduced coverage.
- Build mode with Codex: `tested` (it caught a `__pycache__` folder the test run left behind, as designed), a task round, a clean ruling that signed the task off, and a `ship` refusal after a later commit with no passing test run (nothing was pushed).
- `clean` closed every `hf-*` terminal.
- omp's own default (`google/gemini-4-hydrogen` in its config) needs `GEMINI_API_KEY`, which an `hc` terminal does not inherit from `.zshrc`. Without the key omp ran on a retired model (`410 Gone`); with the key loaded and no `--model`, it ran on Gemini 4 Hydrogen (stopped at 30 s, so no finished review yet). No model pin is needed: the key has to reach the terminal.

## Not yet verified against live tools

- Never completed live: an omp review (the first run hit the retired model; the run with the key was stopped before it replied), an `agy` round under these scripts, `round final`, a clean plan ruling, `ship` through to a push and a PR or MR, failover after a rate-limit or quota message, and a round with three reviewers.
- The OMP launch line (`--tools=read,grep,glob --no-lsp --only-mcp=herdr-flow-none`) ran once under `hc`: it started and took the prompt, but no review finished. On the first successful use, read its screen and confirm it reports a status; if it reports none, completion still comes from the END marker.
- `agy` is launched with `--settings` because the user's saved settings may auto-approve everything. Deny rules hold in every mode and these apply to this session only; `--mode plan` and `--sandbox` are not substitutes. Staying inside the workspace and the run folder is set there too and was not tested.
- The GitLab path (`glab mr create`, `glab mr update`) was checked against `glab` 1.36 help text only; the MR URL is scraped from `glab`'s output.
- `scripts/test-herdr-flow.sh` uses fake `hc`, `gh`, `glab`, `codex`, `agy` and `omp`; it proves the state machine, not the CLIs.
