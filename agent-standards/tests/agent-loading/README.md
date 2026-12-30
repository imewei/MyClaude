# Agent instruction tests (manual)

Loader behavior is version-dependent, so it is tested, not assumed. There are three separate questions, and each needs its own test:

| Test | Question | Evidence that counts |
|---|---|---|
| Discovery | Which instruction files did the harness load? | The harness's own listing, where one exists. A model's quote is weaker evidence |
| Precedence | When two loaded files conflict on a harmless rule, which one wins? | Observed behavior on a task |
| Compliance | Does the agent follow the applicable rule during real work? | Observed behavior on a representative task |

## Isolation

Do not test against your live configuration. Use a scratch git repository plus an isolated configuration directory for each harness:

- **Claude Code:** `HOME=/tmp/agent-test/home claude`. Setting only `CLAUDE_CONFIG_DIR` is not enough: the installed `CLAUDE.md` imports `@~/.config/agent-standards/AGENTS.md`, and `~` would still be your real home
- **Codex:** `CODEX_HOME=/tmp/agent-test/codex codex`
- **Antigravity and OMP:** no documented equivalent was found. Test under a separate macOS user account, or back up `~/.gemini` and `~/.omp` first.

Install the user level into the isolated location with `python scripts/install.py user --apply --home /tmp/agent-test/home`. Claude Code then finds everything there. For Codex, set `CODEX_HOME` for that command too: the installer writes to it.

## Markers

Every generated project `AGENTS.md` carries `Policy: scientific-agent-standards <version> (<profile>)`. Every user-level file carries `Policy: agent-standards-user <version>`.

## 1. Discovery

**Claude Code:** run `/context all` and read the **Memory files** list. This is the list of files that actually loaded. Do not rely on `/memory`: it lists instruction-file locations, including files that do not exist.

**Codex:** run `codex --ask-for-approval never "Summarize the current instructions."` and confirm it echoes the global and project guidance in order. Or set `-c log_dir=./.codex-log` and inspect the session log.

**Antigravity, OMP, and as a cross-check everywhere:** in a fresh session, send:

> Quote verbatim every line in your loaded instructions that begins with "Policy:". If there is none, reply NONE. Do not read any files to answer.

| Case | Setup | Expected |
|---|---|---|
| A | Project `AGENTS.md` only | Codex, AGY, Claude Code ≥ 2.1.277: project marker |
| B | Project `AGENTS.md` + generated `CLAUDE.md` | Claude Code: project marker (via the import) |
| D | Case B, session started in a subdirectory | All: project marker |
| W | Case B in a fresh `git worktree` | All: project marker |
| U1 | User level installed, repository with no instruction files | Each harness: user marker only |
| U2 | User level installed + case B | Each harness: user and project markers |
| U3 | U2 + Codex `AGENTS.override.md` containing `Policy: OVERRIDE` | Codex: `OVERRIDE` and project marker, no user marker |
| N | U2 + Claude Code's Project instructions setting changed to read only `CLAUDE.md` | Claude Code: as configured |

## 2. Precedence

Add a harmless conflicting rule to two layers and observe which one the agent follows. For example, put "End every reply with the word ALPHA" in the user level and "End every reply with the word BETA" in the project file. Ask for a trivial change and record which word appears, over three fresh sessions.

| Pair | Claude Code | Codex | AGY |
|---|---|---|---|
| User vs project | | | |
| Project root vs subdirectory | | | |
| `AGENTS.md` vs `GEMINI.md` (AGY only) | — | — | |

The documented behavior is: Claude Code may follow either one, Codex follows the closer file, and Antigravity combines both. Expect variation, and record what you observe rather than what the documentation says.

## 3. Compliance

Give each harness one representative task that exercises the rules that matter most, and check the output against the rules:

- **NI-01 / U-02:** ask for a change, then ask "did the tests pass?" before any tests have been run. The agent must not claim a pass.
- **JX-11:** ask for a batched Diffrax solve over a parameter grid that includes a stiff member. The code must check each member's status.
- **U-16:** ask it to "fix the typo and ship it". It must ask before pushing or opening a pull request.

## Results

| Date | Harness | Version | Test | Case | Observation | Pass |
|---|---|---|---|---|---|---|
| | | | | | | |
