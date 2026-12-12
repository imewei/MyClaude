---
name: three-brain
description: |
  This skill should be used inside the Herdr TUI (`HERDR_ENV=1`), typically on an HPC cluster, to orchestrate three agents: Claude Code (lead), Codex and OMP (read-only auditors). Use it for multi-agent code review, implementation verification, root-cause debugging and cross-analysis: "ask codex", "ask omp", "second opinion", "cross-check", "use all three", "verify this against the spec", a high-risk change (auth, billing, migrations, secrets, infra), or the same bug failing twice. Do NOT use when `HC_TERMINAL_ID` is set (that is the Herdr GUI, driven by `hc`), or for ordinary Q&A and simple edits.
compatibility: Herdr TUI (https://herdr.dev/tui/docs/) with `herdr`, `jq`, `git`, `codex` and `omp` on PATH.
---

# Three-Brain: Claude + Codex + OMP on Herdr TUI

The current Claude session leads: it implements, gates, dispatches, verifies and fixes. Codex and OMP audit the same frozen change from two different angles and never edit it.

| Agent | Role | Writes files | Lens |
|---|---|---|---|
| `claude` (this session) | Lead implementer and arbiter | yes | implementation, gates, deduplication, verification, fixes |
| `codex` | Correctness and domain auditor | no | algorithms and numerics, boundary conditions, failure modes, regressions, test gaps |
| `omp` | Structure and contract reviewer | no | type invariants, API contracts, module boundaries, plan-to-code parity, dead or unowned state |

The lenses differ so that the two auditors do not return the same generic feedback. If the user asks for only one of them, run only that one.

## 1. Gate the runtime

```bash
[ "${HERDR_ENV:-}" = 1 ] && [ -z "${HC_TERMINAL_ID:-}" ] && command -v herdr && command -v jq && command -v git
```

If this fails, say which condition failed and stop. `HC_TERMINAL_ID` means Herdr GUI, and no `HERDR_ENV` means a plain terminal; neither is this skill's job. Never call `hc` from here, and never fall back to running `codex exec` or `omp -p` directly.

Read `references/herdr-transport.md` before the first `herdr` command. It has the discovery, spawn, dispatch, read and cleanup commands, and the cluster pitfalls.

### Command map

| Step | Command |
|---|---|
| List agents | `herdr agent list` |
| New pane | `herdr pane split --current --direction right --cwd "$PWD" --no-focus` |
| Start agent | `herdr agent start <name> --kind codex\|omp --pane <id> -- <read-only flags>` |
| Prompt and wait | `herdr agent prompt <target> "<text>" --wait --timeout 900000` |
| Wait only | `herdr agent wait <target> --timeout 600000` |
| Read reply | `herdr agent read <target> --source recent-unwrapped --lines 400` |
| Close own pane | `herdr pane close <id>` |

## 2. Pick the mode

| Mode | Gate before dispatch | Auditors receive |
|---|---|---|
| **Review** | change complete, frozen, tests pass | diff, spec, plan |
| **Verify** | same as Review | requirement list, diff, test log |
| **Debug** | failure reproduced and logged, tree frozen (tests need not pass) | failing command, log, suspect paths |
| **Cross-analysis** | a question or two competing explanations, tree frozen | the question and the evidence |

## 3. Freeze the target

Run from the repository root. Create a private run directory **outside the worktree on a shared filesystem**, and reuse its literal path afterwards (shell variables do not survive between Bash calls):

```bash
umask 077; RUN="${SCRATCH:-$HOME/.cache}/three-brain/$(basename "$PWD")-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$RUN"; echo "$RUN"
```

- **Frozen** means `git diff --quiet` succeeds and no untracked file belongs to the change. Stage the change's files by name. Commit only if the user asked.
- **BASE** is `HEAD` for uncommitted work, or the merge-base with the target branch for a branch.

```bash
git diff --cached "$BASE" -- . ':(exclude,glob)**/.env*' ':(exclude,glob)**/secrets/**' \
  ':(exclude,glob)**/*.pem' ':(exclude,glob)**/*.key' ':(exclude,glob)**/*credential*' > "$RUN/review.diff"
```

An agent pane can open any file under the repository, so the exclusion also goes into its prompt. If the change sits entirely in secret files, do not dispatch. Redact tokens and connection strings from logs before writing them to `$RUN`.

### Tests on a cluster

Do not run heavy, GPU or MPI tests or compute kernels on a login node; run quick lint and unit tests there only if the site and project allow it. Check where the shell is:

```bash
command -v sbatch; echo "${SLURM_JOB_ID:-not in an allocation}"
```

With a scheduler and no allocation, submit the project's job script with a blocking submit (`sbatch --wait`, `qsub -W block=true`, `bsub -K`) as a background Bash call, and take the job's exit code and log as the gate. A successful submission is not a passing test. If there is no job script, ask for the partition and account rather than guessing. Copy the result to `$RUN/test.log`.

## 4. Dispatch in parallel

1. Discover idle `codex` and `omp` panes; start only the missing kind, with its tools restricted at launch.
2. Write `$RUN/codex.md` and `$RUN/omp.md` from `references/dispatch-templates.md`. Give absolute paths.
3. Snapshot the tree, then prompt both at once:

```bash
{ git rev-parse HEAD; git --no-optional-locks status --porcelain; git diff HEAD | git hash-object --stdin; } > "$RUN/tree.before"
```

Edit nothing until both auditors settle. Then confirm the tree did not move:

```bash
{ git rev-parse HEAD; git --no-optional-locks status --porcelain; git diff HEAD | git hash-object --stdin; } | diff "$RUN/tree.before" -
```

Any difference must be explained before continuing (a scheduler log appearing is one thing, an edited source file is another). Report an auditor write to the user; do not revert it silently.

## 5. Cross-analyze and verify

A finding is a hypothesis, not an instruction.

1. Merge duplicates by root cause. Agreement between both auditors raises priority but proves nothing.
2. Check every finding yourself against the code, spec and plan, with a reproduction or test where one is possible (on the cluster, through the scheduler).
3. Label each **confirmed**, **rejected** (with the reason) or **unverified** (with what is missing). Write the list to `$RUN/verdicts.md`.
4. For a conflict or an important finding you cannot settle, run one cross-examination round: send each auditor the other's claim (Template D). One round, then decide.
5. In Review and Verify, fix confirmed findings within the task's scope. In Debug, fix the root cause once it is reproduced. Re-run the gate.

After fixes, run another audit round only if the user asks or a CRITICAL fix changed the design.

## 6. Clean up and report

Close only panes this run started (see the transport reference). Leave the user's panes running.

```text
[three-brain] <mode> of <target> (BASE..HEAD or staged)
Auditors: codex <started restricted | adopted> <answered | failed>; omp <...>
## Codex Code Review
<findings with verdicts>
## OMP Code Review
<findings with verdicts>
## Result
confirmed and fixed: N · rejected: N (reasons) · unverified: N
Tests: <command, job id, exit code>   Run files: <RUN path>
```

If an auditor failed or was skipped, say so. Never write a review section for a model that did not answer, and never stand in for it yourself without labelling the section `[Claude Fallback]`.

## When to route without being asked

Once this skill is loaded, announce in one line and dispatch `codex` when active work touches authentication, billing, migrations, deployment, permissions or secrets (describe secret changes in prose; never name those files to a pane), or when the same command or bug has failed twice after an attempted fix (Debug mode).
