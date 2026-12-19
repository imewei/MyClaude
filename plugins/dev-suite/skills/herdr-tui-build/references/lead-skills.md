# Lead skills: where superpowers and dev-suite fit and where herdr-build wins

The lead (Claude) loads these with the Skill tool; reviewers cannot use them. `superpowers` is a separate plugin: use a skill only if it is in the available-skills list, name any missing one in the final report, and adopt its routine from the table when it is missing.

| Step | Skill | What it brings |
|---|---|---|
| Build a task | `superpowers:subagent-driven-development` with `superpowers:test-driven-development`; `superpowers:executing-plans` for tightly coupled tasks or inline execution | disciplined implementation in the worktree, one task at a time |
| Lead pass on a task, before its round | `dev-suite:code-review` | a checklist review of the task's diff |
| A test or build fails, or a finding shows a bug | `superpowers:systematic-debugging` | root cause before another change |
| The failure is numerical (NaN/inf, JAX tracing, Julia dispatch, shapes) | `dev-suite:smart-debug` | the scientific-code debugging checklist, before diagnosing |
| Ruling on findings | `superpowers:receiving-code-review` | verify each finding instead of agreeing with it |
| Before ship | `superpowers:verification-before-completion` | evidence before any claim of done |
| After the PR or MR is open | `dev-suite:review-pr` | six report-only review passes over the PR |

If `dev-suite:code-review` or `dev-suite:smart-debug` is missing, adopt the routine: review the diff on correctness, readability, architecture, security and performance; for a numerical failure check shapes, dtypes, tracing and stability before blaming logic.

## The per-task loop around those skills

For each task: build it, lead pass, tests, then the reviewers' round. Give `dev-suite:code-review` the task's diff (`git -C <worktree> diff <task_base>...HEAD` into a file in `RUN`) **in place of its own diff step**: on committed work it would stop with "Nothing to review". Do not pass `--comment`. The lead pass is not independent coverage; keep it out of the reviewers' prompts, which the script writes.

## Committing: `dev-suite:commit`

`/dev-suite:commit` is a slash command the user types; the model cannot invoke it. Adopt its routine for every commit, and the user may type it themselves at any commit. Stage by name (never `git add -A`), then a conventional commit `type(scope): imperative subject`, at most 50 characters, lowercase after the colon, no period, a body that explains why, no AI attribution, one logical change per commit. Commit only; `herdr-flow.sh ship` pushes, after the gates.

## Where herdr-build wins

- **`herdr-flow.sh worktree` makes the worktree.** `executing-plans` and `subagent-driven-development` start by calling `superpowers:using-git-worktrees`; point them at the worktree in `herdr-flow.sh status` instead. The state file must own the path and the base commit.
- **One task at a time.** `subagent-driven-development` would run the whole plan in a row. Dispatch the implementer for the next task only after the previous task's round is ruled clean, because each round reviews exactly one task's commits.
- **Their built-in reviews are not independent coverage.** The per-task and final reviews inside those skills, and `superpowers:requesting-code-review`, are Claude subagents, the same family as the author. Let them run; they catch things early. They are not counted in the PR's review coverage.
- **Do not invoke `superpowers:finishing-a-development-branch`; go on to Stage 3.** Both build skills end there, and it offers to merge or open a PR by itself. `herdr-flow.sh ship` is the only way out, because it holds the gate. Fixes that its final review wants after the last task go through `round final`.
- **An unclear or unverifiable finding is recorded `unverified` and put back to the reviewer next round, never to the user.** `superpowers:receiving-code-review` says to stop and ask; in this loop the verdicts file is where that question goes.
- **Keep your conclusions out of reviewer prompts.** Do not send reviewers your own findings or hypotheses, in the launch or in a follow-up.
- **Edit nothing during an open round.** A skill that wants to fix something between `round` and `rule` waits; an edit there voids the round (`collect` exits 4).
- **Round caps stay.** `systematic-debugging` stops after three failed fixes to question the design. Note it in `verdicts.md` and tell the user in the same turn (PushNotification, or print it as your last line), then keep going without waiting; it does not add review rounds.
- **`review-pr` is a Claude review too.** It runs after `ship`; its findings are checked like any other, and its fixes go out through `herdr-flow.sh push`, which records them as commits after the last cross-model sign-off. It fetches with `gh`; for a GitLab merge request hand it the worktree's `git diff <base>...HEAD` instead.
- **Publish nothing.** No push, PR, comment or merge from any of these skills; only `herdr-flow.sh ship` and `push` publish.
