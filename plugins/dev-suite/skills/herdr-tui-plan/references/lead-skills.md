# Lead skills: where superpowers fits and where herdr-plan wins

The lead (Claude) loads these with the Skill tool; reviewers cannot use them. `superpowers` is a separate plugin: use a skill only if it is in the available-skills list, name any missing one in the final report, and follow `SKILL.md` alone for that stage.

| Stage | Skill | What it brings |
|---|---|---|
| 2 Spec | `superpowers:brainstorming` | scope, approaches and acceptance criteria settled with the user, saved as a spec |
| 3 Plan | `superpowers:writing-plans` | a task-by-task plan with exact files, tests and commands |
| 3 Plan | `superpowers:test-driven-development` (read, not run) | every task shaped as red, green, refactor, so the plan carries the tests |
| 4 Ruling on findings | `superpowers:receiving-code-review` | verify each finding instead of agreeing with it |
| 4 A flaw you cannot explain | `superpowers:systematic-debugging` | find the cause in the spec or plan before editing it |
| 5 Before delivery | `superpowers:verification-before-completion` | evidence (file list, sign-offs) before any claim of done |

## Committing: `dev-suite:commit`

`/dev-suite:commit` is a slash command the user types; the model cannot invoke it. The lead adopts its routine for every commit in this run, and the user may type the command themselves at any commit if they prefer. The routine:

- Stage the files by name (never `git add -A`) and read `git status --porcelain` first.
- Conventional commit, `docs(<scope>): <imperative subject>`, at most 50 characters, lowercase after the colon, no period. A body explains why, wrapped at 72.
- Technical and factual: no AI attribution, no marketing words, no vague terms.
- One logical change per commit, so the spec and the plan are separate commits.
- Commit only. Do not push: `herdr-flow.sh ship` pushes, after the gates.

## Where herdr-plan wins

- **Everything happens in the worktree.** `herdr-flow.sh worktree` creates it. The spec and the plan are written there, under `docs/superpowers/specs/` and `docs/superpowers/plans/`, using absolute paths (`<worktree>/docs/superpowers/...`), because your shell stays in the main checkout. `superpowers:using-git-worktrees` is not used: the state file must own the path and the base commit.
- **They commit, here, in the worktree.** `brainstorming` and `writing-plans` both save and commit their document. Let them, with the routine above, on the branch `plan/<slug>`. The reviewers see committed work only.
- **Their built-in review is not independent coverage.** The spec and plan reviewer subagents are Claude, the same family as the author. Let them run; they catch things early. They are not counted in the PR's review coverage.
- **The hand-off question is not asked.** `writing-plans` ends by asking how to execute. Do not ask it: this skill ends at the PR. Tell the user at the end that `herdr-build` builds the merged plan.
- **Edit nothing during an open round.** A skill that wants to change something between `round` and `rule` waits; an edit there voids the round.
- **Keep your conclusions out of reviewer prompts.** The script writes the prompts. Do not send reviewers your own findings or hypotheses.
- **Round caps stay.** `systematic-debugging` stops after three failed fixes to question the design. Note it in `verdicts.md` and tell the user in the same turn (PushNotification, or print it as your last line), then keep going without waiting; it does not add review rounds.
- **Publish nothing.** No push, PR, comment or merge from any of these skills; only `herdr-flow.sh ship` publishes, and the plan PR may carry documents only.
