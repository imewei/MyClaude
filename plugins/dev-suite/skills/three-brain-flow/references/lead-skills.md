# Lead skills: where superpowers fits and where three-brain-flow wins

The lead (Claude) loads these with the Skill tool; reviewers cannot use them. `superpowers` is a separate plugin: use a skill only if it is in the available-skills list, name any missing one in the final report, and follow `SKILL.md` alone for that stage.

| Stage | Skill | What it brings |
|---|---|---|
| 1 Requirements | `superpowers:brainstorming` | scope and acceptance criteria settled with the user |
| 1 Plan | `superpowers:writing-plans` | a task-by-task plan with exact tests |
| 2 Build | `superpowers:subagent-driven-development` with `superpowers:test-driven-development`; `superpowers:executing-plans` for coupled tasks or inline execution | disciplined implementation in the worktree |
| 2, 3 A fix that fails | `superpowers:systematic-debugging` | root cause before another change |
| 3 Ruling on findings | `superpowers:receiving-code-review` | verify each finding instead of agreeing with it |
| 4 Before ship | `superpowers:verification-before-completion` | evidence before any claim of done |
| 4 After the PR or MR is open | `dev-suite:review-pr` | six report-only review passes over the PR |

## Where three-brain-flow wins

Each of these skills has its own idea of where files go and what happens next. Inside this workflow:

- **Nothing is committed before the worktree exists.** `brainstorming` saves a design to `docs/superpowers/specs/` and commits it; `writing-plans` saves to `docs/superpowers/plans/`. Here the agreed request goes to `RUN/request.md` and the plan to `RUN/plan.md`, uncommitted, so the main checkout stays untouched. If the user wants them in the repository, copy them into the worktree after `flow.sh worktree` and commit there.
- **The hand-off question is Stage 1 step 5.** `writing-plans` ends by asking which execution approach to use. Skip that until the plan round is ruled, then ask the user once: build or not, and inline or with subagents.
- **`flow.sh worktree` makes the worktree.** `executing-plans` and `subagent-driven-development` start by calling `superpowers:using-git-worktrees`; point them at the worktree in `flow.sh status` instead. The state file must own the path and the base commit.
- **Their built-in reviews are not independent coverage.** Per-task and final reviews in those two skills, and `superpowers:requesting-code-review`, are done by Claude subagents, the same model family as the author. Let them run; they catch things early. They do not replace Stage 3 and are not counted in the PR's review coverage.
- **Stop before `superpowers:finishing-a-development-branch`.** Both build skills end there, and it offers to merge or open a PR by itself. Go to Stage 3 instead; `flow.sh ship` is the only way out, because it holds the gate.
- **Keep your conclusions out of reviewer prompts.** The script writes the prompts; do not send reviewers your own findings or hypotheses, in the launch or in a follow-up.
- **Edit nothing during an open round.** A skill that wants to fix something between `round` and `rule` waits; an edit there voids the round (`collect` exits 4).
- **Round caps stay.** `systematic-debugging` stops after three failed fixes to question the design. Tell the user at that point; it does not add review rounds.
- **`review-pr` is a Claude review too.** It runs after `ship`, its findings are checked like any other, and its fixes go out through `flow.sh push`, which records them as commits after the last cross-model sign-off. It fetches with `gh`; for a GitLab merge request hand it the worktree's `git diff <base>...HEAD` instead.
- **Publish nothing.** No push, PR, comment or merge from any of these skills; only `flow.sh ship` and `flow.sh push` publish.
