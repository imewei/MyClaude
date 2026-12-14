# Lead skills

For code targets, the lead (Claude) adds its own pass by loading a skill with the Skill tool. Codex cannot use these. `superpowers` and `mattpocock-skills` are separate plugins: use a skill only if it is in the available-skills list, and name any missing one in the report. Without `mattpocock-skills:code-review`, use `dev-suite:code-review`, spec or not; for any other missing skill, follow `SKILL.md` alone.

## Which skill

| Mode and case | Skill |
|---|---|
| Review or Verify, with a written spec, plan or issue | `mattpocock-skills:code-review`: give it BASE as the fixed point and the spec path |
| Review or Verify, otherwise | `dev-suite:code-review` with no argument (its PR mode posts to GitHub) |
| Debug, any failure | `superpowers:systematic-debugging` |
| Debug, also when flaky, hard to reproduce or a performance regression | add `mattpocock-skills:diagnosing-bugs` |
| Debug, also for NaN/inf, JAX tracing, Julia dispatch, shape or numerical failures | add `dev-suite:smart-debug` |

Give either review skill `$RUN/review.diff` as the change to review, **in place of its own diff step**: on a committed branch `dev-suite:code-review` would stop with "Nothing to review", and `mattpocock-skills:code-review` sees only commits.

## Where `SKILL.md` wins

- **When to run:** before the `tree.before` snapshot, never while the auditor works. Tests and probes write files, which would later read as an auditor write. If a pass changed a file, redo section 3.
- **Review and Verify:** once, in round 1. Check its findings like any other, fix the confirmed ones, freeze again, then dispatch.
- **Debug:** before dispatch, reproduce and investigate only; the fix is step 5 of the cross-analysis section. Remove temporary instrumentation before the snapshot. Apply the skill's method in every round.
- **Independence:** keep your findings and hypotheses out of the auditor's prompts, except in a Template D challenge after it has replied. "Already tried" holds attempts and results only. Your pass is not independent coverage.
- **Publish nothing:** no PR comments, posts, commits or pushes from these skills.
- **Round limit:** `superpowers:systematic-debugging` stops after 3 failed fixes to question the design. The limit here stays at 10 rounds: at the third failed fix, tell the user, put the design question in the next prompt, and continue unless they say stop.
- **Cluster:** anything these skills run follows "Tests on a cluster" (section 3); nothing heavy on a login node.

Add to the report: `Lead pass: <skills used | missing>`.
