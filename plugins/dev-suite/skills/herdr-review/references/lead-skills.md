# Lead skills

The lead (Claude) runs its own pass before dispatch by loading these skills with the Skill tool. The reviewers cannot use them, so the lead pass is extra coverage, not independent coverage. `superpowers` and `mattpocock-skills` are separate plugins: use a skill only if it is in the available-skills list. If one is missing, adopt its routine as summarised below, and name it in the report.

## Which skills

| Mode | Load | Routine to adopt if a skill is missing |
|---|---|---|
| Review, Verify | `dev-suite:code-review`, `mattpocock-skills:code-review`, `code-review-and-quality` | review the diff on five axes (correctness, readability, architecture, security, performance) and check it against the spec: standards first, then spec parity |
| Debug | `superpowers:systematic-debugging`, `mattpocock-skills:diagnosing-bugs` | reproduce, gather evidence, form one hypothesis at a time, test it, fix the root cause, then confirm |
| Debug with NaN/inf, JAX tracing, Julia dispatch, shape or numerical failures | add `dev-suite:smart-debug` | check shapes, dtypes, tracing and numerical stability before blaming logic |
| Cross-analysis with competing explanations | `superpowers:systematic-debugging` | rank hypotheses by the evidence that would disprove each |

Give each review skill `$RUN/review.diff` as the change to review, **in place of its own diff step**: on a committed branch `dev-suite:code-review` stops with "Nothing to review", and `mattpocock-skills:code-review` sees only commits. Give `mattpocock-skills:code-review` BASE as its fixed point and the spec path. `dev-suite:smart-debug` is for numerical and scientific code; for other failures, `systematic-debugging` and `diagnosing-bugs` are the whole lead pass.

Run the three review skills once and merge their findings by root cause before you check them. Overlap between them is one lens, not three opinions.

## Where `SKILL.md` wins

- **When to run:** before the `tree.before` snapshot, never while a reviewer works. Tests and probes write files, which would later read as a reviewer write. If a pass changed a file, redo section 3.
- **Review and Verify:** once, in round 1. Check its findings like any other, fix the confirmed ones, freeze again, then dispatch.
- **Debug:** before dispatch, reproduce and investigate only; the fix is step 5 of section 6. Remove temporary instrumentation before the snapshot. Apply the skills' method in every round.
- **Independence:** keep your findings and hypotheses out of the reviewers' prompts. "Already tried" holds attempts and results only.
- **Publish nothing:** no PR comments, posts, commits or pushes from this skill. Do not pass `--comment` or `--post` to a review skill.
- **Round limit:** `superpowers:systematic-debugging` stops after 3 failed fixes to question the design. The limit here stays at 20 rounds: at the third failed fix, tell the user, put the design question in the next prompt, and continue unless they say stop.

Add to the report: `Lead pass: <skills used | adopted | missing>`.
