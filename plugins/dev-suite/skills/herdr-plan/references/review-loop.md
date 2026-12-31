# The review-fix loop

Used for every round: kind `plan` (herdr-plan), `task` and `final` (herdr-build). `<flow>` stands for `bash <skill-dir>/scripts/herdr-flow.sh`. Shell variables do not survive between Bash calls: write literal paths and slugs.

The loop ends in agreement, not in a vote and not in the lead's opinion alone. Every reviewer's reply carries its own `VERDICT: READY` or `VERDICT: NOT_READY`. A round is ruled clean only when every reviewer of that round said `READY` and the lead agrees. The cap is 20 rounds per scope (the plan, each task, the final round); `HERDR_FLOW_ROUNDS` changes it.

Every reviewer on the roster gets the same prompt and reviews the whole target on its own. Agreement between independent reviewers raises priority and proves nothing; a lone dissent is not outvoted, it is checked.

## The loop does not stop by itself

Every `<flow>` command except `clean` prints a `NEXT:` line; `<flow> next <slug>` prints it on demand. It is WAIT (a reviewer is working: wait in the background), ACT (your move) or STOP-USER. Only STOP-USER ends your turn: a sign-off ready to ship, the round cap, no qualified reviewer, a permission question, a trust question that `scripts/trust-folder.sh` refuses. Send a `PushNotification` with the slug and the reason first. A blocking ruling, `collect` exit 1, a clean task ruling, a dropped reviewer and a void round (ACT: rule blocking) all continue the loop.

## One round

1. `<flow> round <slug> <kind> ["<task title>"] [--reviewers codex,agy]` freezes the target (the commit plus `RUN/diff.patch`, secret-like files left out), probes each backend and picks the reviewers. The roster comes from `init`; `--reviewers` overrides it for this round only, which is how the user adds a second opinion mid-run. Exit 2: the cap is reached, go to the user. Exit 3: no qualified reviewer, pause and tell the user; local analysis alone is never reported as cross-model review. Read the file list of `diff.patch` before dispatch: name patterns cannot catch every secret, and every reviewer sends what it reads to its provider.
2. `<flow> dispatch <slug>` starts each reviewer (slowest first) as a fresh `hf-<backend>-$HC_TERMINAL_ID` terminal with its task on the launch line and prints the wait command for each. **Edit nothing until the round is ruled**: an edit voids it.
3. Try `<flow> collect <slug> <backend>` first: `hc wait --output` only sees text printed after it starts, so a reviewer that already answered would never match. If `collect` exits 1, run the printed `hc wait … --output END_FINDINGS_<tag> --timeout 900` in a background Bash call (`run_in_background: true`): its exit wakes you, then collect again. Do not end your turn without that wait in flight. `collect` prints the artifact path (`RUN/<tag>-<backend>.md`) and the verdict. Exit 1: the reply is incomplete. Exit 4: the target moved during the review, the round is void: `rule blocking` and start another round (the PR discloses it).
4. **A reviewer that does not finish.** Check `hc get <name>` and the screen (`hc read <name> --lines 80`), classify it with `references/failure-modes.md`, and run `<flow> failover <slug> <backend> <STATE> "<what the screen said>"`. The reviewer is dropped for the rest of the run and replaced by nobody, because the roster is the user's choice; the PR will say so. First answer a folder-trust question with `bash <skill-dir>/scripts/trust-folder.sh <name>`: that reviewer is not dropped. A permission question goes to the user; never `hc send --force`.
5. **Rule on the findings.** Load `superpowers:receiving-code-review`. Merge duplicates by root cause, then reproduce or check every finding against the code and plan. Append to `RUN/verdicts.md`, per round: each finding as **confirmed**, **rejected** (with the evidence) or **unverified** (what is missing). Reviewers read this file in the next round and must accept a rejection or dispute it with new evidence, which is how a disagreement converges instead of repeating. With three or more reviewers, a finding only one of them reports is checked the same way: a second opinion is a reason to look, not a reason to agree.
6. Close the round:
   - `<flow> rule <slug> clean` when every reviewer said `READY` and you confirmed no blocker or major finding. The script refuses if a reviewer is missing or said `NOT_READY`.
   - otherwise `<flow> rule <slug> blocking "<open items>"`. Fix the confirmed findings, record the rejected ones, and start the next round.
7. Any change after a clean round, even a minor fix, needs another round: `ship` only accepts the exact commit the reviewers signed off.
8. At the cap without agreement, change nothing more: list the exact open items and who holds which position, and ask the user. If they want more rounds, raise the cap for that command (`HERDR_FLOW_ROUNDS=25 <flow> round …`).

With some reviewers unavailable, "all agents" means the lead and the reviewers that remain, and the PR says so. With none, there is no clean ruling.

## Roster changes

The user may add `agy` or `omp` mid-run ("add agy for the next round"): pass `--reviewers codex,agy` to `round`. Any other name is not supported yet: say so and ask. `<flow> mark <slug> <backend> <STATE> "<reason>"` records a state the user reports (a quota that reset, a login that expired).
