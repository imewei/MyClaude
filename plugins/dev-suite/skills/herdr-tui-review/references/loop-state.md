# Keeping a review loop alive

The review skills have no state engine, so the loop's state lives in one file the lead rewrites. Its job is to survive a context compaction and to tell the Stop hook whether the lead owes a move.

## The state file

Path: `$(git rev-parse --git-common-dir)/herdr-review-state.md`. It sits inside `.git`, so the reviewers' tree fingerprint never sees it change. Rewrite it after dispatch and after every step, one `key: value` per line:

- `review`: the review worktree; `run`: `$RUN`; `base`: BASE; `mode`; `roster`; `round`.
- `owner`: the value of `$HERDR_PANE_ID`. The Stop hook then leaves other sessions in this repository alone.
- `n`: the request number for each reviewer, and `sent`: what was already sent, so a send is never repeated after a compaction.
- `next:` ACT (your move), WAIT (a reviewer is working and its background wait is in flight) or STOP-USER, followed by what to do.

Do what `next:` says. A `next: ACT` makes the Stop hook block one premature stop, and so does a `next: WAIT` older than 20 minutes (the wait has ended; rewrite the line after every collect so it stays current). STOP-USER never blocks.

## After a compaction

Read the state file first, then `$RUN/verdicts.md` and the newest `round-<r>` folder (r is the round just finished). Do not send a prompt that `sent` already lists.

## Not stops

A blocking round, an incomplete reply, a dropped reviewer and a failing test continue the loop. End your turn only on WAIT with the wait running in the background, or on STOP-USER. At a STOP-USER send a `PushNotification` with the reason first; if that tool is missing, print the reason as your last line.

## Permission prompts

A prompt stops an unattended loop with nothing to show it. Run `herdr`, the review-worktree commands and `git worktree add` outside the Bash sandbox from the first call, and ask the user once to allow them (`Bash(herdr:*)`, or `/fewer-permission-prompts`). The user edits the settings; you do not.

The pane ids are in `$(git rev-parse --git-dir)/herdr-review-panes`; read them after a compaction too.
