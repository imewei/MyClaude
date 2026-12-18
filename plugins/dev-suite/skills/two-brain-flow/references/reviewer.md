# The reviewer: Codex's states, claims and configuration

Read this when Codex is missing or fails, or before telling the user what a round proved. `scripts/flow.sh` implements everything below; this file explains what it does and what you may claim afterwards.

## Two agents, no substitute

| Agent | Notes |
|---|---|
| `claude` | this session; the author, so never an independent reviewer |
| `codex` | the only reviewer; one fresh read-only terminal per round |

Antigravity `agy` and OMP are not used, even when installed. When Codex cannot review there is no second choice: the round has no independent review. If the user wants a second reviewer or a failover, that is the `three-brain-flow` skill.

## States

`flow.sh round` checks Codex before each round and stores its state in `state.json`.

| State | Set by | Can review | Recovery |
|---|---|---|---|
| `UNKNOWN` | the check: `codex` is installed. Its CLI reports no quota, so never report a percentage | yes | |
| `AVAILABLE` | the lead or the user, with `mark` | yes | |
| `RATE_LIMITED` | the lead, from the screen | not this round; checked again next round | none; it is transient |
| `QUOTA_EXHAUSTED` | the lead, from the screen | no, for the rest of the run | wait for the provider's reset, then `flow.sh mark <slug> AVAILABLE` |
| `AUTH_REQUIRED` | the lead, from the screen | no, for the rest of the run | the user signs in, then `mark … AVAILABLE` |
| `UNAVAILABLE` | the check (not installed) or the lead (crash, launch failure) | no | fix the install, then `mark` |

A failure state set with `mark` is a circuit breaker: later checks leave it alone, except `RATE_LIMITED`.

## When Codex fails during a round

`flow.sh mark <slug> <STATE> "<reason>"`, with one of the four failure states:

1. records the state and the reason;
2. deletes the partial artifact and forgets any verdict already collected;
3. closes the reviewer terminal;
4. records, for the PR body, that the round had no independent reviewer.

The round can then only be ruled `blocking`. Tell the user why, and start a new round when Codex can review again. A rate limit usually clears by the next round; the other states need the recovery in the table and `mark … AVAILABLE`.

## What each outcome lets you claim

| Outcome of the round | Claim |
|---|---|
| Codex replied `READY`, and you confirmed no blocker or major finding | one independent reviewer, Codex, signed off. The script does not check which model Codex runs: say "another model family" only if you know its configuration |
| Codex replied `NOT_READY` | not ready; fix or reject each finding with evidence, then another round |
| Codex did not finish | no review happened. The round cannot be ruled clean. Your own reading is local analysis, not verification |

One reviewer is the design here, not a degraded mode, so say "reviewed by Codex", never "cross-reviewed by several models". Quality gates do not move when Codex is missing: `rule clean` needs a complete reply and a `READY` verdict on an unchanged target, and `ship` needs a clean code ruling on the exact commit and passing tests.

## Configuration

Environment variables, or `KEY=value` lines in `~/.config/two-brain-flow/env` (the environment wins).

| Variable | Default | Meaning |
|---|---|---|
| `TWO_BRAIN_FLOW_PLAN_ROUNDS`, `TWO_BRAIN_FLOW_CODE_ROUNDS` | `20`, `20` | round caps |
| `TWO_BRAIN_FLOW_FORGE` | from the origin URL | `github` (`gh`, pull request) or `gitlab` (`glab`, merge request); set it for a self-hosted GitLab whose host name lacks "gitlab". Unset, an `origin` that is a local path stops `ship` before it pushes |
| `TWO_BRAIN_FLOW_READ_LINES` | `400` | screen lines `collect` reads |
| `TWO_BRAIN_FLOW_ROOT` | `<repo>/.claude/flow` | where run folders live; set it only to move them, and keep it inside the repository |

This skill keeps its own run folders, configuration, terminal names (`tf-codex-…`) and label (`owner=two-brain-flow`), so it never touches a `three-brain-flow` run. Both use branch `flow/<slug>` and worktree `<repo>/.claude/worktrees/flow-<slug>`: do not give the same slug to a run of each in one repository.

Run one flow at a time from a session. The reviewer terminal's name belongs to the session, not to the run, so `dispatch` for one run replaces a reviewer that another run of the same session started. `collect`, `clean`, `ship` and `mark` only act on the terminal dispatched for their own run.
