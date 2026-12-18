# Routing: backend selection, failover and degraded modes

Read this when a backend is missing or fails, or when the user wants to change which agent reviews. `scripts/flow.sh` implements everything below; this file explains what it does and what you may claim afterwards.

## Slots and backends

| Slot | Candidates | Notes |
|---|---|---|
| primary | `claude` | this session; the author, so never an independent reviewer |
| secondary | `codex` | no substitute |
| adaptive | `agy`, `omp` | one per round; the other is the failover target |

At most three agents are active. If Codex is out, the round runs with the adaptive reviewer alone; `agy` and `omp` are not both started.

## Availability states

`flow.sh round` probes before each round and stores one state per backend in `state.json`.

| State | Set by | Eligible | Recovery |
|---|---|---|---|
| `AVAILABLE` | probe: `agy usage` shows quota above the low mark | yes, first choice | |
| `UNKNOWN` | probe: installed, but the CLI gave no usable quota (`codex`, `omp`, or `agy usage` failed) | yes | none needed; never report a percentage for it |
| `QUOTA_LOW` | probe: `agy` below `THREE_BRAIN_FLOW_QUOTA_LOW` percent | yes, last choice, so what is left is kept for later rounds | |
| `QUOTA_EXHAUSTED` | probe (`agy` at 0%) or the lead, from the screen | no, for the rest of the run | wait for the provider's reset; `flow.sh mark <slug> <backend> AVAILABLE` after it |
| `RATE_LIMITED` | the lead, from the screen | no this round; probed again next round | none; it is transient |
| `AUTH_REQUIRED` | the lead, from the screen | no, for the rest of the run | the user signs in, then `mark … AVAILABLE` |
| `UNAVAILABLE` | probe (not installed, or in `THREE_BRAIN_FLOW_DISABLE`) or the lead (crash, launch failure) | no | fix the install, then `mark` |

A state the lead set with `failover` or `mark` is a circuit breaker: later probes leave it alone, except `RATE_LIMITED`. `BUSY` is not stored: each run starts its own terminals and reuses none.

## Selection order

```text
codex eligible?            -> secondary = codex
adaptive candidates, in THREE_BRAIN_FLOW_ADAPTIVE order, eligible only:
  1. a model family different from codex's and from Claude's
  2. then AVAILABLE, then UNKNOWN, then QUOTA_LOW
  3. then the configured order
no reviewer at all         -> exit 3, the workflow pauses
```

Model family comes first because the point of the second reviewer is independence. Each round starts fresh terminals, so a 20-round loop spends reviewer quota every round; a backend that drops to `QUOTA_LOW` mid-run moves to last choice by itself. Different harnesses can sit on the same provider and the same quota: OMP runs whatever its config names, so its family defaults to `unknown`: the script still uses it, and records that its independence is unverified. Set `THREE_BRAIN_FLOW_FAMILY_OMP` to what OMP really runs (`openai`, `anthropic`, `google`, or another name). With `openai` or `anthropic` the script prefers `agy` and discloses reduced diversity when OMP is the only choice.

## Failover

When a reviewer fails mid-round, `flow.sh failover <slug> <backend> <STATE> "<reason>"`:

1. records the state and the reason;
2. deletes that reviewer's partial artifact and closes its terminal;
3. for the adaptive slot, once per round, starts the other candidate with the same prompt contract and the same frozen inputs. It reviews from scratch and is never shown the failed reviewer's output;
4. otherwise drops the reviewer and records the reduced coverage.

Every substitution and every loss is written to the PR body by `ship`.

## What each outcome lets you claim

| Reviewers heard in the round | Claim |
|---|---|
| codex + agy | two independent reviewers from two other model families |
| codex + omp | two independent reviewers; cross-family only if `THREE_BRAIN_FLOW_FAMILY_OMP` is set and differs from `openai` and `anthropic`, otherwise say the family is unverified or shared |
| codex only, or agy/omp only | one independent reviewer; say which and why the other was missing |
| none | no review happened. The round cannot be ruled clean; ask the user. Your own reading is local analysis, not verification |

Quality gates do not move when a backend is missing: `rule clean` still needs a complete reply and a `READY` verdict from every reviewer in the round, on an unchanged target, and `ship` still needs a clean code ruling on the exact commit and passing tests. A reviewer dropped by `failover` no longer counts as in the round, and the PR says so.

## Configuration

Environment variables, or `KEY=value` lines in `~/.config/three-brain-flow/env` (the environment wins).

| Variable | Default | Meaning |
|---|---|---|
| `THREE_BRAIN_FLOW_ADAPTIVE` | `agy omp` | preference order; a single name pins the adaptive slot |
| `THREE_BRAIN_FLOW_DISABLE` | empty | backends never to use, space separated |
| `THREE_BRAIN_FLOW_QUOTA_LOW` | `20` | percent remaining below which `agy` is `QUOTA_LOW` |
| `THREE_BRAIN_FLOW_AGY_MODEL` | `gemini-4-neon-high` | model `agy` is launched with (`agy models` lists them). It is pinned because `agy`'s saved default can be a Claude model, which would make the "independent" reviewer the author's own family |
| `THREE_BRAIN_FLOW_AGY_POOL` | `Gemini` | which rows of `agy usage` count; set it to `Claude and GPT` together with a non-Gemini `THREE_BRAIN_FLOW_AGY_MODEL` and the matching `THREE_BRAIN_FLOW_FAMILY_AGY` |
| `THREE_BRAIN_FLOW_FAMILY_CODEX`, `_AGY`, `_OMP` | `openai`, `google`, `unknown` | model family, for diversity |
| `THREE_BRAIN_FLOW_PLAN_ROUNDS`, `THREE_BRAIN_FLOW_CODE_ROUNDS` | `20`, `20` | round caps |
| `THREE_BRAIN_FLOW_FORGE` | from the origin URL | `github` (`gh`, pull request) or `gitlab` (`glab`, merge request); set it for a self-hosted GitLab whose host name lacks "gitlab". Unset, an `origin` that is a local path stops `ship` before it pushes |
| `THREE_BRAIN_FLOW_READ_LINES` | `400` | screen lines `collect` reads |
| `THREE_BRAIN_FLOW_ROOT` | `<repo>/.claude/flow` | where run folders live; set it only to move them, and keep it inside the repository |

A user's explicit choice ("use omp for this one") is `THREE_BRAIN_FLOW_ADAPTIVE=omp` on the `round` command.

## One flow per session

Run one flow at a time from a session. Reviewer terminal names belong to the session, not to the run, so `dispatch` or a `failover` replacement for one run replaces a reviewer that another run of the same session started. `collect`, `clean`, `ship`, `mark` and the failed side of `failover` only act on terminals dispatched for their own run.
