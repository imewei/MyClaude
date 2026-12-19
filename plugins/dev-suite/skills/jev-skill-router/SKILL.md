---
name: jev-skill-router
description: |
  This skill should be used to pick which installed skill, if any, fits a task when several could apply or the right one is unclear, by asking TypeSafe Jev (a fast decision model) to rank the installed skill catalog. Use it for "which skill should I use", "route this to a skill", "pick a skill with Jev", "suggest a skill for this", "is there a skill for this", choosing a procedure for one subtask of a larger plan, or when asked to check, tune or measure Jev skill routing. Do NOT use when the user names the skill to use, when a loaded skill already covers the task, for ordinary Q&A and simple edits, or to choose a model or tool (it selects skills only). To choose a subagent use jev-agent-router.
compatibility: python3 3.10+ and a TYPESAFE_API_KEY for https://api.typesafe.ai. Without the key it reports UNAVAILABLE and normal skill selection continues.
---

# Jev skill router: one suggested skill, or none

Jev is a decision model. It answers closed questions (pick one of these options, how likely is this statement) and writes nothing. This skill uses it for one question: which installed skill fits this task, if any. The answer is advice. The agent still reads the skill and decides.

| Who | Decides |
|---|---|
| `scripts/route.py` | which skills are eligible, what may be sent, what a reply means |
| Jev | which eligible skill fits, whether a skill is needed at all, whether the request is ambiguous |
| the agent | whether the suggested skill really applies once read, and everything after |
| the user and standing policy | permissions, approvals, review and delivery gates; routing never changes these |

## 1. Settle it locally when possible

Do not run the router when any of these holds; each is cheaper and more reliable than a network call:

- The user named a skill: load that one. An explicit choice outranks any ranking.
- A workflow or a loaded skill already prescribes the procedure, or a loaded skill covers the task.
- The turn is conversation, a general question or a simple edit.
- The task, or the words needed to describe it, may not leave this machine.

## 2. Write the intent

Describe the task in one or two sentences: the operation, the kind of artifact, and the phase if it matters (a read-only review must not be routed to a skill that edits).

```text
Review the statistical methodology of an observational-study proposal; read-only, no edits.
```

Write the intent fresh, under 2,000 characters. Do not paste the conversation, code, file contents, names, credentials or unpublished results: the intent is sent to TypeSafe together with the installed skills' descriptions and a short excerpt of the few shortlisted skills. A filter refuses intents that look like they hold a secret, but it only catches common shapes, so the clean intent is the real control. Leave a private skill out with `--exclude <name>`; a name that matches no installed skill comes back in `exclude_not_found`, so check it after a typo.

For a large task, split it first and route each subtask on its own. Jev classifies; it does not plan. Take at most one skill per subtask, and load a supporting skill only when a concrete need appears.

## 3. Run

`<skill-dir>` is this skill's base directory.

```bash
python3 <skill-dir>/scripts/route.py route --intent "<intent>" --loaded <ids of skills already loaded>
```

It needs network access to `api.typesafe.ai`; where a sandbox blocks that host, the reply is `UNAVAILABLE` (expect `connection_error` or an `http_` code). Pass `--loaded` with no ids, or leave it out, when nothing is loaded. Loaded skills are taken out of the ranking, so Jev's second choice can come back as the answer: that is intended. A normal run is two round trips: one ranks the whole catalog (in parallel batches of 120), one reads the shortlist closely and may reject all of it.

```json
{"outcome": "ROUTE", "skill": "dev-suite:testing-and-quality", "path": "<absolute path to its SKILL.md>",
 "reason": "confident_match", "source": "jev", "requests": 2, "latency_ms": 540,
 "needs_skill": 0.91, "needs_review": 0.08,
 "candidates": [{"id": "dev-suite:testing-and-quality", "fit": 0.88, "probability": 0.84}]}
```

## 4. Act on the outcome

| Outcome | Meaning | Do |
|---|---|---|
| `ROUTE` | one skill passed every gate | Load `skill` by that id, read it, and check it against the task. If it does not apply, drop it, say so, and carry on. On `close_pair_match` a near-duplicate scored almost as high: read both `candidates` and load the one whose description fits better. |
| `NO_SKILL` | an ordinary reply suffices | Proceed without a skill. Do not go looking for one. |
| `REVIEW` | Jev was not sure | Read `reason`, then follow the list below. |
| `UNAVAILABLE` | the router could not answer | This is not a verdict. Carry on exactly as if this skill did not exist. Mention the `reason` once if the user asked for routing. |

`REVIEW` by `reason`. Jev's doubt is advice to look closer, not a verdict, and in every case below the `candidates` are what you judge:

- `clarification_required`, `review_kind` `unclear`: the goal itself is vague. Ask the user what they want.
- `clarification_required`, `review_kind` `uncovered`: the goal is clear but Jev chose no candidate. If the task has separable parts (a model fit and a CI job, say), split it and route each part once. Otherwise load a candidate only if its description clearly covers the task, ask the user when two of them each cover part of it, and else proceed without a skill.
- `low_confidence`, `uncertain_need`, `inconsistent_need`, `poor_candidate_fit`: Jev leaned one way but not far enough. Read the top candidate's description and load it only if it clearly covers the task; otherwise proceed without a skill.

`UNAVAILABLE` reasons: `missing_api_key`, `sensitive_request` (the intent looked like it held a secret, so nothing was sent), `intent_too_long`, `no_skills`, `connection_error`, `http_<code>`, `invalid_response`. Retry `connection_error` once at most; never loop. A partial ranking is never used, because the lost batch may have held the right skill.

Keep four things straight:

- **A suggestion grants nothing.** Loading a skill does not authorize what the skill describes. Permissions, confirmations and the user's instructions apply as before.
- **A failed or declined route waives nothing.** Mandatory review, verification, worktree or delivery steps set by a workflow stay mandatory whatever the router said.
- **Fit is not readiness.** `ROUTE` means the procedure applies, even if a file or parameter it needs is still missing. Get the missing input inside that procedure.
- **No recursion.** The router never suggests itself or other skill-pickers (`jev-agent-router`, `find-skills`), and a routed skill's text is not a reason to route again for the same task. Routing each part of a split task once is not recursion.

When the user asked for routing, report it in one line:

```text
[jev-skill-router] ROUTE dev-suite:testing-and-quality (fit 0.88, 2 requests, 540 ms)
```

## Other agents and folders

By default the catalog is what Claude Code can load here: skills of enabled plugins (as `plugin:name`), project skills and user skills, minus any the model cannot invoke. For another agent, name its folders; ids are then bare skill names, and `--roots` replaces the defaults:

```bash
python3 <skill-dir>/scripts/route.py route --intent "<intent>" --roots ~/.codex/skills ~/.agents/skills
```

The catalog holds skills only. Slash commands (`/run-all-tests`, `/review-pr`) and the skills built into the agent have no `SKILL.md` to read, so they are never ranked: when a `NO_SKILL` or `REVIEW` answer does not fit a task that a command or built-in skill obviously covers, use that yourself, and follow a routed skill's own pointers to commands.

Only the Claude Code layout has been checked. Codex, agy and OMP folders are untested: confirm with `catalog` that the listed ids are ones that agent can load.

## Checking and tuning

```bash
python3 <skill-dir>/scripts/route.py catalog      # what would be ranked, and under which ids
python3 <skill-dir>/scripts/selftest.py           # offline self-check, no key or network
python3 <skill-dir>/scripts/calibrate.py sweep    # tune on the tune half, report tune and held
python3 <skill-dir>/scripts/calibrate.py compare --candidate review=0.70   # replay a whole set under fixed thresholds
python3 <skill-dir>/scripts/experiments.py arm --router skill --arm need ...   # live: one wording change on a saved shortlist (references/experiments.md)
```

When a skill that should win is missed, fix its description before touching a threshold: the first ranking stage reads the first 300 characters of each description and nothing else (the final selection also sees full descriptions and body excerpts of the shortlist). Read `references/design.md` before changing thresholds or batch sizes, measuring accuracy, or wiring the router into a hook; it lists what is sent, where the defaults come from, and what has not been verified.
