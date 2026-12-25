---
name: jev-agent-router
description: |
  This skill should be used to pick which installed subagent, if any, should carry out a task or one subtask of a larger plan, by asking TypeSafe Jev (a fast decision model) to rank the installed agents. Use it for "which agent should handle this", "which subagent for this", "route this to an agent", "pick a subagent with Jev", "who should do this part", "delegate this subtask", or when a plan splits into parts and the right specialist for each is unclear. Do NOT use when the user names the agent, when a loaded skill or workflow already prescribes the agents (for example /review-pr, eng-feature-dev or a herdr skill), for ordinary Q&A and simple edits, or to choose a skill (use jev-skill-router), a model or a tool.
compatibility: python3 3.10+, the jev-skill-router skill of this plugin (its engine is imported), and a TYPESAFE_API_KEY for https://api.typesafe.ai. Without the key it reports UNAVAILABLE and normal agent selection continues.
---

# Jev agent router: one suggested subagent, or none

Jev is a decision model. It answers closed questions (pick one of these options, how likely is this statement) and writes nothing. This skill uses it for one question: which installed subagent should take this task, if any. The answer is advice. The agent still reads the choice and decides.

It is the agent-side twin of `jev-skill-router`: the Jev calls, reply checks and threshold gates are imported from that skill's `scripts/route.py`. Only the catalogue (agent files instead of skills), the question wording and two thresholds (`review` 0.85 and `pair` 0, so a `close_pair_match` never happens here) differ.

| Who | Decides |
|---|---|
| `scripts/route_agents.py` | which agents are eligible, what may be sent, what a reply means |
| Jev | which eligible agent fits, whether delegating is worth it at all, whether the request is ambiguous |
| you | whether the suggested agent really fits once you have read its description and tools, and everything after |
| the user and standing policy | permissions, approvals, review and delivery gates; routing never changes these |

## 1. Settle it locally when possible

Do not run the router when any of these holds; each is cheaper and more reliable than a network call:

- The user named an agent: use that one. An explicit choice outranks any ranking.
- A workflow or a loaded skill already prescribes the agents (`/review-pr` runs its six passes, `eng-feature-dev` has an agent table, the herdr skills name their reviewers).
- The work is quick, depends on the whole conversation, or is a simple edit: do it yourself. A subagent starts with an empty context and costs a round trip.
- The task, or the words needed to describe it, may not leave this machine.

## 2. Write the intent

Describe the task in one or two sentences: the operation, the kind of artifact, and the access it needs. Say so when the work must stay read-only or must edit files, because the agents differ in the tools they hold.

```text
Audit the numerical stability of a JAX ODE solver in src/solve.py; read-only, report findings.
```

Write the intent fresh, under 2,000 characters. Do not paste the conversation, code, file contents, names, credentials or unpublished results: the intent is sent to TypeSafe together with the installed agents' descriptions and a short excerpt of the few shortlisted agents. A filter refuses intents that look like they hold a secret, but it only catches common shapes, so the clean intent is the real control. Leave a private agent out with `--exclude <name>`; a name that matches no installed agent comes back in `exclude_not_found`, so check it after a typo.

For a plan with several parts, split it first and route each part on its own. Jev classifies; it does not plan. Independent parts can be routed in parallel Bash calls, then handed out in one message.

## 3. Run

`<skill-dir>` is this skill's base directory.

```bash
python3 <skill-dir>/scripts/route_agents.py route --intent "<intent>" [--no-edit-tools]
```

`--no-edit-tools` drops agents holding `Write` or `Edit` (or all tools, when their file lists none). Use it when the user rules out the editing tools (`Write`, `Edit`), not for every read-only task, and check any other restriction (for example no `Bash`) against the tools shown for the candidate. It also hides agents whose description supports report-only work (`julia-implementer` does read-only release audits), and it is a tool-list filter, since an agent with `Bash` can still change files. For ordinary read-only work, route without the flag and say "report only, make no edits" in the prompt you give the agent.

It needs network access to `api.typesafe.ai`; where a sandbox blocks that host, the reply is `UNAVAILABLE` (expect `connection_error` or an `http_` code). A normal run is two round trips: one ranks the whole catalogue, one reads the shortlist closely and may reject all of it.

```json
{"outcome": "ROUTE", "agent": "dev-suite:quality-specialist", "path": "<absolute path to its .md>",
 "agent_tools": "Read, Grep, Glob, Bash, Write, Edit", "agent_model": "opus",
 "reason": "confident_match", "source": "jev", "requests": 2, "latency_ms": 540,
 "needs_skill": 0.91, "needs_review": 0.08,
 "candidates": [{"id": "dev-suite:quality-specialist", "fit": 0.88, "probability": 0.84, "tools": "Read, Grep, Glob, Bash, Write, Edit", "model": "opus"}]}
```

`needs_skill` is the engine's name for "is a specialist warranted"; here it means a subagent.

## 4. Act on the outcome

| Outcome | Meaning | Do |
|---|---|---|
| `ROUTE` | one agent passed every gate | Read `path`, check its description and `agent_tools` against the task, then start it with the Agent tool, `subagent_type` set to `agent`. If it does not fit, drop it, say so, and carry on. |
| `NO_AGENT` | doing it yourself is better | Proceed without a subagent, or with a built-in one (`Explore` for a broad search, `Plan` for a plan) when the task is exactly that: built-ins are not ranked, so this is the only place they come in. Do not go looking for a specialist. |
| `REVIEW` | Jev was not sure | Read `reason`, then follow the list below. |
| `UNAVAILABLE` | the router could not answer | This is not a verdict. Carry on exactly as if this skill did not exist. Mention the `reason` once if the user asked for routing. |

`REVIEW` by `reason`. Jev's doubt is advice to look closer, not a verdict, and in every case below the `candidates` are what you judge:

- `clarification_required`, `review_kind` `unclear`: the goal itself is vague. Ask the user what they want.
- `clarification_required`, `review_kind` `uncovered`: the goal is clear but Jev chose no agent. If the plan has separable parts, split it and route each part once. Otherwise use a candidate only if its description clearly covers the task, ask the user when two of them each cover part of it, and else proceed without a subagent (a built-in one if the task is search or planning).
- `low_confidence`, `uncertain_need`, `inconsistent_need`, `poor_candidate_fit`: Jev leaned one way but not far enough. Read the top candidate's description and tools and use it only if it clearly covers the task; otherwise proceed without a subagent.

`UNAVAILABLE` reasons: `missing_api_key`, `sensitive_request` (the intent looked like it held a secret, so nothing was sent), `intent_too_long`, `no_agents`, `skill_router_missing` (the `jev-skill-router` folder is not next to this one), `connection_error`, `http_<code>`, `invalid_response`. Retry `connection_error` once at most; never loop. A partial ranking is never used, because the lost batch may have held the right agent.

When you start the agent, its prompt carries the whole job: the subagent sees none of this conversation. Give it the goal, the files, the constraints (read-only, or what it may edit) and the form of the answer you want back. `agent_model` is what the agent file asks for; `inherit` means your own model.

Keep four things straight:

- **A suggestion grants nothing.** Starting an agent does not authorize what its description lists. Permissions, confirmations and the user's instructions apply as before.
- **A failed or declined route waives nothing.** Mandatory review, verification, worktree or delivery steps set by a workflow stay mandatory whatever the router said.
- **Fit is not readiness.** `ROUTE` means the agent suits the work, even if a file or parameter it needs is still missing. Supply the missing input in the agent's prompt.
- **No recursion.** The router never suggests itself, and a routed agent's text is not a reason to route again for the same task. Routing each part of a split plan once is not recursion.

When the user asked for routing, report it in one line:

```text
[jev-agent-router] ROUTE dev-suite:quality-specialist (fit 0.88, tools Read/Grep/Glob/Bash/Write/Edit, 2 requests, 540 ms)
```

## What is in the catalogue

Agents Claude Code can start here: those of enabled plugins (as `plugin:name`, which is the `subagent_type`), `.claude/agents` of the project and `~/.claude/agents` (bare names). Two kinds are left out on purpose:

- an agent whose description says it runs "never standalone" (five of the six `/review-pr` passes; `code-simplifier` also works alone, so it is ranked) or is "used exclusively by" a skill (`alexandria-teacher`): it is a step of a fixed workflow, not a choice;
- the built-in agents (`Explore`, `Plan`, `general-purpose` and the like): they are not files, so they cannot be ranked. `NO_AGENT` or `REVIEW` is where they come in: pick one yourself when the task is search or planning rather than a specialty.

```bash
python3 <skill-dir>/scripts/route_agents.py catalog [--no-edit-tools]   # what would be ranked, with tools and model
python3 <skill-dir>/scripts/selftest_agents.py                              # offline self-check, no key or network
```

## Limits

- **Thresholds.** They are the skill router's except `review`, which is 0.85 instead of 0.60 (and `pair`, which is off): on 32 clear delegations the skill router's value turned 10 correct choices into `REVIEW`. It was measured on one model version and one catalogue of 32 agents, with 67 intents labelled by the skill's author, and one request no agent covers picked an agent that only the `confidence` and `probability` gates stopped, so do not lower those (see `references/calibration.md`). Treat `ROUTE` as advice, and expect the `need` gate to send some correct delegations to `REVIEW`.
- **Tools are matched by Jev reading a list**, not enforced. The `--no-edit-tools` filter is the only deterministic check. The list shown is what Claude Code grants: an agent with `memory:` set also holds `Write` and `Edit`, and one with `disallowedTools` shows as `all except ...`.
- When a good agent is missed, fix its `description` first: the first ranking stage reads only the first 300 characters of each description.
- Only the Claude Code layout is supported. For another folder of agent files, pass `--roots <dir>`; ids are then bare names.
