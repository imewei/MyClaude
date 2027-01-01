# Routing and hub reorganization: research-suite and science-suite

## Intent

Make the right skill or agent fire more reliably in `research-suite` and `science-suite`,
and give the hub and sub-hub layout one clear owner per topic.

## Current state (measured 2026-12-24)

- `science-suite`: 23 registered skills (21 hubs plus `md-sim`, `benchmark`), 144 sub-skills,
  13 agents. `research-suite`: 5 registered skills, 15 sub-skills, 2 agents.
- Only registered skills and agents have descriptions Claude can trigger on. Sub-skills are
  `disable-model-invocation: true` and are reached by a hub reading their `SKILL.md`.
- All 21 trigger cases pass on their latest runs. They cannot measure this work: 17 of 18
  science cases also accept `science-hub`, none tests agent dispatch or a prompt that should
  fire nothing, one checks a sub-skill read, and six registered science hubs have no case.
- Listed skill and command descriptions: science 15,538 characters, research 4,911.
- `tools/validation/routing_checker.py` reports no problems.

## Goals

1. A trigger eval strict enough to fail when the wrong hub or agent is picked.
2. No case that passes on the baseline fails afterwards, and the total pass count rises
   if the baseline has any failure. A case passes on 3 of 3 runs. A new failure is rerun
   once with more runs on both the old and the changed text before it counts as a
   regression.
3. Each sub-skill listed by several hubs has one owning hub.
4. `deep-learning-hub` folds into `deep-learning`, `statistical-physics-hub` into
   `statistical-physics`.
5. Listed description characters do not grow in either suite.
6. `make verify` passes.

## Non-goals

- `dev-suite` skills and agents (only its files that name the removed hubs change).
- Cross-suite trigger collisions: `claude plugin eval` loads one plugin at a time.
- Sub-skill content, beyond the moves listed here.
- Agent model tiers, tools and colors.
- A version bump or release. Removing two slash names is breaking for users, so the
  version number is decided before any release.

## Anti-goals

- Loosening a grader so that a case passes.
- Adding keyword lists to descriptions to win one eval prompt.

## Approaches

| | What | Trade-off |
|---|---|---|
| A. Tidy only | One owner per shared sub-skill, tighter descriptions | Nothing breaks; duplicate hubs stay |
| **B. Merge overlaps (chosen)** | A, plus fold the two `-hub` twins | Two slash names disappear; tests and docs change |
| C. Deep consolidation | About 8 science hubs | Much shorter listing; longer routing chains, largest rewrite |

The user picked B.

## Design

### 1. Eval first

Run before any skill or agent text changes, and again after.

- Tighten the 21 existing cases: the pass condition is the intended domain hub. `science-hub`
  alone does not pass. Reaching the intended sub-skill file through `science-hub` does.
- Add cases until every model-invocable registered skill and every agent has at least one
  (about 25 skills and 15 agents after the merges), plus about 6 prompts that share
  vocabulary with a hub but should fire nothing, and about 6 that must read a specific
  sub-skill moved by this work.
- Graders accept both old and new hub names, so the same cases score before and after.
- Agent prompts ask for delegation, so they test which agent is picked rather than whether
  the model delegates at all.
- Cost estimate: about 56 cases at 3 runs is $45 to $65 per pass, $90 to $130 for both,
  before reruns. The high end assumes agent cases cost like the one existing case that
  allows an agent hand-off.
- Spending stops at $200 in total: report what is open instead of running more.
- Keep the traces of the first baseline run (`--keep-temp`) and confirm two things before
  relying on them: that the plugin's `UserPromptSubmit` hook fires under the eval, and
  that an agent dispatch shows up in the trace as the grader expects. Agent cases may
  need a longer timeout than 240 s.

### 2. Merges

- `deep-learning`: keeps its name and takes the hub's routing tree, expert agents and
  precision note. No new sub-skill.
- `statistical-physics`: keeps its name and becomes the routing hub. The equilibrium and
  Monte Carlo sections (and `references/julia-ising-metropolis.md`) move to a new sub-skill,
  `equilibrium-statistical-mechanics`.
- The plain names survive because `-hub` then only marks a suite's top router
  (`science-hub`, `research-hub`, `dev-hub`).
- `simulation-and-hpc` and `advanced-simulations` are **not** merged. One is HPC, numerics
  and applied math, the other molecular simulation; merging makes one unfocused hub.
  Ownership below removes their overlap.

### 3. Ownership

The owner's description claims the topic and its routing tree lists the sub-skill. Another
hub may keep one line that reads the sub-skill file directly, with no extra hub hop.

| Owner | Sub-skills |
|---|---|
| `advanced-simulations` | md-simulation-setup, ml-force-fields, trajectory-analysis, multiscale-modeling |
| `bayesian-inference` | parameter-identifiability, bayesian-ude-workflow, bayesian-pinn, point-processes |
| `sciml-and-diffeq` | neural-pde |
| `nonlinear-dynamics` | bifurcation-analysis, equation-discovery |
| `statistical-physics` | glass-and-collective-dynamics, physical-learning-systems, extreme-value-statistics |
| `science-hub` | correlation-analysis (measured scattering and correlation data) |
| `deep-learning` | advanced-ml-systems |
| `ml-deployment` | model-optimization-deployment, model-deployment-serving, ml-engineering-production, ml-pipeline-workflow, devops-ml-infrastructure |
| `jax-computing` | jax-optimization-pro |
| `julia-language` | ecosystem-selection |
| `ml-and-data-science` | data-wrangling-communication, statistical-analysis-fundamentals |
| `parallel-computing` | gpu-acceleration |
| `simulation-and-hpc` | numerical-methods-implementation |

`correlation-analysis` stays a sub-hub and is the one router for the correlation cluster:
correlation-experimental-data, correlation-math-foundations, correlation-physical-systems,
correlation-computational-methods, saxs-waxs-reduction, rheo-xpcs and gisaxs-dwba-fitting.
`statistical-physics` owns the physics (memory, aging, physical learning); `science-hub`
owns analysis of measured data.

### 4. Descriptions

- Registered skills and agents: lead with when to use it, in the words a user would type,
  then name the nearest look-alike and when to use that instead. Drop "Meta-orchestrator …
  Routes to …" text, which tells the router nothing.
- Keep the repo's "Use when …" / "Use this agent when …" style. A skill may put one label of
  at most 25 characters first ("Review others' work. Use when …"): with many plugins installed,
  Claude Code shows only about that much of each description. plugin-dev's skills serve as
  review criteria, not as a template to restyle everything to (its `model: inherit`
  default conflicts with the existing opus/sonnet tiers).
- `science-hub` stops listing every domain. It describes itself as the fallback for tasks
  that span domains or match no hub, and keeps one claim of its own: measured scattering
  and correlation data (XPCS, DLS, SAXS, WAXS, GISAXS).
- Agent bodies stay under 10,000 characters.

### 5. Routing tables and hook

- Update each hub's decision tree for the merges and ownership.
- In `science-suite/hooks/user_prompt_submit.py`, rename the `HUBS` keys and check each
  regex against the new owners.
- `research-suite` has no overlapping hubs: description and agent work only.

### 6. Places that name the removed hubs

`plugin.json`, `.claude-plugin/marketplace.json`, `tools/validation/routing_checker.py`
(`LOOKALIKES`), `tools/tests/test_science_suite_hook_payloads.py`, the hook, eval graders,
other skills and agents in all three suites, the `jev-skill-router` calibration sets, and
skill counts in `CLAUDE.md`, `README.md` and `docs/`. Recorded eval results and
`docs/_build` are left alone.

## Left to the builder

- Grader mechanics, including how to express "hub or sub-skill read"; check what
  `claude plugin eval` supports.
- Prompt wording for new cases.
- Exact description text.
- Commit granularity. Nothing is committed or pushed without the user asking.
