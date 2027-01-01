# Science review: working with the science-suite agents

The agents cannot start or message each other, so this session carries the conversation: it writes the briefs, passes each reply to the other agent, and settles what they disagree on. Files in `science/` are the shared memory; an agent sees only what its prompt points to.

## Who to ask

Choose by what the argument would fall on. Take one **lead**, whose field carries the main claim, and one **challenger** from a neighbouring field who would doubt it. Add a third only if an aim lies outside both. A survey or other quantitative study outside physics needs one reviewer, `research-suite:research-expert`, and round 1 only.

| The argument rests on | Agent (`subagent_type`) |
|---|---|
| Statistical mechanics, aging, memory, fluctuations, scattering and correlation data | `science-suite:statistical-physicist` |
| Mechanics, rheology, polymer networks, constitutive models | `science-suite:continuum-mechanics-engineer` |
| What a molecular simulation can reach: sizes, times, force fields, cost | `science-suite:simulation-expert` |
| Bifurcations, hysteresis, synchronization, pattern formation, chaos | `science-suite:nonlinear-dynamics-expert` |
| Physics-informed networks, inverse PDE problems | `science-suite:pinn-engineer` |
| Network architecture or training theory; classical ML | `science-suite:neural-network-master`; `science-suite:ml-expert` |
| Study design, controls, sample size, statistics, diagnostic accuracy | `research-suite:research-expert` |

If no row fits exactly (imaging physics, for example), take the nearest agent for the part it covers and say in the delivery what nobody covered. For a field with no near agent (quantum, bioinformatics, spectroscopy, HPC), load the skill `science-suite:science-hub`, follow its route, do the review here with that skill, and save it as `science/r1-<skill>.md`. If this session cannot start agents, do the same for each row that applies, and say in the delivery that the review was not independent.

Useful pairs: statistical-physicist with simulation-expert for "does the simulated time reach the relaxation time"; continuum-mechanics-engineer with statistical-physicist for "is this memory or slow relaxation"; nonlinear-dynamics-expert with research-expert for "would the data distinguish these models".

For an experiment, read before writing the brief: `${CLAUDE_PLUGIN_ROOT}/skills/experiment-designer/references/history-dependent-design.md` (memory, aging, training) or `in-situ-run-plan.md` in the same folder (beamtime, dose).

## Round 1: before the outline

Write `science/brief-r1.md` once, then start the agents in one message so that neither sees the other's reply. Agreement then means something. A reply can take 10 to 15 minutes; collect references meanwhile, and wait for every reply before settling anything.

```markdown
# Science brief, round 1
Topic and question:
Aims, each with what would show it wrong:
System and conditions (material, sizes, temperature, rates, times), with sources:
Means available (instruments, samples, code, computing time):
Known alternatives to our explanation:
Level: advice | checks | pilot
```

Prompt for each agent, with absolute paths:

> You review a research proposal before it is written. Read `<workspace>/science/brief-r1.md`. Your part: `<field and the aims it covers>`. Find what would make this plan fail; do not improve the prose. Write your reply to `<workspace>/science/r1-<agent>.md` with the headings below in at most 1,200 words plus the numbers table, and return only a summary of at most ten lines. Write nothing outside `<workspace>/science/`. `<the level's rule>`
>
> 1. **Model and regime.** The governing model, the dimensionless groups or time and length scales that decide the behaviour, their estimated values, and where the model stops being valid.
> 2. **Expected signal.** Size of the effect each aim measures, against noise, resolution and competing effects.
> 3. **Objections.** Each with one severity (`blocker`: the aim fails as written; `major`; `minor`), the reasoning or number behind it, and the smallest change that removes it.
> 4. **Discriminating test.** For each aim, the observation that would separate our explanation from the best alternative.
> 5. **Feasibility.** Samples, time, computing cost, and the step most likely to fail.
> 6. **Numbers.** A table: quantity, value with units, status (`computed` with the file, `estimated` with formula and inputs, `assumed`), sensitivity.
> 7. **Papers to look for.** Leads only, marked unverified.
> 8. **Outside my field.** What another agent should check.

The level's rule:

- `advice`: "Run no code. Show the formula and inputs behind each number."
- `checks`: "You may run small calculations that finish in a few minutes on this machine, in float64, with fixed seeds. Save each script and its output in `science/calc/`. If a question needs more, say what and how long; do not start it."
- `pilot`: the same, plus "build the pilot described in the brief and report a convergence check". Agree on run time with the user first.

## Between the rounds

1. Read each reply file, not only the summary. Rerun or recompute any number the proposal will rest on.
2. Collect every objection in `science/issues.md`, merged where two agents say the same:

   ```markdown
   | id | severity | raised by | objection | resolution |
   |---|---|---|---|---|
   | S1 | blocker | simulation-expert | 100 ns cannot reach a 1 ms bond lifetime | changed: aim 2 uses a swap-rate sweep, sections 3.2 |
   | S2 | major | statistical-physicist | aging mimics memory | open |
   ```

   A resolution starts with `changed:`, `answered:` (with the evidence), `accepted:` (a limitation the text states) or `open`; in assist mode also `applicant:` (their decision). `check` fails while a blocker is open. Number them S1, S2 and on through both rounds. If there were no objections, write that sentence in the file.
3. Where the agents contradict each other, or one names a question for the other, pass it on: continue the same agent if possible, otherwise start it again with both reply files. Ask for agreement, disagreement with a number or derivation, or "outside my field". One exchange per question, saved as `science/r1b-<agent>.md`.
4. Settle by calculation or a source, not by who sounded surer. If neither is possible, the disagreement is itself a result: make it a question the proposal tests, or a stated risk.
5. Move the numbers the text will use into `claims.md` with their status, and send "papers to look for" through the reference step.

## Round 2: on the written plan

Write `science/brief-r2.md` with the paths of the text (`draft.md`, or `outline.md` when an applicant's draft is checked in assist mode) and `claims.md`, and what changed since round 1. Ask the same agents to reply in `r2-<agent>.md`:

> Read the methods, timeline and claims. (a) Is each round 1 objection of yours really resolved? (b) Is any sentence wrong, or stronger than its evidence? Quote it. (c) What would a hostile expert reviewer attack first? (d) Which number would change the plan if it were off by a factor of three? (e) What can be cut from the text without weakening the plan?

Update `issues.md`. If round 2 brings a new blocker, fix it and ask only the agent that raised it. Rounds find faults in earlier advice too, so check that no fix rests on a number the agent has withdrawn. Stop after that; a blocker still open goes to the user with both positions.

## What the proposal may say

- Reviewed by software agents, not by experts: never write "expert-reviewed" or "validated".
- An agent's estimate is an estimate. "Preliminary simulations show" needs a calculation that ran here or data from the user.
- Name the regime with the result: a rate, temperature or size range, not "in general".
