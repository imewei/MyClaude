# Minimum viable evidence

Stage 8. Design the evidence around the claim to be supported, not around the experiment you would like to run. Inputs: `06_argument.md`, `07_architecture.md`, the baselines in `04_landscape.md`, and `T3_prototype.md` if the prototype track ran. Run `scripts/evidence_check.py` on the finished file.

## Claim-to-evidence matrix

One row per major claim. Number claims K1, K2, ... (the central claim keeps the `**ID.**` it has in `07_architecture.md`, normally K1, and its claim cell quotes the `**Claim.**` text of `07_architecture.md` verbatim) and tag a hypothesis-type claim (one with a `**Refuted if.**` in `07_architecture.md`) with `(hypothesis)` after its text. Claim type is one of improves, causes, explains, generalizes, efficient, robust. Evidence required by type: improves = comparison with suitable baselines; causes = credible causal identification; explains = mechanistic evidence and competing explanations; generalizes = independent or out-of-distribution validation; efficient = resource, cost and performance comparison; robust = sensitivity analysis and stress tests.

| Claim | Claim type | Evidence required | Supporting evidence | Refuting evidence | Alternative explanations | Minimum meaningful outcome |
|---|---|---|---|---|---|---|
| K1: <claim in one sentence> (hypothesis) | <type> | <what the type demands> | <what would support it> | <what would count against it> | <rival explanations> | <smallest result that matters, with a number> |

## Design table

One row per intervention or comparison, cheapest decisive test first. Take baselines from `04_landscape.md` (Standard evaluation methods and baselines). A control with no named alternative is padding; a named alternative with no control is a hole. Every control is a method from that table. To use a different one, add a line `Replaced baseline: <old> -> <new>: <reason of at least 8 words, including what the new control still rules out>` directly below the table, inside this section (a line elsewhere does not count).

| Independent variable or intervention | Dependent variable or metric (how measured, expected effect size) | Control or baseline | Alternative explanation this control rules out |
|---|---|---|---|
| <what you manipulate or compare> | <metric, instrument or method, expected size or `unknown`> | <baseline from 04_landscape.md> | <the specific rival this eliminates> |

## Pilot

<Smallest pilot analysis, simulation, proof of concept or preliminary experiment that would cut the top uncertainty before committing: what it is, cost, the result that would change the plan. The prototype track `../numerical-prototype/SKILL.md` may serve. If nothing is feasible, write `none feasible, because ...` with the reason.>

## Falsifiability check

For each claim tagged `(hypothesis)`, apply `../falsifiable-claim/templates/falsifiability_checklist.md`: one block per claim with the four properties. Write `n/a, no hypothesis-type claim` when there is none.

### K1

- Refuted if: <the `**Refuted if.**` text of 07_architecture.md, copied verbatim>
- Direct: <pass: reason, or fail: reason>
- Achievable: <pass: reason, or fail: reason>
- Pre-specified: <pass: reason, or fail: reason>
- Distinguishing: <pass: reason, or fail: reason>

## Weakest assumption
- Assumption: <one sentence>
- Collapses the idea if wrong: yes | no
- Cheapest test: <one sentence>
- Changes direction if resolved: yes | no

<!-- Optional, only when the user wants to proceed toward execution: append `## Detailed plan` after the block above, with the ### subsections listed in references/detailed_plan.md. -->
