---
name: statistical-analysis
description: "Group tests, sample size. Use when research data need a statistical answer or an experiment needs a sample size: \"how many samples do I need\", \"is n = 5 enough\", power, smallest detectable effect, \"compare treated and control\", \"is this difference significant\", \"which test should I use\", repeated readings per specimen, paired designs, ANOVA, trends, chi-squared, correlation, regression, effect sizes and confidence intervals, multiple comparisons, or \"can I say there is no effect\". Invoke before answering or calculating, even when the question is short and the formula looks obvious. Computes in JAX or Julia and writes up the result. To plan a whole study use research-hub; for custom Bayesian models bayesian-inference; for g2 or scattering data science-hub; for forecasting time-series-analysis; for cleaning or plotting alone ml-and-data-science."
---

# Statistical Analysis

Answer a research question from data: how large is the effect, how sure is that, and what may be claimed.

**Language.** Use JAX by default, through the script below. Use Julia when the user or the project does; read
[references/julia-recipes.md](references/julia-recipes.md). Work in float64.

## Workflow

Do the first two steps before computing any p-value. Most wrong analyses go wrong there, not in the arithmetic.

1. **State the question as a quantity.** "Ratio of plateau moduli, treated over control", not "is there a difference".
   Note what was planned in advance and what was noticed in the data; report the second kind as exploratory.
2. **Find the independent unit.** It is whatever was made or assigned separately: specimen, batch, animal, beamtime
   sample. Ten readings of one specimen are one unit measured well, not ten samples. If the file does not say what
   the unit is, ask; if nobody can answer, state the assumption in the result.
3. **Look at the data.** Per group: units, readings, missing values, and a plot of every unit. Ask why values are
   missing before dropping them. Remove an outlier only for a cause found outside the statistics, and report it.
4. **Choose the scale.** Moduli, viscosities, relaxation times and concentrations usually vary by a factor, so
   compare logarithms and report ratios.
5. **Choose the analysis** from the design, with the table below. Do not let a normality or equal-variance test
   pick it: with 4 units such a test detects nothing, with 4000 it flags everything, and choosing by it changes the
   error rate of the test that follows.
6. **Compute** the effect, its interval and the p-value.
7. **Check.** Plot residuals or unit values, repeat with one reasonable alternative (log scale, permutation, without
   the doubtful unit), and report both results, whatever they say.
8. **Write it up** in the form below.

If the user needs one step only ("how many samples?"), go straight to it, but still name the unit and the scatter used.

## Choose by design

| Design | Analysis | Where |
|---|---|---|
| Two groups, separate units | Welch's t-test; permutation test as the check | script |
| Two conditions on the same units | Paired contrast | script `--paired` |
| Three or more groups | The planned contrasts, Holm-adjusted; Welch's ANOVA only for "is anything different" | script |
| Ordered or numeric groups (dose, density, age) | Trend, which uses all groups at once | script `--trend` |
| Several readings per unit | Mean per unit, then any row above; a mixed model if units have gaps or several levels (batch, specimen, spot) | script `--unit`, Julia `MixedModels` |
| "Is there no effect?" | Equivalence test against a margin set in advance | script `--margin` |
| Number of units | Power by simulation | script `power` for separate groups; paired: [references/choosing.md](references/choosing.md) |
| A statistic without a formula (ratio of means, peak position) | Bootstrap over units, from about 20 per group | `bootstrap_ci` |
| Counts, categories, correlation, regression, survival, agreement, causal questions | [references/choosing.md](references/choosing.md) | SciPy, NumPyro, Julia |
| Prior knowledge, or several sources of scatter with few units | Hierarchical model, [references/jax-recipes.md](references/jax-recipes.md) | NumPyro |

## The script

One row per reading, with a header. Nothing needs installing apart from `uv`; the first run downloads JAX.

```bash
S="${CLAUDE_PLUGIN_ROOT}/skills/statistical-analysis/scripts/stats_jax.py"
uv run "$S" compare data.csv --value modulus --group treatment --unit specimen --log
uv run "$S" compare data.csv --value tau --group density --unit specimen --log --trend log --reference 0.5
uv run "$S" power --effect 0.15 --sd-unit 0.10 --sd-reading 0.05 --readings 5 --pilot-units 6
```

`compare` averages the readings of each unit, then prints, as JSON, the Welch contrast for each pair with interval,
Holm-adjusted p, Hedges' g and an exact permutation p where possible; the scatter between and within units; and notes.
With several comparisons, report the `simultaneous` intervals next to Holm-adjusted p-values; the narrower `low`/`high`
cover one comparison only. `--trend` adds `p_straight_line`, a check for curvature. `--paired` gives neither that check
nor Hedges' g nor a permutation p.
Read the notes: they name what would invalidate the result. If a unit label occurs in two groups it stops and asks for
`--paired` (same unit, both conditions) or `--nested` (label reused), because the two give different answers.

With `--log`, `--margin` and the SDs are in natural-log units: 0.10 is about 10 %, and a margin of `0.18`
(ln 1.2) means a factor of 1.2 either way. `power` takes the effect and the SDs on one common scale; `variance_parts` from a pilot run supplies the SDs.

Without `uv`, run it with any Python that has JAX and SciPy. For anything else, import it: `contrast`, `welch_anova`,
`straight_line`, `permutation_test`, `bootstrap_ci`, `adjust`, `variance_parts`, `power`, `paired_power`.

## What the numbers allow

- **Few units limit what can be shown.** An exact permutation test cannot go below p = 0.1 with 3 units per group, or
  0.029 with 4. A "95 %" BCa bootstrap interval for the mean of normal data covers the truth in only 80 % of cases
  with 4 units and 90 % with 10 (simulated; other statistics differ), so use the t interval for means. More readings per unit do not help once the scatter between units dominates; more units do.
- **A permutation test needs exchangeable units.** It is exact if "no effect" means the same distribution in both groups, or
  that no unit's own value would have changed in a completely randomized experiment. If only the means are equal and the
  scatter differs, it is an approximation that improves with n. Blocked or matched designs need shuffling inside the
  blocks, which the script does not do: use `--paired` or block as a level of a mixed model.
- **A pilot measures the scatter badly.** With 6 specimens the one-sided 80 % upper bound on the SD is 1.46 times the
  estimate, which about doubles the number needed if the scatter between units dominates. `--pilot-units` plans for that
  bound on the SD of the unit means, for a pilot with the same number of readings per unit; report both numbers, and name any single specimen that drives the SD.
- **A large p-value is not evidence for "no effect".** Look at the interval. If it still contains differences that would
  matter, the study did not decide. Claim equivalence only when the whole 90 % interval lies inside the margin. A margin
  chosen after seeing the data is exploratory: say so.
- **Do not compute power from the observed effect.** It only restates the p-value. After a study, report the interval,
  or the smallest effect the design could detect.
- **"Significant here, not there" is not a difference between the two.** Test the difference itself.
- **Count the comparisons**, including those that did not work. Holm for a few claims, Benjamini-Hochberg (`adjust(p,
  "bh")`) for screening many. Planned contrasts need fewer adjustments than all pairs.
- **Effect size first.** Give it in physical units or as a ratio. A standardized effect (Hedges' g) is an addition for
  meta-analysis; "small, medium, large" labels mean nothing for a modulus.

## Write up

State, in this order: the effect with its interval, the test, what n counts, and the limits.

> Treatment raised the plateau modulus by a factor of 1.40 (95 % CI 1.25 to 1.57; Welch's t-test on ln G′,
> t(4.2) = 8.0, p = 0.001; n = 4 specimens per group, mean of 10 readings each). An exact permutation test gave
> p = 0.029, the lowest value possible with 4 specimens per group.

- Use the journal's own style; APA drops the leading zero (*t*(4.2) = 7.98, *p* = .001).
- Exact p-values, except "p < 0.001". Report every planned comparison, significant or not.
- In the figure show each unit as a point, with the mean and its interval, and say in the caption what n and the bars are.
- Save the analysis as a script with the seed and the package versions.

## Elsewhere

- Long analyses can be delegated: JAX to `jax-pro`, Julia to `julia-pro`, model theory to `statistical-physicist`.
  An agent starts without this skill, so give it the path `${CLAUDE_PLUGIN_ROOT}/skills/statistical-analysis/SKILL.md`,
  the independent unit and the planned comparison.
- Study design, randomization, pre-registration, meta-analysis: `research-suite:research-hub`.
- Auditing the statistics of someone else's paper: `research-suite:research-hub`.
- Priors, divergences, identifiability: `science-suite:bayesian-inference`. XPCS, DLS, SAXS: `science-suite:science-hub`.
