# Choosing an analysis beyond group means

Each row assumes independent units. With repeated readings per unit, reduce them to one value per unit first, or use a
mixed model (see the recipes). "Look for" names what most often makes the result wrong.

## Categories and counts

| Question | JAX / Python | Julia | Look for |
|---|---|---|---|
| Two proportions, or a 2×2 table | `scipy.stats.fisher_exact`; `scipy.stats.contingency.odds_ratio(t).confidence_interval()` | `FisherExactTest` | Report the risk difference or ratio as well as the odds ratio |
| Larger table | `scipy.stats.chi2_contingency`; `fisher_exact` also takes larger tables, for expected counts below 5 | `ChisqTest` | A cell counts units, not readings |
| Same units, yes/no twice (McNemar) | `scipy.stats.binomtest(b, b + c)` on the units that changed | `BinomialTest` | The unchanged units carry no information on the change |
| Counts per time or area | Poisson model with an offset (NumPyro) | `glm(..., Poisson(), LogLink(); offset)` | Scatter larger than the mean: use a negative binomial |
| Detector or photon counts | As above; intervals from the Poisson likelihood, not √N, below about 20 counts | same | Dead time, background |

## Relationships

| Question | JAX / Python | Julia | Look for |
|---|---|---|---|
| Linear association | `scipy.stats.pearsonr(x, y).confidence_interval()` | `CorrelationTest` | One point can make or hide it: plot |
| Monotone association | `scipy.stats.spearmanr`, `kendalltau` | `corspearman`, `corkendall` | Choose by the question, not by a normality test |
| Slope, calibration | Least squares with HC3 errors ([jax-recipes.md](jax-recipes.md)) | `lm` in GLM.jl | Random error in x usually pulls the slope toward zero. Use Deming regression with the known ratio of the error variances; orthogonal regression assumes that they are equal |
| Yes/no outcome | Logistic regression (NumPyro) | `glm(..., Binomial(), LogitLink())` | Perfect separation gives infinite estimates: use a prior |
| Nonlinear law (relaxation, flow curve) | Fit per unit, then compare the fitted parameters between units | same | Errors from one fit are not the scatter between specimens. `science-suite:bayesian-inference` for parameters that trade off |
| Two methods measure the same thing | Mean and spread of the differences (Bland-Altman) | same | Correlation is not agreement |

## Ranks, paired outcomes, several factors

- **Mann-Whitney and Kruskal-Wallis** (`scipy.stats.mannwhitneyu`, `kruskal`) ask whether values of one group tend to
  exceed the other's. They compare medians only if the distributions have the same shape. Report
  `mannwhitneyu(b, a).statistic / (len(a) * len(b))`, which is P(B > A) + ½ P(B = A).
- **Wilcoxon signed-rank** needs differences that are symmetric about their center; otherwise use the sign test.
- **Sample size for a paired design**: the command `power` is for separate groups. For a two-sided paired t-test use
  `paired_power` from the script with the SD of the differences within a unit, from a pilot; it is often much smaller than
  the SD between units. It assumes independent, roughly normal differences; for other outcomes or tests, simulate the
  planned analysis.

  ```python
  n = next((n for n in range(2, 1001) if paired_power(0.15, n, 0.2) >= 0.8), None)  # 16 units; None: not within 1000
  ```

- **Two factors**: the question is usually the interaction, i.e. whether the effect of one factor depends on the other.
  With separate units, test it as one contrast of the four cell means: `contrast(cells, [1, -1, -1, 1])`.
- **Same units over time**: take one summary per unit (slope, plateau, time to half), then compare units. A mixed model
  is needed when units have gaps. Repeated-measures ANOVA assumes that the differences between any two times
  scatter equally (sphericity). Aging and relaxation data usually break this; then correct with Greenhouse-Geisser.
- **Time to an event** (failure, gelation), with some units not finished: log-rank test or a Weibull model. Dropping the
  unfinished units biases the result. Both methods assume that stopping a test had nothing to do with how close it was to
  the event.

## Cause, when the groups were not assigned at random

| Method | Use | Rests on |
|---|---|---|
| Difference-in-differences | Before and after, with an untreated group | Both groups would have moved in parallel |
| Matching or weighting on the propensity score | Observational treatment | No unmeasured common cause, and comparable units in both groups |
| Instrumental variable | Treatment and outcome share a hidden cause | The instrument moves the treatment, shares no cause with the outcome, and acts only through the treatment. The estimate holds for the units it moves, if it moves none of them the other way |
| Regression discontinuity | Treatment assigned at a threshold | Nothing else changes at the threshold, and units cannot choose their side |

None of these assumptions can be tested fully from the data. Name the one the claim rests on.

## Missing values

Averages and contrasts of complete units are unbiased if the loss has nothing to do with the value. Broken specimens and
saturated detectors do not meet that. Report the losses per group, and show how far the result moves if the missing
units had been as extreme as is plausible. Values below a detection limit are censored, not missing: model them.
