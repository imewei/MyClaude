---
name: research-methodology
disable-model-invocation: true
description: Design-phase guide for scientific research — experimental design, hypothesis formulation, power analysis, sample-size justification, ablation planning, and statistical-test selection *before* data collection. This skill should be used when the user asks to "run a power analysis", "justify this sample size", "pick a statistical test", "design an ablation study", "pre-register this experiment", "how many samples do I need", "is a t-test or Mann-Whitney right here", "plan a randomized design", "how many specimens do I need", "replicate specimens or repeated scans", "does protocol order matter", "precision of a relaxation time", or any design-phase methodology question asked before data is collected. For evaluating existing work, use `research-quality-assessment`; for writing up the finished study, use `scientific-communication`; for systematic reviews or meta-analysis, use `evidence-synthesis`; for reproducing a specific paper, use `research-paper-implementation`. Inside an active research-spark project, Stage 8's `experiment-designer` handles DoE, instrument capability mapping, pre-registered metrics, memory and aging controls and in situ run plans under stricter artifact conventions.
---

# Research Methodology

Guide for *designing* experiments and studies with high statistical rigor and reproducibility, before data collection begins.

## Expert Agent

For systematic reviews, rigorous experimental design, and publication-quality reporting, delegate to:

- **`research-expert`**: Specialist for research methodology, literature synthesis, and scientific writing.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/research-expert.md`

## Scope boundary

This skill covers the *design* phase — what to plan before running the experiment. Sister skills in the `research-practice` hub cover adjacent phases:

| Phase | Skill |
|-------|-------|
| **Design** (hypothesis, power, DoE) | research-methodology ← *this skill* |
| **Evaluate** (rigor, reproducibility, red flags) | research-quality-assessment |
| **Write up** (IMRaD, reports) | scientific-communication |
| **Synthesize** (PRISMA, meta-analysis) | evidence-synthesis |
| **Reproduce a paper** | research-paper-implementation |

The research-spark stack (`research-spark` — 9-stage pipeline + optional theory and prototype tracks) is a structured pipeline that embeds these phases; use it when you want artifact-gated handoffs between stages rather than free-form methodology guidance.

## 1. Experimental Design

### Core Principles
- **Power Analysis**: Conduct power analysis (target 0.80) to justify sample sizes *before* data collection. Post-hoc power is not informative. Compute it with `science-suite:statistical-analysis` when that suite is installed: it separates scatter between and within specimens.
- **Ablation Studies**: Systematically remove components to quantify their individual contributions to the overall result.
- **Baseline Comparisons**: Compare against the field's standard baselines and controls (for materials work: untrained or unaged specimens, an idle control, a conventional reference) to ensure fair and rigorous evaluation.
- **Pre-registration**: Register hypotheses, analysis plan, and success criteria on OSF or PROSPERO before looking at data. Downstream this blocks HARKing and p-hacking without needing discipline.

### Design Checklist
- [ ] Research question clearly stated as a testable hypothesis (null + alternative).
- [ ] Sample size justified via formal power analysis for the target effect size.
- [ ] Independent, dependent, and control variables explicitly listed.
- [ ] Randomization and (where feasible) blinding plan specified. Where history persists (aging, training, memory), protocol order is randomised or counterbalanced with a verified reset.
- [ ] Unit of replication named (the specimen, not the scan) and the sample size planned on it.
- [ ] Precision target for key estimates (a relaxation time, an exponent) stated, not only a test power.
- [ ] Systematic parameter-space exploration plan (grid, random, or Bayesian optimization).
- [ ] Interaction effects explicitly modeled, not assumed additive.
- [ ] Pre-registration filed where field conventions permit.

## 2. Statistical Test Planning

### Test Selection

Choose the test *before* seeing the data. Adjusting the test to the data distribution after the fact is a form of p-hacking.

- **Continuous outcome, two groups**: Welch's t-test for a mean comparison (it does not need equal variances; use Student's t only if equal variance is justified); if normality fails badly in a small sample, keep the mean as the estimand and use inference suited to the design (for example a bootstrap interval for the mean difference, from about 20 units per group: with fewer it is too narrow, and the report must say so; a label-permutation test needs exchangeability and is not a valid mean test under unequal variances and group sizes); use Mann-Whitney U only for a rank-based question (a pairwise comparison, whether one group tends to exceed the other; stochastic dominance is a stronger claim), since it does not test the mean.
- **Continuous outcome, >2 groups**: ANOVA (+ Tukey HSD post-hoc) if assumptions hold; Kruskal-Wallis otherwise.
- **Categorical outcome**: Chi-squared if expected counts ≥ 5; Fisher's exact otherwise.
- **Paired measurements**: paired t-test or Wilcoxon signed-rank.
- **Correlation**: Pearson if linear + normal; Spearman or Kendall for monotonic but nonlinear.
- **Regression**: linear/logistic/mixed-effects/survival depending on outcome type and data structure.
- **Nested measurements** (scans within specimens within batches): mixed-effects with a specimen random effect, or one value per specimen. Positive quantities such as relaxation times and rates: analyse on a log scale unless there is a reason not to.

### Assumption Checks

Plan in the methods section how assumptions will be verified:

- Choose the test from the design. Do not let a normality or equal-variance test choose it: with few units it detects nothing.
- Normality: Q-Q plot of the residuals, or robust methods that don't require it.
- Homoscedasticity: residual plots; Welch's test does not need equal variances.
- Independence: ensure experimental units are independent; account for clustering with mixed-effects models.

### Multiple-Comparison Correction

When the design involves multiple tests, commit to the correction scheme in advance:

- **Bonferroni**: conservative; family-wise error rate.
- **Benjamini-Hochberg (FDR)**: less conservative; controls false discovery rate; appropriate when many tests are exploratory.
- Commit in the pre-registration which outcomes are primary vs secondary (corrected). A single primary test needs no correction. For several co-primary tests, pre-specify the success rule first: if success requires every endpoint to pass, testing each at α controls the type I error for that joint claim; if success requires any one to pass, correct (for example Holm or hierarchical gatekeeping).

## 3. Effect Size and Uncertainty

Report effect sizes *and* confidence intervals, not p-values alone. For ratio quantities (relaxation times, moduli) report the ratio with its interval.

- **Standardized effect sizes**: Cohen's d (two groups), η² (ANOVA), R² (regression), odds ratio (logistic).
- **95% confidence intervals** on all primary estimates.
- **Error bars**: clarify SD vs SEM vs CI explicitly in figure legends — these are routinely conflated.

A small p-value with a tiny effect size is a statistical fact, not a scientific finding. The effect size carries the practical meaning.

## Worked domain notes: history-dependent soft matter

For memory, aging, training and physical-learning studies: the specimen is the unit of replication, protocol order is a factor, and a relaxation time or exponent needs a planned interval width, not only a power calculation. `references/soft-matter-examples.md` has a simulation of the false-positive inflation from treating scans as replicates (41% against a nominal 5%), ratio-scale analysis, the limits of three-specimen designs and a pre-registration list for a memory study. Controls, order and reset, and in situ run plans (dose budget, log-spaced sampling, XPCS checks) are in `../experiment-designer/references/`. Technical depth: `science-suite:statistical-physics` and `science-suite:continuum-mechanics-and-rheology`.

## Related skills

- `research-quality-assessment` — evaluating existing work against CONSORT/STROBE/PRISMA.
- `scientific-communication` — writing the methods section once the design is locked in.
- `evidence-synthesis` — if the study is itself a systematic review or meta-analysis.
- `experiment-designer` (research-spark Stage 8) — when working inside an active research-spark project, use this instead: it produces the claim-to-evidence matrix and design table, and in its optional `## Detailed plan` mode (never entered automatically) an instrument-capability map (3× margin rule), a DoE matrix, a pre-registered metrics file, and a risk register.
- `scientific-review` — for peer-reviewing someone else's completed study rather than designing your own.

## Checklist

- [ ] Hypothesis stated with null and alternative.
- [ ] Sample size justified by power analysis for the target effect.
- [ ] Statistical test chosen and committed to *before* data collection.
- [ ] Multiple-comparison correction scheme specified for secondary tests.
- [ ] Effect-size measure selected (not just p-value).
- [ ] Pre-registration filed where applicable.
