---
name: analyze-data
description: Compare groups or test a hypothesis on experimental data and make the figure. Picks the right statistical test (t-test, Mann-Whitney, ANOVA, chi-squared, correlation) for the question and the design, checks assumptions, reports effect sizes and confidence intervals, and plots the result. Use for requests like "compare control vs treated", "which test should I use" or "is this difference significant", given a data file; from summary statistics alone it runs only the tests those aggregates support and asks for raw data otherwise, and from a description alone it only selects the test.
disable-model-invocation: true
argument-hint: "<data-path-or-description> [--test auto|ttest|anova|chi2|correlation] [--report path]"
allowed-tools: ["Read", "Write", "Bash", "Glob"]
---

# Analyze Data

Routes by data type. Read the file in the table that matches; it sets the method, and this page only the steps around it.

Routes to `statistical-physicist` via `science-suite:ml-and-data-science` → `data-analysis`.
Routes to `ml-expert` via `science-suite:ml-and-data-science` → `statistical-analysis`.

| Data | Skill to read | Expert agent |
|---|---|---|
| XPCS (g₂, two-time maps, aging) or other time-resolved scattering | `${CLAUDE_PLUGIN_ROOT}/skills/correlation-experimental-data/SKILL.md` | `statistical-physicist` |
| Other physical correlation functions or scattering data (DLS, SAXS/SANS, rheology, microscopy) | `${CLAUDE_PLUGIN_ROOT}/skills/data-analysis/SKILL.md` | `statistical-physicist` |
| Anything else (hypothesis tests, Pearson/Spearman correlation, regression, group comparisons) | `${CLAUDE_PLUGIN_ROOT}/skills/statistical-analysis/SKILL.md` | `ml-expert`; prefer `research-suite:research-expert` when that suite is installed. Give the agent the full path of this skill file, the independent unit and the planned comparison |

**Arguments:** $ARGUMENTS

Comprehensive data analysis workflow from raw data to publishable results.

## Workflow

1. **Load & Inspect**: Read data, check shape/dtypes, identify missing values and outliers.
2. **Clean**: Handle missing data (imputation vs removal), fix dtypes, validate ranges and monotonicity.
3. **Explore**: Compute summary statistics, distributions, correlations. Generate exploratory plots.
4. **Test**: Use the test named by `--test` (check its assumptions); with `auto` or no flag, choose by the question and the design, as `statistical-analysis` sets out, after naming the independent unit.
5. **Visualize**: Create publication-quality figures with proper labels, error bars, and legends.
6. **Report**: Summarize findings with effect sizes, confidence intervals, and reproducibility metadata. Write the report to the `--report` path if given; otherwise present it in the reply and write no file.

## Checklist

- [ ] Data integrity verified (no silent NaN, no truncation)
- [ ] Appropriate statistical test selected for the question and the design
- [ ] Multiple comparison correction applied if needed (Bonferroni, FDR)
- [ ] Effect sizes reported alongside p-values
- [ ] Figures have proper axis labels, units, and legends
- [ ] Analysis is reproducible (seeds, versions logged)

## Examples

```text
/analyze-data experiments/spectra.csv
/analyze-data "RNA-seq counts in ./data/counts.tsv, compare WT vs KO"
```
