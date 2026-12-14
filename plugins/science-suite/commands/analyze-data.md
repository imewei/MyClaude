---
name: analyze-data
description: Interactive workflow to analyze data files with statistical tests, visualization, and reproducible reporting
argument-hint: "<data-path-or-description> [--test auto|ttest|anova|chi2|correlation] [--report path]"
allowed-tools: ["Read", "Write", "Bash", "Glob"]
---

# Analyze Data

Routes by data type. Both sub-skills are slash-only, so the Skill tool will not load them: read the file.

Routes to `statistical-physicist` via `science-suite:ml-and-data-science` → `data-analysis`.
Routes to `ml-expert` via `science-suite:ml-and-data-science` → `statistical-analysis-fundamentals`.

| Data | Sub-skill to read | Expert agent |
|---|---|---|
| Physical correlation functions or scattering data (DLS, SAXS/SANS, XPCS, rheology, microscopy) | `${CLAUDE_PLUGIN_ROOT}/skills/data-analysis/SKILL.md` | `statistical-physicist` |
| Anything else (hypothesis tests, Pearson/Spearman correlation, regression, group comparisons) | `${CLAUDE_PLUGIN_ROOT}/skills/statistical-analysis-fundamentals/SKILL.md` | `ml-expert`; prefer `research-suite:research-expert` when that suite is installed |

**Arguments:** $ARGUMENTS

Comprehensive data analysis workflow from raw data to publishable results.

## Workflow

1. **Load & Inspect**: Read data, check shape/dtypes, identify missing values and outliers.
2. **Clean**: Handle missing data (imputation vs removal), fix dtypes, validate ranges and monotonicity.
3. **Explore**: Compute summary statistics, distributions, correlations. Generate exploratory plots.
4. **Test**: Apply appropriate statistical tests based on data type and distribution:
   - Continuous: t-test, Mann-Whitney U, ANOVA, Kruskal-Wallis
   - Categorical: Chi-squared, Fisher's exact
   - Correlation: Pearson, Spearman, Kendall
5. **Visualize**: Create publication-quality figures with proper labels, error bars, and legends.
6. **Report**: Summarize findings with effect sizes, confidence intervals, and reproducibility metadata.

## Checklist

- [ ] Data integrity verified (no silent NaN, no truncation)
- [ ] Appropriate statistical test selected for data type
- [ ] Multiple comparison correction applied if needed (Bonferroni, FDR)
- [ ] Effect sizes reported alongside p-values
- [ ] Figures have proper axis labels, units, and legends
- [ ] Analysis is reproducible (seeds, versions logged)

## Examples

```text
/analyze-data experiments/spectra.csv
/analyze-data "RNA-seq counts in ./data/counts.tsv, compare WT vs KO"
```
