---
name: run-experiment
description: Design and execute a reproducible scientific experiment with proper controls, logging and analysis. Use for requests like "test whether X improves Y", "run an ablation" or "compare these settings over N seeds"; to analyze an existing data file use the statistical-analysis skill.
argument-hint: "<hypothesis> [--seed N] [--trials N]"
allowed-tools: ["Read", "Write", "Bash", "Glob"]
---

# Run Experiment

Routes to `ml-expert` via `science-suite:ml-and-data-science` → `experiment-tracking` for provenance and logging.
Read that sub-skill for logging only; choose the working agent by domain (`neural-network-master` for deep learning, `julia-pro` for Julia SciML, `jax-pro` for JAX Bayesian UDE work, `ml-expert` for classical ML).
That sub-skill is slash-only, so the Skill tool will not load it: read `${CLAUDE_PLUGIN_ROOT}/skills/experiment-tracking/SKILL.md`.

**Arguments:** $ARGUMENTS

Design and execute a reproducible scientific experiment.

## Workflow

1. **Hypothesis**: State the hypothesis clearly. Define null and alternative hypotheses.
2. **Controls**: Identify independent, dependent, and control variables. Define baseline.
3. **Setup**: Configure environment with explicit random seeds (`--seed` is the root seed; without it, choose one and log it), version-locked dependencies, and structured logging.
4. **Execution**: Run `--trials` trials per condition (without it, justify the number from the expected effect and noise, as `science-suite:statistical-analysis` sets out: trials that share a seed across conditions are paired and need the paired calculation, not `power`), with proper error handling and intermediate checkpointing.
5. **Analysis**: Load `science-suite:statistical-analysis` and choose the analysis by the design (shared seeds: `--paired`).
   Report effect sizes and confidence intervals.
6. **Report**: Generate figures, tables, and a summary with reproducibility metadata (seeds, versions, hardware).

## Checklist

- [ ] Hypothesis stated with measurable outcome
- [ ] Random seed set and logged
- [ ] Dependencies version-locked (`uv.lock` or `Manifest.toml`)
- [ ] Baseline/control condition defined
- [ ] Sample size justified (power analysis if applicable)
- [ ] Results saved with timestamps and metadata
- [ ] Statistical significance assessed correctly
- [ ] Figures are publication-quality

## Examples

```text
/run-experiment "Effect of learning rate on convergence for ResNet-50 on CIFAR-10"
/run-experiment "Bayesian UDE fit to Lorenz-63 with varying observation noise"
```
