---
name: bayesian-inference
description: "Use when a task needs Bayesian inference or asks whether fitted parameters are determined by the data: huge covariance or correlated parameters, profile likelihood, Fisher information, identifiability; NumPyro or Turing.jl models, priors, NUTS divergences, R-hat, ESS, BFMI, multimodal posteriors (Pigeons), consensus Monte Carlo, variational inference, Hawkes and point processes, Bayesian UDE, SINDy or PINN, and Bayesian relaxation-time or spectrum fits. For JIT or vmap problems inside a model use jax-computing."
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Read the sub-skill the tree selects before looking for inputs or answering.** Where the tree names one of this hub's own `references/`, read that first.

# Bayesian Inference

Orchestrator for Bayesian inference and probabilistic programming. Routes problems to the appropriate specialized skill.

## Expert Agents

- **`statistical-physicist`**: Bayesian inference theory, MCMC methods, posterior analysis.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`
- **`julia-pro`** (secondary): Julia + Turing + Pigeons + Bayesian SciML.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`

## Core Skills

### [NumPyro Core Mastery](../numpyro-core-mastery/SKILL.md)
NumPyro: model definition, NUTS/HMC, SVI, and integration with JAX for GPU-accelerated inference.

### [Turing Model Design](../turing-model-design/SKILL.md)
Turing.jl: probabilistic model design, sampler selection, embedded DiffEq + Lux integration patterns.

### [Consensus MCMC with Pigeons](../consensus-mcmc-pigeons/SKILL.md)
Non-reversible parallel tempering for multimodal posteriors where NUTS fails to mix.

### [Consensus Monte Carlo](../consensus-monte-carlo/SKILL.md)
Data-parallel NumPyro inference for unimodal posteriors: shard, sample under prior^(1/K), precision-weighted recombination, validity limits.

### [Bayesian UDE Workflow](../bayesian-ude-workflow/SKILL.md)
End-to-end Bayesian Universal Differential Equations in Julia: Turing + DiffEq + Lux + warm-start + NUTS/Pigeons.

### [Bayesian SINDy Workflow](../bayesian-sindy-workflow/SKILL.md)
Sparse Bayesian regression for discovering governing equations with horseshoe priors, ensemble SINDy, and UQ-SINDy. Credible intervals on coefficients, threshold-exceedance probabilities for library terms, and diagnostics on a fitted library (compare libraries on held-out protocols). Full Lorenz-63 worked example with NumPyro + NUTS.

### [Bayesian UDE in JAX](../bayesian-ude-jax/SKILL.md)
Python / JAX counterpart: Diffrax + Equinox + NumPyro + Optax. Same staged pipeline, GPU-vectorized chain sampling.

### [Bayesian PINN](../bayesian-pinn/SKILL.md)
NeuralPDE's BNNODE (ODEs) and BayesianPINN (PDEs) discretizers — credible intervals on a purely-neural ODE/PDE surrogate via an internal AdvancedHMC sampler (no Turing).

### [Point Processes](../point-processes/SKILL.md)
Parametric Hawkes with `tick`, Bayesian Hawkes with HSGP background via NumPyro, Julia `PointProcesses.jl`. Use for irregular event-time data (aftershocks, spikes, trades, cascades) rather than regularly-sampled series.

### [Variational Inference Patterns](../variational-inference-patterns/SKILL.md)
VI methods: ELBO optimization, mean-field approximations, normalizing flows, and amortized inference.

### [MCMC Diagnostics](../mcmc-diagnostics/SKILL.md)
Posterior validation: R-hat, ESS, BFMI, trace plots, and convergence diagnostics with ArviZ.

> **Bayesian PINN note**: Bayesian PINNs (BPINN / BNNODE) live in `../bayesian-pinn/SKILL.md` — separated from the deterministic `../neural-pde/SKILL.md` to keep both skills under context budget. NeuralPDE uses its own internal AdvancedHMC integration that does not go through Turing.

## Relaxation and Kinetics Parameters (this skill)
Priors for positive time constants, stretched-exponential versus multi-mode comparison, label switching, posterior predictive checks and a least-squares warm start then NUTS, for stress relaxation, DMA, XPCS/DLS `g2` and structure kinetics: `references/relaxation-kinetics-inference.md`. Model forms: `nonlinear-dynamics`, `continuum-mechanics-and-rheology`. Spectrum inversion, mode count, kinetic rates and what to report: [Relaxation Spectrum Inference](../relaxation-spectrum-inference/SKILL.md). Whether the data determine the parameters at all (profile likelihood, Fisher information): [Parameter Identifiability](../parameter-identifiability/SKILL.md).

## JAX Bayesian Ecosystem Map

The analysis-doc-aligned picture of the active Python / JAX Bayesian stack — each entry covers a different niche from NumPyro:

| Package | Niche | When to pick it |
|---------|-------|-----------------|
| **NumPyro** | Full PPL with distributions, guides, inference algorithms | Default starting point for JAX Bayesian modeling |
| **BlackJAX** | Composable MCMC / SMC kernels (NUTS, HMC, MALA, MCLMC, tempered SMC, Pathfinder, SVGD) with a low-level `init`/`step` API | You want to write the sampler loop yourself, or plug kernels into a NumPyro log-prob, or you need adaptive tempered SMC |
| **GPJax** | Full Gaussian process framework: kernels, exact + sparse variational GPs, Laplace / MCMC hyperparameters | You're doing GP regression / classification inside a JAX pipeline |
| **tinygp** | Minimalist JAX GP with quasi-separable kernels (celerite2-style O(N) for 1D GPs) | Light GP embedded in a NumPyro model function (`numpyro.sample` sites); timeseries GPs with long sequences |
| **emcee** | Goodman-Weare affine-invariant ensemble sampler (NumPy) — the astronomy-community default | Legacy pipelines with black-box log-probs, non-JAX codebases, or when NUTS over-tunes on cheap likelihoods |
| **pocoMC** | Preconditioned tempered SMC with normalizing-flow reparameterization (PyTorch) | Multimodal / strongly-correlated / expensive-likelihood posteriors; also returns marginal likelihood |
| **corner** | Matplotlib-based 1D/2D marginal grid plots | Publication-quality posterior summary from `(nsamples, ndim)` arrays or ArviZ `InferenceData` |

> **No Non-Reversible Parallel Tempering in JAX**: If NUTS still fails to mix after BlackJAX tempered SMC, fall back to `consensus-mcmc-pigeons` — `Pigeons.jl` remains the only production NRPT option in either ecosystem. Cross-language bridging works if the rest of the project is Python-first.

## Routing Decision Tree

```
What is the Bayesian inference task?
|
+-- Multimodal posterior (separated modes found via mcmc-diagnostics; high R-hat is a symptom to diagnose, and agreeing chains can still miss a mode)?
|   --> science-suite:consensus-mcmc-pigeons
|
+-- Data too large for one sampler, posterior unimodal (divide and conquer)?
|   --> science-suite:consensus-monte-carlo
|
+-- Neural ODE / UDE with posterior uncertainty (Julia Turing+DiffEq+Lux)?
|   --> science-suite:bayesian-ude-workflow
|
+-- Neural ODE / UDE with posterior uncertainty (Python/JAX Diffrax+Equinox+NumPyro)?
|   --> science-suite:bayesian-ude-jax
|
+-- Sparse Bayesian regression / credible intervals on SINDy coefficients?
|   --> science-suite:bayesian-sindy-workflow (horseshoe prior, ensemble SINDy, UQ-SINDy)
|
+-- Bayesian PINN (BPINN / BNNODE)?
|   --> science-suite:bayesian-pinn (internal AdvancedHMC, not Turing)
|
+-- Are the fitted parameters determined by the data, for any model (huge covariance, correlated
|   parameters, profile likelihood, Fisher information)?
|   --> science-suite:parameter-identifiability
|
+-- Relaxation / kinetics parameters (positive time constants, stretched-exponential
|   vs multi-mode, label switching, XPCS g2 or DMA fits)?
|   --> references/relaxation-kinetics-inference.md in this skill, then science-suite:jax-optimization-pro
|       (point fit), numpyro-core-mastery (or turing-model-design) and mcmc-diagnostics;
|       spectrum or mode count --> science-suite:relaxation-spectrum-inference
|
+-- Event-time / self-exciting / Hawkes data?
|   --> science-suite:point-processes
|
+-- Designing or scaling variational inference (basic NumPyro SVI setup: numpyro-core-mastery)?
|   --> science-suite:variational-inference-patterns
|
+-- Diagnose MCMC convergence / posterior quality?
|   --> science-suite:mcmc-diagnostics
|
+-- General model building in Python / JAX (none of the above)?
|   --> science-suite:numpyro-core-mastery
|
+-- General model building in Julia (none of the above)?
|   --> science-suite:turing-model-design
|
+-- None of the above / concern is ambiguous?
    --> Delegate to statistical-physicist for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Skill Selection Table

| Task | Skill |
|------|-------|
| NumPyro models, NUTS, basic SVI setup | `science-suite:numpyro-core-mastery` |
| Turing.jl, Julia samplers | `science-suite:turing-model-design` |
| Multimodal posterior, parallel tempering | `science-suite:consensus-mcmc-pigeons` |
| Data-parallel posterior (consensus Monte Carlo) | `science-suite:consensus-monte-carlo` |
| Bayesian neural ODE / UDE (Julia) | `science-suite:bayesian-ude-workflow` |
| Bayesian neural ODE / UDE (Python / JAX) | `science-suite:bayesian-ude-jax` |
| Bayesian SINDy with credible intervals | `science-suite:bayesian-sindy-workflow` |
| Bayesian PINN (BPINN / BNNODE) | `science-suite:bayesian-pinn` |
| Hawkes / self-exciting event data | `science-suite:point-processes` |
| ELBO, flows, amortized VI, designing or scaling VI | `science-suite:variational-inference-patterns` |
| R-hat, ESS, ArviZ plots | `science-suite:mcmc-diagnostics` |

## Checklist

- [ ] Run MCMC diagnostics (`science-suite:mcmc-diagnostics`) on every posterior before interpreting results
- [ ] Verify R-hat < 1.01, bulk and tail ESS > 400 per parameter, BFMI > 0.3 and no unexplained divergences before reporting
- [ ] Where the model has a least-squares objective, a least-squares warm start can seed chains; otherwise use model-appropriate, dispersed initializations (a single shared start can hide separated modes)
- [ ] Check prior predictive distribution before running inference
- [ ] Validate posterior predictive against held-out data
- [ ] Prefer NumPyro for GPU-accelerated large-scale inference; Turing.jl for Julia workflows
- [ ] Use VI (`science-suite:variational-inference-patterns`) for exploratory modeling; NUTS for final results
- [ ] If R-hat persists above 1.01, first separate multimodality from insufficient warmup, poor parameterization, and divergences (`science-suite:mcmc-diagnostics`); switch to Pigeons via `science-suite:consensus-mcmc-pigeons` when multimodality is the cause
- [ ] For neural ODEs / UDEs with uncertainty, follow the staged pipeline in `science-suite:bayesian-ude-workflow`
- [ ] For mixtures of relaxation modes, order the time constants, report permutation-invariant summaries, and compare models on held-out curves or protocols (pointwise LOO on one correlated curve overstates evidence)
- [ ] Document model assumptions, priors, and likelihood choices explicitly

## Further reading in this skill

- `references/relaxation-kinetics-inference.md`: observation models, priors, label switching, model comparison, posterior predictive checks, diagnostics, least-squares warm start then NUTS (NumPyro sketch). Open it for any relaxation, aging or kinetics fit.
