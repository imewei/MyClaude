---
name: equation-discovery
disable-model-invocation: true
description: Data-driven equation discovery with SINDy (Sparse Identification of Nonlinear Dynamics) using DataDrivenDiffEq.jl (Julia) and PySINDy (Python). Covers library construction, sparse regression (STLSQ, SR3), implicit and weak-form / integral SINDy, symbolic regression, validation, and history-dependent laws (internal state variables, memory and integral terms, identifiability with a partly observed state). Use when identifying governing equations or kinetic and constitutive laws from trajectory data, including hysteresis, aging or structure-recovery kinetics, and relaxation spectra from stress or scattering time series. Posterior uncertainty on discovered terms goes to bayesian-sindy-workflow.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Equation Discovery

Discover governing equations directly from trajectory data using sparse regression (SINDy) and symbolic regression. Supports both Julia (DataDrivenDiffEq.jl) and Python (PySINDy) ecosystems.

---

## Expert Agents

- **`nonlinear-dynamics-expert`**: Domain expertise for dynamical systems, sparsity-promoting regression, and model selection.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/nonlinear-dynamics-expert.md`
- **`julia-pro`**: Implementation, debugging, and performance tuning for Julia-based SINDy workflows.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`

---

## Mode Flag

- `--mode quick`: routing table + agent delegation only
- `--mode standard` (default): overview, thresholding strategies, and routing
- `--mode deep`: full DataDrivenDiffEq.jl / PySINDy API — see Reference Files below

---

## SINDy Overview

SINDy (Sparse Identification of Nonlinear Dynamics) recovers governing equations from data:

```text
dX/dt = Theta(X) * Xi
```

- **X**: State matrix (n_samples x n_states)
- **dX/dt**: Time derivative matrix (measured or numerically estimated)
- **Theta(X)**: Library matrix of candidate nonlinear functions (polynomials, trig, etc.)
- **Xi**: Sparse coefficient matrix — nonzero entries reveal the active terms

The key insight: most dynamical systems have **sparse** representations in a suitable function basis. Sparsity-promoting regression recovers the few active terms.

---

## Thresholding Strategies

| Algorithm | Best For | Key Parameter | Notes |
|-----------|----------|---------------|-------|
| **STLSQ** | Clean data, default choice | `threshold` (0.01-0.3) | Sequential thresholded least squares; fast, interpretable |
| **SR3** | Noisy data, relaxed sparsity | `threshold`, `relaxation` | Sparse relaxed regularized regression; more robust to noise |
| **ADMM** | Constrained problems | `threshold`, `rho` | Alternating direction method of multipliers; sparsity/penalty settings only, physical constraints (e.g. conservation) must be formulated explicitly |

Full solver calls for each algorithm are in `references/julia-datadriven-diffeq.md`.

---

## Validation Strategies

1. **Cross-prediction on held-out data**: Split trajectories into train/test; fit on train, predict on test
2. **Pareto front sweep**: Vary the sparsity threshold and plot model complexity vs prediction error
3. **Multi-trajectory validation**: Fit on one trajectory, validate on independent initial conditions
4. **Long-time stability**: Simulate discovered equations well beyond the training time horizon

> **Rule:** Always validate on held-out data not used in the SINDy fit. In-sample error is misleading for sparse models. The threshold-sweep script lives in `references/julia-datadriven-diffeq.md`; treat its `X_test`/`t_test` as validation trajectories used to choose the threshold, and report final error on a separate test set not used for that choice.

---

## Handling Noisy Data

| Noise Level | Strategy | Details |
|-------------|----------|---------|
| **Clean** (SNR > 100) | Direct STLSQ | Use raw derivatives; `threshold=0.05-0.1` |
| **Moderate** (SNR 10-100) | Smoothed derivatives + SR3 | Apply Savitzky-Golay or total variation smoothing before SINDy; use SR3 for robustness |
| **High** (SNR < 10) | Integral SINDy or ensemble | Use weak-form / integral formulation to avoid derivative estimation; ensemble averaging over subsampled data |

> **Rule:** Never use finite differences on noisy data. Use smoothed or integral formulations.

---

## History-Dependent Laws (memory, hysteresis, aging)

Plain SINDy assumes the measured state is complete. When the output depends on the past of the input, pick one remedy: augment the state with an internal variable plus input-state cross terms (`|gamma_dot| * lambda`); add exponentially weighted memory features as library columns; or delay-embed output and input.

- Use the weak / integral form: it removes differentiation of noise, not noise inside `Theta(x)`.
- Steady-state data fix only rate ratios (`k_d/k_b`); add transients. One oscillation frequency identifies two numbers (`G'`, `G''`).
- Exponential-memory dictionaries are ill-conditioned: report integrated functionals (`G_inf`, sum of weights, mean log relaxation time), not mode lists.
- Rate-independent hysteresis needs library terms of degree one in the input rate; SINDy does not find relay thresholds (hysteron fit: `../nonlinear-dynamics/references/history-dependent-models.md`).
- Validate on a protocol (rate, amplitude, waiting time) that was not fitted.

Worked examples: `references/history-dependent-sindy.md`.

---

## Connection to UDE

After training a Universal Differential Equation (UDE), use SINDy on the trained neural network to extract symbolic equations -- the **UDE+SINDy pipeline**:

1. Train UDE with neural network closure (see **sciml-modern-stack** skill)
2. Generate synthetic data from the trained UDE
3. Apply SINDy to the neural network output to recover interpretable equations
4. Validate the symbolic model against the original data

---

## Bayesian SINDy — posterior uncertainty on discovered coefficients

Horseshoe-prior Bayesian SINDy, ensemble SINDy and UQ-SINDy live in **[bayesian-sindy-workflow](../bayesian-sindy-workflow/SKILL.md)**: a Lorenz-63 worked example (NumPyro + NUTS, ArviZ diagnostics), a prior-sensitivity sweep and a Julia Turing sidebar. Use it for credible intervals on coefficients, threshold-exceedance probabilities P(|Xi| > 0.1) (not model-inclusion probabilities), or PSIS-LOO diagnostics on one fitted library (pointwise LOO within one trajectory overstates evidence; compare candidate libraries on held-out trajectories or protocols).

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---------|---------|-----|
| Library too small | High residual, poor fit | Add domain-specific terms (trig, exp, cross terms) |
| Library too large | Overfitting, spurious terms | Increase sparsity threshold; use information criteria (AIC/BIC) |
| Noisy derivatives | Unstable coefficients across thresholds | Smooth data or use integral SINDy formulation |
| Insufficient data | Underdetermined system | Collect longer trajectories or multiple initial conditions |
| Wrong coordinate system | Complex equations with many terms | Transform to physically meaningful coordinates before SINDy |
| Threshold too aggressive | Missing true dynamics terms | Sweep thresholds and inspect Pareto front for elbow |

> **--mode deep required** for the full API reference below.

## Additional Resources

### Reference Files

- **`references/julia-datadriven-diffeq.md`** - Basis construction, thresholding algorithm calls, implicit SINDy, DifferentialEquations.jl discover-simulate-validate loop, threshold sweep script
- **`references/pysindy-and-symbolic-regression.md`** - Full PySINDy API, related Python packages (PyDMD, PySR, gplearn), Julia `SymbolicRegression.jl` symbolic regression
- **`references/history-dependent-sindy.md`** - Augmented-state and memory-feature libraries, weak-form SINDy for noisy data, identifiability with a partly observed state, runnable numpy examples (open when the output depends on input history)

## Routing Decision Tree

```text
Data-driven equation discovery from trajectory data (SINDy / PySINDy)?
  → This skill (science-suite:equation-discovery)

Need posterior uncertainty / threshold-exceedance probabilities on discovered terms?
  → science-suite:bayesian-sindy-workflow (../bayesian-sindy-workflow/SKILL.md)

Discovering residual dynamics inside a physics-based ODE?
  → UDE + SINDy pipeline — start with science-suite:bayesian-ude-workflow

Output depends on input history (internal state, memory terms, hysteresis)?
  → This skill, references/history-dependent-sindy.md; model classes in
    science-suite:nonlinear-dynamics (references/history-dependent-models.md)

Parameters of a known relaxation or kinetics model with uncertainty?
  → science-suite:bayesian-inference (references/relaxation-kinetics-inference.md)
```

## Checklist

- [ ] Verify derivative estimation method matches data noise level (finite difference for clean, smoothed/integral for noisy)
- [ ] Confirm candidate library includes domain-appropriate basis functions (polynomial, trig, exponential)
- [ ] Sweep sparsity thresholds and inspect the Pareto front (complexity vs prediction error) for the elbow
- [ ] Validate discovered equations on held-out trajectories not used during SINDy fitting
- [ ] Check long-time stability by simulating discovered equations well beyond training time horizon
- [ ] Ensure multi-trajectory validation uses independent initial conditions
- [ ] Compare STLSQ, SR3, and ADMM results to assess robustness of discovered terms
- [ ] Verify coordinate system is physically meaningful before applying SINDy
- [ ] Confirm UDE+SINDy pipeline extracts symbolic equations consistent with known physics
- [ ] For history-dependent laws, include input-state cross terms, fit in weak form, and validate on a protocol not used in the fit
