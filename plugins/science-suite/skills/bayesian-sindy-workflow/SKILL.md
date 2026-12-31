---
name: bayesian-sindy-workflow
disable-model-invocation: true
description: Build Bayesian SINDy workflows with horseshoe priors, ensemble SINDy, and UQ-SINDy. Use when you need credible intervals on SINDy coefficients, threshold-exceedance (pseudo-inclusion) probabilities for library terms, comparison of candidate libraries on held-out trajectories, or uncertainty on a discovered history-dependent law with a collinear memory library. Use proactively when the user mentions horseshoe prior, spike-and-slab, Bayesian SINDy, UQ-SINDy, inclusion probability, posterior SINDy, or sparse Bayesian regression on a dynamical-system library. Classical SINDy goes to equation-discovery; relaxation-time posteriors go to bayesian-inference.
---

# Bayesian SINDy Workflow

Classical SINDy (see `equation-discovery`) returns a single point estimate of the sparse coefficient vector via sequentially-thresholded least squares. When measurement noise is non-trivial, library terms are correlated, or the application requires credible intervals and term-level exceedance probabilities, use a **Bayesian SINDy** formulation instead.

## Expert Agent

- **`statistical-physicist`** (primary): sparse-regression inference, horseshoe priors, MCMC convergence (`${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`)
- **`julia-pro`** (secondary): Turing UQ-SINDy and Julia-side workflows (`${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`)

## When to prefer Bayesian SINDy vs classical SINDy

| Situation | Use |
|-----------|-----|
| Fast point estimate on clean data, single right answer | Classical SINDy (`equation-discovery`) |
| Need credible intervals on each active coefficient | **Bayesian SINDy** (this skill) |
| Library terms are correlated, STLSQ threshold is ambiguous | **Bayesian SINDy** — posterior uncertainty reveals the correlation |
| Measurement noise is high, want robust sparsity | **Bayesian SINDy** with horseshoe prior |
| Compare candidate libraries (which subset is best?) | Fit each with **Bayesian SINDy**, compare predictive scores on held-out trajectories or protocols (`mcmc-diagnostics`); pointwise PSIS-LOO within one trajectory overstates the evidence |
| Working inside a Bayesian UDE workflow that also needs symbolic extraction | **Bayesian SINDy** composed with `bayesian-ude-workflow` |

## Three Bayesian SINDy routes

1. **Horseshoe prior on `Xi`** — a continuous sparsifying prior on the coefficient vector, sampled with NUTS. Each library term gets a credible interval and a threshold-exceedance probability (the horseshoe puts no mass at exactly zero, so this is not a model-inclusion probability). Focus of the worked example below. A discrete spike-and-slab prior gives inclusion probabilities but needs `DiscreteHMCGibbs` or `MixedHMC` (NumPyro) or Gibbs (Turing), not plain NUTS; no code is given here.

2. **Ensemble SINDy (PySINDy `EnsembleOptimizer`)** — bootstrap the data, run classical SINDy repeatedly, collect an empirical distribution over inclusion frequencies and coefficient values. Cheap, parallel, and good enough for exploratory uncertainty. Not a proper posterior but useful as a baseline.

3. **UQ-SINDy (Turing)** — Julia-side Bayesian posterior on the sparse coefficients: a `Turing.@model` for the explicit regression `dXdt = Theta * Xi` on a library matrix `Theta` built as in Stage 2. See `references/julia-turing-uq-sindy.md` and `turing-model-design` for the full workflow.

## Worked example — Lorenz-63 with horseshoe prior

The canonical SINDy benchmark. Lorenz-63 has 3 state variables and, in a second-order polynomial library of 10 terms, only 7 active terms across the 3 state equations (2 in `dx/dt`, 3 in `dy/dt`, 2 in `dz/dt`). Target: those 7 terms flagged and the 23 inactive terms not. The NumPyro stages were not run here; see the Stage 5 caveat.

### Stage 1 — Generate ground-truth data

```python
import numpy as np
from scipy.integrate import solve_ivp

def lorenz(t, u, sigma=10.0, rho=28.0, beta=8/3):
    x, y, z = u
    return [sigma*(y - x), x*(rho - z) - y, x*y - beta*z]

t_eval = np.linspace(0, 10, 5000)
sol = solve_ivp(lorenz, (0, 10), [1.0, 1.0, 1.0], t_eval=t_eval, rtol=1e-10)
X = sol.y.T                                          # (5000, 3)

rng = np.random.default_rng(0)
X_noisy = X + 0.01 * X.std(axis=0) * rng.standard_normal(X.shape)
dXdt = (X_noisy[2:] - X_noisy[:-2]) / (t_eval[2:] - t_eval[:-2])[:, None]
X_mid = X_noisy[1:-1]                                # (4998, 3)
```

Real workflows use smoothing splines or weak-form derivatives; central differences keep the example minimal but are noisy (see Stage 5).

### Stage 2 — Build the candidate library

Second-order polynomial library: `1, x, y, z, x², y², z², xy, xz, yz` (10 features).

```python
def build_library(X):
    x, y, z = X.T
    return np.column_stack([
        np.ones_like(x), x, y, z,
        x*x, y*y, z*z, x*y, x*z, y*z,
    ])

Theta = build_library(X_mid)                         # (4998, 10)
# Ground truth coefficients:
#   dx/dt = -10 x + 10 y             -> terms: x, y
#   dy/dt =  28 x - y - xz           -> terms: x, y, xz
#   dz/dt = -(8/3) z + xy            -> terms: z, xy
# 7 active terms across 30 possible (10 features x 3 states)
```

### Stage 3 — Fit horseshoe prior with NumPyro + NUTS

```python
# illustrative, not run
import jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

jax.config.update("jax_enable_x64", True)

def bayesian_sindy(Theta, dXdt):
    n_feat, n_states = Theta.shape[1], dXdt.shape[1]
    tau = numpyro.sample("tau", dist.HalfCauchy(0.1))
    lam = numpyro.sample("lam", dist.HalfCauchy(jnp.ones((n_feat, n_states))))
    Xi  = numpyro.sample("Xi",  dist.Normal(0.0, tau * lam))
    sigma = numpyro.sample("sigma", dist.HalfCauchy(jnp.ones(n_states)))
    numpyro.sample("obs", dist.Normal(Theta @ Xi, sigma), obs=dXdt)

kernel = NUTS(bayesian_sindy, target_accept_prob=0.9)
mcmc = MCMC(kernel, num_warmup=1000, num_samples=2000, num_chains=4, progress_bar=False)
mcmc.run(jax.random.PRNGKey(0), Theta=jnp.asarray(Theta), dXdt=jnp.asarray(dXdt))
samples = mcmc.get_samples()                         # {"Xi": (8000, 10, 3), ...}
```

The global scale `tau` pulls every coefficient toward zero; the per-coefficient local scale `lam` lets strongly supported terms escape. Horseshoe posteriors are funnel-shaped: if R-hat stays elevated, reparameterize with `numpyro.handlers.reparam` and `LocScaleReparam` (`numpyro-core-mastery`).

### Stage 4 — Diagnostics + PSIS-LOO

```python
import arviz as az
idata = az.from_numpyro(mcmc, log_likelihood=True)   # az.loo needs it

print(az.rhat(idata))                                # all < 1.01
print(az.ess(idata, method="bulk"))                  # > 400 per parameter

loo_full = az.loo(idata, pointwise=True)
print(loo_full)
```

Pointwise PSIS-LOO treats adjacent derivative estimates as independent although they share trajectory observations; validate on independent trajectories. See `mcmc-diagnostics` (R-hat / ESS / PSIS-LOO) and `numpyro-core-mastery` (NUTS tuning). If R-hat stays elevated, raise `target_accept_prob` to 0.95 or warmup to 2000.

### Stage 5 — Extract threshold-exceedance probabilities and credible intervals

```python
Xi_samples = samples["Xi"]                            # (8000, 10, 3)
exceed_prob = (jnp.abs(Xi_samples) > 0.1).mean(axis=0, dtype=jnp.float64)  # bool mean is float32   # (10, 3): P(|Xi| > 0.1), a threshold-exceedance probability (the horseshoe puts no mass at exact zero)
q05, q95 = jnp.quantile(Xi_samples, jnp.array([0.05, 0.95]), axis=0)
# Report terms with exceed_prob > 0.9 and their (q05, q95) credible intervals.
```

Target (not run here): the 7 active terms flagged, the other 23 not. Derivative noise from finite differences dominates this, not the sampler: an ordinary least-squares fit of the Stage 1/2 data (numpy, run) has standard errors of 2 to 3 on the constant and `x` terms (`dx/dt` x coefficient -9.9 ± 2.1, `dz/dt` constant -0.5 ± 3.1), so under a flat prior P(|Xi| > 0.1) of spurious terms reaches 0.97 and a fixed 0.1 cut in raw units cannot separate them. Standardise the library and use a relative threshold, use a weak form, or check the sampler on the exact right-hand side plus added noise. A cleaner criterion than a post-hoc cut is projection-predictive selection on the draws.

## Prior-sensitivity analysis

Sweep the `tau` scale in `dist.HalfCauchy(tau_scale)` across `[0.01, 0.1, 1.0, 10.0]` and re-run NUTS each time: smaller values over-shrink and miss active terms, larger values admit false positives. For a principled choice use the `p0` parameterization of Piironen & Vehtari (2017), `tau ~ HalfCauchy(p0 / (D - p0) * sigma / sqrt(n))`, with `p0` the prior-expected number of active terms (regularized horseshoe: `numpyro-core-mastery`).

## Memory-term libraries (history-dependent laws)

Exponentially weighted history columns (`../equation-discovery/references/history-dependent-sindy.md`) have nearly collinear neighbours: for the demonstration there, the design-matrix condition number (unit-norm columns) was 8 at one relaxation time per decade, 81 at two and 8.5e4 at four, over four decades. Consequences:

- Expect correlated neighbouring weights and horseshoe funnels; report functionals (sum of weights, mean log relaxation time), not single modes.
- Constrain mode weights non-negative (for example a `HalfNormal` scale mixture), not a signed horseshoe.
- Overlapping weak-form windows give correlated rows, so a product likelihood is overconfident (heuristic: widen the noise scale or use non-overlapping windows); pointwise PSIS-LOO has the same flaw, so compare libraries on held-out protocols.
- Fix the gauge of any hidden variable before reading coefficients.

## Julia sidebar — Turing UQ-SINDy pattern

The Julia equivalent is an explicit-regression horseshoe `Turing.@model` on `dXdt = Theta * Xi`; see `references/julia-turing-uq-sindy.md`.

## Composition with neighboring skills

- **Classical SINDy** (library construction, STLSQ, DataDrivenDiffEq.jl, PySINDy, PyDMD, PySR) -> `equation-discovery`
- **Parent routing; relaxation and kinetics posteriors** -> `bayesian-inference` (hub)
- **NumPyro NUTS mechanics and horseshoe-prior reparameterization** -> `numpyro-core-mastery`
- **Julia-side Turing `@model` patterns** -> `turing-model-design`
- **R-hat / ESS / PSIS-LOO / ArviZ workflows** -> `mcmc-diagnostics`
- **Bayesian UDE + SINDy** (symbolic extraction from learned neural corrections) -> `bayesian-ude-workflow`
- **Disjoint posterior modes from a correlated library** -> `consensus-mcmc-pigeons`

## Further reading in this skill

- `references/julia-turing-uq-sindy.md`: Turing horseshoe `@model` sketch; open it when the project is Julia-first.

## Checklist

- [ ] Built a polynomial library `Theta` of the suspected order; chose a horseshoe `tau` scale for the signal-to-noise ratio (default 0.1)
- [ ] Ran NUTS with at least 4 chains; verified R-hat < 1.01 and bulk ESS > 400 (`mcmc-diagnostics`); used `LocScaleReparam` if R-hat stayed elevated
- [ ] Computed threshold-exceedance probabilities `exceed_prob` on a standardised library with a relative threshold; reported terms with `P > 0.9` and their credible intervals
- [ ] Ran a prior-sensitivity sweep on `tau_scale`; compared with a classical SINDy estimate
- [ ] Compared the recovered Lorenz-63 support with the known 7-of-30 structure before using real data
- [ ] For multimodal posteriors: switched to `consensus-mcmc-pigeons` and re-ran via Turing + Pigeons.jl
- [ ] For memory-term libraries: reported functionals of the weights, constrained weights non-negative, and compared libraries on held-out protocols
