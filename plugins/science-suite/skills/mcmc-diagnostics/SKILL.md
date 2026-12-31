---
name: mcmc-diagnostics
disable-model-invocation: true
description: Master MCMC convergence diagnostics with R-hat, ESS, trace plots, and divergence checking. Use when validating Bayesian inference results from Turing.jl. Also use when chains look poorly mixed, R-hat is too high, effective sample size is low, or divergent transitions appear. Use proactively when interpreting posterior samples, debugging sampler performance, or deciding whether to reparameterize a model, even if the user only mentions "my MCMC isn't converging."
---

# MCMC Diagnostics

## Expert Agents

MCMC diagnostics applies to any Bayesian workflow — Turing.jl, NumPyro, or
Pigeons-tempered chains. Delegate to:

- **`julia-pro`**: Julia/Turing.jl + MCMCChains workflows.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`
- **`statistical-physicist`**: Bayesian inference theory, sampler geometry,
  PSIS-LOO model comparison, ArviZ post-processing across PPLs.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`
- **`jax-pro`**: NumPyro-side diagnostics and JAX-accelerated post-processing.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/jax-pro.md`

Used by `turing-model-design`, `consensus-mcmc-pigeons`, `bayesian-ude-workflow`,
`numpyro-core-mastery`, and `neural-pde` (BPINN section) — convergence checks
are the common acceptance gate for every Bayesian workflow in this suite.

---

## Essential Diagnostics

```julia
using MCMCChains

# Summary statistics
summarize(chain)

# R-hat (should be < 1.01)
rhat(chain)

# Effective sample size (should be > 400)
ess(chain)

# Trace plots
plot(chain[:parameter])

# Autocorrelation
autocorplot(chain[:parameter])
```

---

## Convergence Criteria

| Metric | Target | Meaning |
|--------|--------|---------|
| R-hat | < 1.01 | Chains converged |
| ESS (bulk and tail) | > 400 in total (about 100 per chain, 4 chains) | Sufficient samples |
| Trace plots | Good mixing | Stationarity |
| Divergences | 0 | No sampling issues |

---

## Common Problems

| Issue | Solution |
|-------|----------|
| R-hat > 1.01 | Run longer, reparameterize |
| Low ESS | More samples or better geometry (reparameterize); thinning discards draws and does not raise ESS |
| Divergences | Non-centered parameterization |
| Poor mixing | Adjust step size |

---

## Python / NumPyro Workflow

```python
import arviz as az
import numpyro
from numpyro.infer import MCMC, NUTS
numpyro.enable_x64()                                   # float64; before any array is created

mcmc = MCMC(NUTS(model), num_warmup=1000, num_samples=2000, num_chains=4)
mcmc.run(rng_key, x, obs=y, extra_fields=("energy",))  # model(x, obs=None): the same signature is used for fitting and prediction

# Posterior predictive draws (needed for az.loo_pit below)
from numpyro.infer import Predictive
pp = Predictive(model, mcmc.get_samples())(rng_key_pp, x, obs=None)  # same predictor rows x as the fit; obs=None so "obs" is sampled, not conditioned

# Convert to ArviZ InferenceData
idata = az.from_numpyro(mcmc, posterior_predictive=pp, log_likelihood=True)  # az.loo_pit and az.compare need it

az.summary(idata)                 # R-hat, ESS bulk/tail, MCSE, HDI
az.rhat(idata)                    # Target < 1.01
az.ess(idata, method="bulk")      # Target > 400 (also "tail")
az.plot_trace(idata)
az.plot_rank(idata)               # Rank plots — robust alternative to trace
az.plot_energy(idata)             # HMC energy / BFMI
```

**Model comparison** (PSIS-LOO):
```python
az.compare({"model_a": idata_a, "model_b": idata_b})  # ArviZ 1.x: no ic= argument (TypeError); build each idata with az.from_numpyro(mcmc, log_likelihood=True)
az.loo_pit(idata, y="obs")        # arviz 0.x keyword (arviz 1.x: var_names="obs" instead of y=); "obs" = observed site name; needs posterior_predictive and log_likelihood above
```

> **ArviZ v1.0 (2025) is a major-version bump**. The `az.rhat`, `az.ess`, `az.summary`, and `from_numpyro` function names are preserved but internal behavior changed — verify compatibility of pipelines written against `arviz<1.0` before upgrading.

---

## Checklist

- [ ] R-hat < 1.01 for all parameters
- [ ] Bulk and tail ESS > 400 in total (about 100 per chain with 4 chains)
- [ ] Trace plots show good mixing
- [ ] No divergent transitions
- [ ] BFMI > 0.3 per chain (`az.bfmi(idata)`; needs `extra_fields=("energy",)` in `mcmc.run`)
