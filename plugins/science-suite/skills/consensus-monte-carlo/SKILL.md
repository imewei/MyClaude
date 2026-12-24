---
name: consensus-monte-carlo
disable-model-invocation: true
description: Divide-and-conquer Bayesian inference (Scott-2016 Consensus Monte Carlo) in NumPyro. Shard the data, sample each shard under the prior to the power 1/K, recombine draws by precision-weighted averaging, and check the result against a full-data or analytic posterior. Use when the data are too large for one NUTS run and the posterior is unimodal. For multimodal posteriors use consensus-mcmc-pigeons.
---

# Consensus Monte Carlo (NumPyro)

The posterior factorizes over independent shards: `p(θ|y) ∝ ∏_k p(θ)^(1/K) p(y_k|θ)`. Sample each factor separately, then average the draws with precision-matrix weights. This is not parallel tempering: for that see `consensus-mcmc-pigeons`.

## Expert Agent

- **`statistical-physicist`**: validity of the recombination, sampler diagnostics.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`
- **`jax-pro`** (secondary): NumPyro performance, per-device or per-job shard execution.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/jax-pro.md`

For model definition and NUTS tuning see `numpyro-core-mastery`; for diagnostics see `mcmc-diagnostics`.

## When it is valid

| Situation | Verdict |
|-----------|---------|
| Every sub-posterior Gaussian, full covariance weights | Exact (up to Monte Carlo error) |
| Smooth unimodal, many observations per shard per parameter | Approximation, improves as shards grow |
| Skewed sub-posteriors (few counts, rare events, scales near zero) | Biased; adding more shards of the same size can make it worse |
| Multimodal, label switching, discrete latents | Invalid: averaging lands between modes |
| Dependent data (time series, spatial fields) | Invalid under random sharding |
| Hierarchical models | Shard by group and combine global parameters only |

Averaging has no built-in error bar for non-Gaussian targets. Validate on a subset small enough to run full-data NUTS before trusting it at scale.

## Recipe, checked against the analytic posterior

Linear regression with known noise is exactly Gaussian, so the answer is known. Needs ArviZ >= 1.0.

```python
import numpyro

numpyro.enable_x64()  # float64; before any array is created

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

SIGMA, PRIOR_SD, K = 0.5, 2.0, 8


def model(x, y, prior_power=1.0):
    with numpyro.handlers.scale(scale=prior_power):  # shard prior = prior^(1/K)
        beta = numpyro.sample("beta", dist.Normal(0.0, PRIOR_SD).expand([2]).to_event(1))
    numpyro.sample("y", dist.Normal(x @ beta, SIGMA), obs=y)


def sample(key, x, y, prior_power):
    mcmc = MCMC(NUTS(model, dense_mass=True), num_warmup=1000, num_samples=2000,
                num_chains=4, chain_method="vectorized", progress_bar=False)
    mcmc.run(key, x, y, prior_power=prior_power, extra_fields=("energy", "diverging"))
    idata = az.from_numpyro(mcmc)
    diag = {
        "rhat": float(az.rhat(idata)["beta"].max()),
        "ess": float(az.ess(idata)["beta"].min()),
        "bfmi": float(az.bfmi(idata)["energy"].min()),
        "divergences": int(mcmc.get_extra_fields()["diverging"].sum()),
    }
    assert diag["rhat"] < 1.01 and diag["ess"] > 400, diag
    assert diag["bfmi"] > 0.3 and diag["divergences"] == 0, diag
    return mcmc.get_samples()["beta"], diag


def combine(draws):
    """draws: (K, S, d), same S per shard. theta_s = (sum W_k)^-1 sum W_k theta_ks."""
    weights = jnp.stack([jnp.linalg.inv(jnp.atleast_2d(jnp.cov(d, rowvar=False))) for d in draws])
    weighted = jnp.einsum("kij,ksj->si", weights, draws)
    return jnp.linalg.solve(weights.sum(0), weighted.T).T


rng = np.random.default_rng(0)
n = 4000
x = np.column_stack([np.ones(n), rng.normal(1.0, 1.0, n)])  # uncentred: correlated posterior
y = x @ np.array([1.0, -0.5]) + SIGMA * rng.normal(size=n)

shards = np.array_split(rng.permutation(n), K)  # random shards; keeps every row
assert sum(map(len, shards)) == n

keys = jax.random.split(jax.random.key(1), K + 1)
results = [sample(keys[k], x[i], y[i], 1.0 / K) for k, i in enumerate(shards)]
for k, (_, diag) in enumerate(results):
    print(f"shard {k}: {diag}")
combined = combine(jnp.stack([draws for draws, _ in results]))
full, _ = sample(keys[K], x, y, 1.0)

exact_cov = np.linalg.inv(x.T @ x / SIGMA**2 + np.eye(2) / PRIOR_SD**2)
exact_mean = exact_cov @ x.T @ y / SIGMA**2
exact_sd = np.sqrt(np.diag(exact_cov))

assert combined.dtype == jnp.float64
for name, draws in [("consensus", combined), ("full NUTS", full)]:
    err = np.abs(np.asarray(draws.mean(0)) - exact_mean) / exact_sd
    ratio = np.asarray(draws.std(0, ddof=1)) / exact_sd
    print(f"{name}: mean error {err} sd, sd ratio {ratio}")
    assert err.max() < 0.1 and np.abs(ratio - 1).max() < 0.05
    assert np.abs(np.cov(draws, rowvar=False) - exact_cov).max() < 0.1 * exact_cov.max()
```

- Use the full covariance matrix as weight. Per-parameter (inverse variance) weights ignore correlations between parameters and are not exact even for Gaussians.
- Draws are paired by index across shards, so every shard needs the same draw count.
- Shards are independent jobs: run one per device or batch job, save the draws, combine once.
- Report diagnostics for every shard. One bad shard contaminates the combined draws.

## Positive parameters and non-Gaussian bias

Positive and bounded parameters can be averaged in unconstrained coordinates (`log σ`, often less skewed) and transformed afterwards, or averaged directly. The prior must be tempered **in the same coordinates you average in**:

| Average in | Shard prior | NumPyro |
|------------|-------------|---------|
| Unconstrained `u` | `p(u)^(1/K)`, Jacobian included | `handlers.scale` around the sample site |
| Constrained `θ` | `p(θ)^(1/K)` | sample normally, add `factor((1/K - 1) * prior.log_prob(θ))` |

`handlers.scale` also scales the transform's log-Jacobian, so it does **not** give `p(θ)^(1/K)` on a constrained site. For an unconstrained site the two rows coincide. Each shard posterior must be proper: check this for heavy-tailed priors and weakly informative shards.

The block below verifies both routes, then measures the bias on a Poisson rate, where every posterior is a Gamma and no MCMC error obscures the result.

```python
import numpyro

numpyro.enable_x64()

import jax
import numpy as np
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

A, B = 2.0, 1.0  # Gamma(shape, rate) prior


def prior_only(route, power):
    prior = dist.Gamma(A, B)
    if route == "scale":
        with numpyro.handlers.scale(scale=power):
            numpyro.sample("lam", prior)
    else:
        lam = numpyro.sample("lam", prior)
        numpyro.factor("temper", (power - 1.0) * prior.log_prob(lam))


# power 1/4: u-space tempering is Gamma(A/4, B/4); theta-space is Gamma((A-1)/4+1, B/4).
# Compare the sd (untempered: 1.41); the u-space mean is A/B at any power.
for route, shape in [("scale", A / 4), ("factor", (A - 1) / 4 + 1)]:
    expected = np.sqrt(shape) / (B / 4)
    mcmc = MCMC(NUTS(prior_only), num_warmup=2000, num_samples=20000, progress_bar=False)
    mcmc.run(jax.random.key(0), route, 0.25)
    sd = float(mcmc.get_samples()["lam"].std())
    print(f"{route}: sd {sd:.3f}, expected {expected:.3f}")
    assert abs(sd / expected - 1) < 0.1


def bias(n_per_shard, k, space, seed):
    """Consensus mean minus exact mean, in exact posterior standard deviations."""
    counts = np.random.default_rng(seed).poisson(0.7, size=(k, n_per_shard))
    s = counts.sum(1)
    shape = (A / k + s) if space == "log" else ((A - 1) / k + 1 + s)
    rate = B / k + n_per_shard
    # loggamma: small shapes underflow to 0 if drawn with gamma() and then logged
    log_draws = np.asarray(jax.random.loggamma(jax.random.key(seed), shape, shape=(20_000, k))) - np.log(rate)
    z = log_draws if space == "log" else np.exp(log_draws)
    assert z.dtype == np.float64 and np.isfinite(z).all()
    w = 1.0 / z.var(0, ddof=1)
    out = z @ w / w.sum()
    lam = np.exp(out) if space == "log" else out
    mean, sd = (A + s.sum()) / (B + counts.size), np.sqrt(A + s.sum()) / (B + counts.size)
    return float((lam.mean() - mean) / sd)


for space in ("theta", "log"):
    avg = {(n, k): np.mean([bias(n, k, space, seed) for seed in range(20)])
           for n, k in [(5, 20), (5, 100), (500, 20)]}
    print(space, {key: f"{v:+.2f} sd" for key, v in avg.items()})
    assert avg[5, 100] > 0.4 and avg[5, 100] > avg[5, 20]  # more small shards: more bias
    assert abs(avg[500, 20]) < 0.05  # large shards: bias nearly gone
```

Averaged over 20 data sets with about 3.5 counts per shard, the recombined mean from 100 shards is biased upward by more than half a posterior standard deviation in both coordinate systems, more than with 20 shards. The cause is that each shard's variance depends on its mean, so the weights are correlated with the values they weight. Log coordinates did not reduce the average bias here. A single data set can look much better or worse than the average, so one good comparison does not validate the method. Large shards remove most of the bias.

For a model with several sites, stack the unconstrained draws into one `(K, S, d)` array (for example `[beta, log(sigma)]`) before calling `combine`, so the weights capture cross-parameter correlation.

## Checklist

- [ ] Sharding is random (or by group), seeded, and keeps every observation
- [ ] Shard prior is tempered in the coordinates being averaged, and each shard posterior is proper
- [ ] R-hat, ESS, BFMI and divergences checked per shard
- [ ] Sub-posteriors inspected for skew and multimodality
- [ ] Compared with a full-data posterior on a tractable subset
- [ ] Reported as an approximation unless the model is Gaussian
