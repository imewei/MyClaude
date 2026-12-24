# Bayesian counterpart: contraction, prior sensitivity, prior-dominated parameters

A posterior always exists; whether the data shaped it is a separate question. Sampler mechanics: [numpyro-core-mastery](../../numpyro-core-mastery/SKILL.md). Convergence checks (R-hat, ESS, divergences): [mcmc-diagnostics](../../mcmc-diagnostics/SKILL.md). Priors for time constants and weights, label switching, posterior predictive checks: [relaxation-kinetics-inference](../../bayesian-inference/references/relaxation-kinetics-inference.md). The likelihood-side tools (profile, Fisher information): [fim-and-profile-likelihood](fim-and-profile-likelihood.md).

## Contents
- 1. Posterior-to-prior contraction
- 2. The prior-sensitivity run
- 3. Posterior against profile likelihood
- 4. What the sampler diagnostics do not tell
- 5. Worked check (script) and a NumPyro sketch
- 6. What to report

## 1. Posterior-to-prior contraction

For a scalar parameter with prior variance s0^2 and marginal posterior variance s^2, c = 1 - s^2 / s0^2. c near 1: the data dominate. c near 0: the posterior is the prior. Use the prior you actually sampled.

Limits. c depends on the prior width: a very wide prior gives c near 1 even when the posterior is physically wide, so always read it with the posterior width in the units of the parameter (relative width of tau, width in decades). For skewed or bounded posteriors, compare quantile ranges instead of variances. c is per parameter; a ridge shows up as posterior correlations near plus or minus 1, not in c.

## 2. The prior-sensitivity run

1. Refit the same data and likelihood with at least two other priors for every parameter of interest: shifted by about one prior sd, and widened and narrowed by a factor of 2.
2. Compare the posterior mean or median shift in units of the posterior sd, the interval edges, and c.
3. Flag a parameter as prior-dominated when the shift is a sizeable fraction of its posterior sd (a quarter or more is a working threshold `[heuristic]`), or when c is below about 0.5 `[heuristic]`.
4. For a flagged parameter report it as prior-dominated, show the prior and posterior together, and give the prior. Report the data-determined quantity next to it (a time defined inside the window, a mean time only if the tail model is stated), or an interval over the range of plausible priors. Do not quote the posterior mean of a prior-dominated parameter as a measurement.

## 3. Posterior against profile likelihood

The posterior marginalises over the nuisance parameters and includes the prior; the profile maximises over them and has no prior. On a ridge the two differ: the profile shows how far the data allow the parameter to run, the marginal posterior shows where the prior and the volume of the ridge put the mass. When both are needed (they usually are), the profile separates the data's contribution from the prior's. A prior that cuts the ridge (an upper bound on tau, a floor on beta) makes the posterior look tight and the sampler healthy while the likelihood is flat; compare the posterior width with the profile width.

## 4. What the sampler diagnostics do not tell

R-hat, ESS and BFMI check that the chains explored the posterior, not that the data constrained it: a prior-dominated parameter samples perfectly. Symptoms of weak identifiability that diagnostics do show: divergences and funnels where modes merge or a weight goes to zero, posterior correlations near plus or minus 1 (banana-shaped pair plots), chains that drift along a ridge until the prior edge, and label switching. Use the least-squares covariance as a pre-screen (a singular or huge `pcov` before sampling), then the checks in sections 2 and 3 after it.

## 5. Worked check (script) and a NumPyro sketch

Script part 7 (`../scripts/stretched_exp_identifiability.py`): the stretched exponential of the other references, beta ~ Uniform(0.2, 1), ln tau ~ Normal(m0, 1) with m0 = -1 or +1 (the truth is 0), flat prior on A integrated out exactly, noise sd 0.01 known, posterior on a grid.

| window | posterior of ln tau, m0 = -1: mean, sd | m0 = +1: mean, sd | mean shift | contraction |
|---|---|---|---|---|
| wide (0.01 to 100 tau) | -0.015, 0.021 | -0.014, 0.021 | 0.001 | 1.000 |
| short (0.01 to 0.05 tau) | -0.09, 0.548 | 0.827, 0.760 | 0.917 | 0.561 |

Wide window: the prior is irrelevant (the shift is 0.05 posterior sd). Short window: moving the prior mean by 2 moves the posterior mean by 0.92, more than a posterior sd; the posterior mean tracks the prior. The profile interval for the same data (ln tau [-1.20, 3.01], width 4.2) shows how little the likelihood says.

```python
# illustrative, not run: JAX, NumPyro and ArviZ were not installed when this was written
import jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
numpyro.enable_x64()                                   # float64; before any array is created

def model(t, y, sigma, m0=0.0, s0=1.0):
    A = numpyro.sample("A", dist.LogNormal(0.0, 1.0))
    ln_tau = numpyro.sample("ln_tau", dist.Normal(m0, s0))
    beta = numpyro.sample("beta", dist.Uniform(0.2, 1.0))
    mu = A * jnp.exp(-jnp.exp(beta * (jnp.log(t) - ln_tau)))
    numpyro.sample("y", dist.Normal(mu, sigma), obs=y)

draws = {}
for m0 in (-1.0, 1.0):                                    # prior-sensitivity loop
    mcmc = MCMC(NUTS(model), num_warmup=1000, num_samples=2000, num_chains=4)
    mcmc.run(jax.random.PRNGKey(0), t, y, sigma, m0=m0, extra_fields=("energy",))
    draws[m0] = mcmc.get_samples()["ln_tau"]
shift_in_sd = abs(draws[-1.0].mean() - draws[1.0].mean()) / draws[-1.0].std()
```

## 6. What to report

| Item | Content |
|---|---|
| Per parameter | posterior summary, prior, contraction, shift under the sensitivity run |
| Flagged parameters | "prior-dominated" in the text and the table; the prior stated |
| Alongside | profile interval or the posterior correlation of the ridge pair |
| Derived quantities | computed per posterior draw, not from posterior means |
| Diagnostics | R-hat, ESS, divergences, BFMI, as in the sibling references |
