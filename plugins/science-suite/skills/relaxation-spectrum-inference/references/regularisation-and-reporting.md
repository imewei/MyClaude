# Regularisation, mode count and reporting

Companion to `SKILL.md`. Regularisation as a prior, how to choose its strength, what the data fix, how to choose the mode count, and a NumPyro and ArviZ sketch. Numbers marked "script" come from `../scripts/spectrum_inference_check.py` (two modes at adjacent-time ratio 1.5 or 4, 5 % log-normal noise, 40 frequencies over four decades, seeds 0 to 5; one configuration, not a law). The grid-NNLS recipe itself, with a checked example and bootstrap, is in [spectrum-inversion-and-uncertainty](../../constitutive-equations/references/spectrum-inversion-and-uncertainty.md) sections 3 and 4.

## 1. Regularisation is a prior

| Method | Penalty or prior | What it assumes | Reading the output |
|---|---|---|---|
| Tikhonov, non-negative | `‖(K g - d)/d‖^2 + lam^2 ‖D2 g‖^2`, `g >= 0` | Gaussian prior on second differences of g along ln tau, truncated at 0; `lam = sigma/s` with s the prior sd of a second difference (MAP estimate) | A point estimate. Its smoothness is the prior's. |
| Maximum entropy | `‖r/sigma‖^2 + alpha sum [g ln(g/m) - g + m]` (minimised; equals `‖r/sigma‖^2 - alpha S`) | A default spectrum `m` and a weight alpha; positivity is automatic | Point estimate pulled toward `m`; the result depends on `m` and alpha, which must be set and varied. |
| Gaussian-process prior on `log g` | `log g(ln tau) ~ GP(mu, k)`, length scale ell in decades | Smooth `log H`; ell sets the resolution | Posterior band. Features finer than ell are prior, not data. |
| Sparse prior on weights | Dirichlet with `a < 1`, or a shrinkage prior, on grid or mode weights | A few strong modes | Few spikes whose number and place the prior favours. |

The Bayesian versions put a hyperprior on the smoothness (s or ell) and on sigma, so the penalty is inferred and the band reports the uncertainty that a single lam hides. A band is only as honest as the prior: vary ell and the prior family and see which moments move (SKILL.md, "What to report"). Random-walk prior on `log g` with a NumPyro sketch: [spectrum-inversion-and-uncertainty](../../constitutive-equations/references/spectrum-inversion-and-uncertainty.md) section 6.

## 2. Choosing the penalty

| Rule | Needs | Notes |
|---|---|---|
| Discrepancy principle | sigma from replicates | Largest lam whose relative-residual rms is <= `safety x sigma`; safety 1 to 1.2 `[heuristic]`. With safety 1 the target can be unreachable when the noise of one draw has a larger rms than sigma (seen in exploration at 3 % noise); the script uses 1.2 and raises when even the weakest penalty fails, which signals a wrong error model or inconsistent data. |
| L-curve corner | nothing | Corner often ambiguous; use as a cross-check. |
| Generalised cross-validation | linear estimator | Derived for linear estimators; the non-negativity constraint makes the fit nonlinear, so only approximate `[heuristic]`. |
| Block cross-validation | contiguous held-out blocks | Costly; honest about extrapolation at the window edges. |
| Marginal likelihood (hierarchical Bayes) | a full model | Depends on the hyperprior widths. |

Effect of the penalty on the moments (script; `lam_d` is the discrepancy value): the strength and eta_0 are biased low, more as lam grows: -0.7 % to -3.7 % in eta_0 at `lam_d`, -1 % to -7.6 % at 3 `lam_d`, -4 % to -20 % at 10 `lam_d` (exploration on 8 noise draws of the two-mode data; the script asserts looser bounds). So the penalty belongs in the reported uncertainty; the bootstrap of the neighbour reference covers noise only.

## 3. What the data fix, and what a mode count adds

Measured with the script (5 % noise):

- **Kernel width.** The G'' kernel `x/(1 + x^2)` has FWHM `2 ln(2 + sqrt 3) = 2.63` in ln tau (1.14 decades). This is a heuristic scale for separating peaks in a model-free recovery. It is not a limit on detecting a second mode or on recovering the width of the spectrum (next two items).
- **Regularised spectrum.** At `lam_d` and at 0.3 and 3 times it, the recovered spectrum had one peak at both ratios, although two modes were present. Its strength-weighted sd of ln tau was 1.0 to 1.2 times the true value at ratio 4 and 1.6 to 2.9 times at ratio 1.5 (seed 0; the script asserts only that it exceeds 1.05 times at ratio 1.5 and stays within 0.9 to 1.4 times at ratio 4; the script runs one seed). Peak count is not a mode count; width is recoverable only when the modes are resolved.
- **Conditional versus unconditional times.** With exactly M = 2 imposed, refitting 30 noise draws gave a 90 % range of ln tau of 0.10 to 0.14 at ratio 4 (separation 1.39), but at least 0.9 in ln tau at ratio 1.5 (separation 0.41), larger than the separation. So the individual times are determined only when the modes are well separated and M is assumed. The tight times at ratio 4 come from the model form, which is a prior, not from the 1.14-decade kernel. Eta_0 had a replicate sd of 0.5 % to 0.8 % in both cases.
- **Equal fits at different counts.** At ratio 4, M = 3 gave a median chi-square gain over M = 2 of at most 1.0 (extra mode duplicated or at negligible weight) with the same eta_0: the count above the minimum is not determined. At ratio 1.5, M = 1 passed the chi-square goodness-of-fit test (5 %) in 63 % to 87 % of draws, although the likelihood gain of M = 2 was usually large (median 12 to 16): a goodness-of-fit stop reports one mode. The naive chi-square(2) reference for that gain is not guaranteed for a mode count (non-regular problem: the second mode's time is undefined at zero weight; [relaxation-identifiability](../../parameter-identifiability/references/relaxation-identifiability.md) section 4), so calibrate it by a parametric bootstrap from the M-mode fit. Script (seed 0; 300 null draws from the M = 1 fit of one draw, the same fit procedure for the draws and for the data, critical value applied to 30 draws): the 95 % point was 4.67 (chi-square(2): 5.99), and the second mode was detected in 100 % of the 30 draws, against 30 % rejection of M = 1 by the goodness of fit. The cutoff itself is noisy: 60 draws gave 3.84 to 3.96 in earlier versions and a reviewer run with 200 draws and a different fit procedure gave 5.88, so use several hundred draws, give the data exactly the fit procedure the draws had, and check the false-rejection rate on fresh null draws (the script gets 10 % on 60 fresh draws against a nominal 5 %). The bootstrap needs the noise model to be right.
- **Block cross-validation.** One-standard-error rule (smallest M within one standard error of the best score) over 12 draws of the same truth at ratio 1.5 chose M = 1 in 4 to 8 of the 12 and M = 2 in 3 to 8, depending on the seed; M = 3 in at most 1. Mode count at this resolution is a property of the noise draw.

Consequence: decide the count on held-out contiguous blocks or on held-out protocols (other temperatures, amplitudes), prefer the smaller M within one standard error, and report the moments across M and not the modes of one M. Evidence (marginal likelihood) depends on the prior widths of tau and weights; pointwise PSIS-LOO on one curve overstates the evidence ([relaxation-kinetics-inference](../../bayesian-inference/references/relaxation-kinetics-inference.md) section 4).

## 4. Reporting

Posterior predictive checks and permutation-invariant summaries: [relaxation-kinetics-inference](../../bayesian-inference/references/relaxation-kinetics-inference.md) sections 3 and 5. What this workflow adds:

- State the representation, grid, penalty rule and value, error model, and the window.
- Moments first, with the check that the window contains the part of the spectrum each moment weights: `integral H tau^k dln(tau)` is the plateau strength for k = 0, the viscosity for k = 1 (needs the terminal regime), and `J_e0` involves k = 2 (dominated by the slowest modes, the most fragile). The weight moves to slow times as k grows.
- Sensitivity: the same moment from a second grid, a second penalty rule, and M and M + 1.
- Absolute moduli carry the common-mode scale error ([representation-and-error-models](representation-and-error-models.md) section 3).
- No bare `tau_i = x +- y` from a free mode fit; give the set of fits that reach the noise level or the interval across M.

## 5. NumPyro and ArviZ sketch

```python
# illustrative, not run (NumPyro 0.22.0 and ArviZ 1.3.0 APIs read from source, not executed)
import jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
numpyro.enable_x64()                                   # float32 Cholesky of a squared-exponential kernel on 61 points can fail [verify]
from numpyro.infer import MCMC, NUTS, Predictive
import arviz as az

def model(K, ln_tau, tau, log_d=None):                 # K: (2n, J) kernel on a fixed grid; log_d: log [G', G'']
    x = ln_tau / jnp.log(10.0)                         # decades
    ell = numpyro.sample("ell", dist.LogNormal(jnp.log(0.7), 0.4))   # GP length scale, decades
    amp = numpyro.sample("amp", dist.HalfNormal(2.0))
    mu = numpyro.sample("mu", dist.Normal(8.0, 3.0))
    cov = amp**2 * jnp.exp(-0.5 * ((x[:, None] - x[None, :]) / ell) ** 2) + 1e-4 * amp**2 * jnp.eye(x.size)
    z = numpyro.sample("z", dist.Normal(jnp.zeros(x.size), 1.0))      # non-centred
    g = jnp.exp(mu + jnp.linalg.cholesky(cov) @ z)                     # physical spectrum, Pa per cell
    scale = numpyro.sample("scale", dist.LogNormal(0.0, 0.03))         # common-mode geometry factor: prior only
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.1))
    numpyro.deterministic("strength", g.sum())
    numpyro.deterministic("eta0", (g * tau).sum())
    numpyro.sample("obs", dist.Normal(jnp.log(scale * (K @ g)), sigma), obs=log_d)

mcmc = MCMC(NUTS(model, target_accept_prob=0.9), num_warmup=1000, num_samples=1000, num_chains=4)
mcmc.run(jax.random.PRNGKey(0), K, ln_tau, tau, log_d=jnp.log(d), extra_fields=("energy",))
pp = Predictive(model, mcmc.get_samples())(jax.random.PRNGKey(1), K, ln_tau, tau)
idata = az.from_numpyro(mcmc, posterior_predictive=pp, log_likelihood=True)   # 1.x default is log_likelihood=False
print(az.summary(idata, var_names=["ell", "amp", "sigma", "strength", "eta0"]))
az.plot_ppc_dist(idata, var_names=["obs"])   # 1.x names: plot_ppc_dist, plot_loo_pit, plot_energy; there is no plot_ppc
# model comparison across M or priors: az.compare({"a": idata_a, "b": idata_b}) (no ic= argument in 1.x)
```

The common-mode `scale` is identified only by its prior: the data fix the product `scale x g`, so the posterior of `strength` and `eta0` carries the prior width of `scale`. Float64 and the jitter `1e-4 amp^2` were chosen to avoid a failed Cholesky and were not run `[verify]`; if the Cholesky still fails, thin the grid or fix `ell`. Report R-hat, bulk and tail ESS, BFMI and divergences as in [mcmc-diagnostics](../../mcmc-diagnostics/SKILL.md) and [numpyro-core-mastery](../../numpyro-core-mastery/SKILL.md). For writing the same model in Turing.jl (priors, non-centred parameterisation) see [turing-model-design](../../turing-model-design/SKILL.md).

### API facts checked for this sketch

Versions installed into a scratch directory from PyPI on 2026-12-19: arviz 1.3.0, arviz-base 1.3.1, arviz-stats 1.3.3, arviz-plots 1.3.2, numpyro 0.22.0 (source read; not imported, JAX was not installed).

- ArviZ 1.x splits into packages; `import arviz` re-exports `arviz_base`, `arviz_stats` and `arviz_plots` names, which is where `from_numpyro`, `compare`, `bfmi`, `loo_pit`, `rhat`, `ess`, `summary` and `plot_energy` live. `plot_energy(dt, *, sample_dims=None, kind=None, show_bfmi=True, threshold=0.3, ...)`. `plot_loo_pit`, `plot_ppc_dist`, `plot_ppc_tstat` and `plot_ppc_interval` exist in arviz-plots 1.3.2; `plot_ppc` does not.
- `compare(compare_dict, method="stacking", var_name=None, reference=None, round_to="auto")` has no `ic` argument; `ic="loo"` from ArviZ 0.x raises a `TypeError`.
- `from_numpyro(posterior=None, *, prior=None, posterior_predictive=None, ..., log_likelihood=False, ..., num_chains=None)`: the log-likelihood group is off by default. Reading the source, `arviz_stats` raises `TypeError: log likelihood not found in inference data object` when the group is missing `[verify that compare and loo hit this path]`. Pass `log_likelihood=True` before any LOO or `compare`.
- `plot_ppc_dist(idata)` with default arguments was not run `[verify]`. `summary(data, var_names=None, ...)` takes `var_names` (arviz-stats 1.3.3).
- `numpyro.infer.util.unconstrain_fn(model, model_args, model_kwargs, params)` exists, is marked EXPERIMENTAL INTERFACE, and returns a dict of unconstrained values keyed by site (its docstring `:return:` line says "transformation", which is a docstring slip; the code applies the inverse transforms). `MCMC.run(init_params=...)` for a model kernel takes unconstrained values with a leading axis equal to `num_chains`. Together with the `plot_energy`, `plot_loo_pit` and `plot_ppc_dist` facts above, these facts were read in the source, not run, and they replaced the three `[verify]` tags of [relaxation-kinetics-inference](../../bayesian-inference/references/relaxation-kinetics-inference.md) (section 5, `plot_loo_pit`; section 6, `plot_energy`; section 7, the unconstrained-init helper) for the versions above.
