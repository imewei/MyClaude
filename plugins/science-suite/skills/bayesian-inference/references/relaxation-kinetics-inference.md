# Bayesian Inference for Relaxation and Kinetics Parameters

Reference for **bayesian-inference**. Parameters with uncertainty for relaxation curves and kinetic laws: stretched-exponential and multi-mode fits of stress relaxation, DMA/oscillatory moduli, DLS/XPCS `g2`, and structure-kinetics rates. Sampler mechanics are in `numpyro-core-mastery` (NumPyro) and `turing-model-design` (Turing); the diagnostics in `mcmc-diagnostics`; the model classes in `nonlinear-dynamics/references/history-dependent-models.md`; discovering the functional form in `equation-discovery`. Point fits come first (least squares, section 7); this file is about what to do after.

## 1. Observation models

- **Stress relaxation (linear regime, step strain).** `G(t) = G_inf + sum_{i=1..M} g_i exp(-t/tau_i)`, `g_i >= 0`, `tau_i > 0`.
- **Oscillatory moduli.** `G'(w) = G_inf + sum_i g_i (w tau_i)^2/(1 + (w tau_i)^2)`, `G''(w) = sum_i g_i (w tau_i)/(1 + (w tau_i)^2)`.
- **Stretched exponential (KWW).** `phi(t) = exp(-(t/tau)^beta)`, `0 < beta <= 1` (a positive spectrum). `tau` is the 1/e time; mean relaxation time `<tau> = (tau/beta) Gamma(1/beta)`.
- **DLS / XPCS.** Siegert relation `g2(q, t) = 1 + c |f(q, t)|^2` with `f = exp(-(t/tau)^kappa)`, so `g2 - 1 = c exp(-2 (t/tau)^kappa)`. The contrast `c` is a nuisance parameter; `kappa > 1` (compressed) is allowed here but is not a relaxation spectrum. Use the supplied error bars of `g2` and add one inflation factor. Diffusive motion gives `tau ~ q^-2`, ballistic motion `tau ~ q^-1`; a hierarchical model `log tau_q = a - n log q` with partial pooling across `q` gives `n` a posterior.
- **Aging data.** If `tau` depends on waiting time `t_w`, fit windows of `t_w` separately or model `log tau(t_w)` explicitly; a stationary kernel is wrong. Check by comparing windows.
- **Structure kinetics.** `d lambda/dt = k_b (1 - lambda) - k_d |gamma_dot| lambda` integrated with Diffrax or `DifferentialEquations.jl` inside the model. Steady-state data constrain only `k_d/k_b`; include transients (`nonlinear-dynamics/references/history-dependent-models.md`, section 4).

## 2. Priors for positive time constants and weights

- **Work in `log tau`.** Data constrain `tau` only inside the measured window `[t_min, t_max]`: a mode with `tau >> t_max` looks like a constant plus a slope (`exp(-t/tau) ~ 1 - t/tau`) and trades off against the baseline; a mode with `tau << t_min` is a constant. Put the prior on `log tau` inside the window plus about one decade on either side (the sketch in section 7 does this for the fastest mode; the gap prior places later modes above it); avoid heavy-tailed priors on `tau` (HalfCauchy) that let `tau` run to infinity along that ridge.
- **Weights.** `g_i = A * w_i` with total amplitude `A ~ LogNormal` (centre set by the data scale) and fractions `w ~ Dirichlet(a)`. With `a < 1` (starting value 0.5, heuristic) superfluous modes get weights near zero. Include `G_inf` as one more Dirichlet component when the curve is normalised.
- **`beta` in KWW.** A bounded prior such as `Uniform(0.2, 1)`. Do not let `beta -> 0`: `tau` and `beta` then become degenerate.
- **Noise.** Moduli span decades: use a normal likelihood on `log G` (multiplicative error) with `sigma ~ HalfNormal(0.1)` as a starting scale. For `g2` use the measured error bars times an inflation factor.
- **Prior predictive check before sampling** (required by the hub checklist): draw curves from the prior and confirm that they cover the data scale and none look unphysical.

**`tau`-`beta` correlation depends on where `tau` sits in the window.** The grid posterior below (flat prior in `(log tau, beta)`, known noise sd 0.01, 60 log-spaced points on `[0.1, 10]`, KWW data with `beta = 0.6`) gives `corr(log tau, beta) = -0.18` for `tau = 1` and `-0.73` for `tau = 8` (near the window edge). `log <tau>` is strongly anti-correlated with `beta` in both (-0.83, -0.92) because `<tau> = tau Gamma(1/beta)/beta` amplifies `beta`.

```python
import numpy as np
from scipy.special import gamma

t = np.logspace(-1, 1, 60); beta0, sd = 0.6, 0.01
for tau0 in (1.0, 8.0):                                           # tau inside the window, then near its upper edge
    rng = np.random.default_rng(0)
    y = np.exp(-(t / tau0) ** beta0) + sd * rng.standard_normal(t.size)
    LT, BE = np.meshgrid(np.log(tau0) + np.linspace(-0.12, 0.12, 400), beta0 + np.linspace(-0.04, 0.04, 400), indexing="ij")
    ll = -0.5 * ((np.exp(-(t / np.exp(LT)[..., None]) ** BE[..., None]) - y) ** 2).sum(-1) / sd**2
    p = np.exp(ll - ll.max()); p /= p.sum()
    corr = lambda a, b: (p * (a - (p * a).sum()) * (b - (p * b).sum())).sum() / np.sqrt((p * (a - (p * a).sum()) ** 2).sum() * (p * (b - (p * b).sum()) ** 2).sum())
    LM = np.log(np.exp(LT) / BE * gamma(1 / BE))                  # log mean relaxation time
    print("tau = %.0f: corr(log tau, beta) = %.2f, corr(log <tau>, beta) = %.2f" % (tau0, corr(LT, BE), corr(LM, BE)))
```

Consequences: no time is best determined in every window. Report the time the window fixes (a time defined at the window centre, or `tau` when the window brackets it) together with the window, and `<tau>` only with its dependence on the tail model stated (see [relaxation-identifiability](../../parameter-identifiability/references/relaxation-identifiability.md) section 3). A separate test (script below; noise-free two-mode data `G = 0.5 exp(-t/0.3) + 0.5 exp(-t/5)`, true 1/e time 1.57, true `<tau>` = 2.65, 100 log-spaced points, windows to `t_max` = 3, 10, 30, 100) gave a fitted KWW `tau` of 1.44 to 1.62 and `<tau>` of 2.06 to 3.01, depending on the lower window edge (0.01 or 0.1); `<tau>` is the less stable of the two. The residual rms of 0.023 to 0.036 flags the misfit that a posterior predictive check would show.

```python
import numpy as np
from scipy.optimize import least_squares, brentq
from scipy.special import gamma

G = lambda t: 0.5 * np.exp(-t / 0.3) + 0.5 * np.exp(-t / 5.0)      # two modes, G(0) = 1 (deterministic: no noise, no seed needed)
print("true 1/e time %.2f, true <tau> %.2f" % (brentq(lambda t: G(t) - np.exp(-1.0), 0.1, 50.0), 0.5 * 0.3 + 0.5 * 5.0))
for t_min in (0.01, 0.1):                                           # lower window edge
    for tmax in (3.0, 10.0, 30.0, 100.0):
        t = np.logspace(np.log10(t_min), np.log10(tmax), 100)
        r = lambda q: np.exp(-(t / q[0]) ** q[1]) - G(t)
        fits = [least_squares(r, [a, b], bounds=([1e-3, 0.2], [1e3, 1.0])) for a in (0.3, 1.5, 5.0) for b in (0.4, 0.8)]
        f = min(fits, key=lambda f: f.cost); tau, beta = f.x
        print("t_min %.2f tmax %5.0f: tau %.2f beta %.2f <tau> %.2f rms %.3f" % (t_min, tmax, tau, beta, tau / beta * gamma(1 / beta), np.sqrt(2 * f.cost / t.size)))
```

## 3. Mixture of modes: label switching, merging, vanishing weights

- **Label switching.** With exchangeable priors the posterior is invariant under permutation of `(g_i, tau_i)`: `M!` symmetric copies. Chains settle in different copies, so R-hat is large although each chain is fine, and pooled marginals of `tau_i` are mixtures of modes. Do not read per-mode marginals from such a fit.
- **Ordering fixes only relabelling.** Build `log tau` as a start plus a cumulative sum of **positive increments** (`log tau_1 = mu`, `log tau_{i+1} = log tau_i + delta_i`, `delta_i > 0`). This removes the permutation symmetry. It does not fix:
  - **merging modes:** as `delta_i -> 0` only `g_i + g_{i+1}` is identified, which produces a funnel in `delta_i`; a minimum separation (for example a log-normal `delta` with median 1.5 in natural-log units, a factor of about 4.5, as in the sketch below) is a modelling decision, not a cure;
  - **vanishing weights:** if `g_i -> 0`, `tau_i` is unidentified and follows its prior;
  - **weight-time trade-offs** between neighbouring modes.
- **Permutation-invariant summaries** are the honest outputs: the relaxation curve `G(t)` with its posterior band, the total strength `sum g_i`, the strength-weighted mean log relaxation time `sum g_i log tau_i / sum g_i`, and the strength-weighted standard deviation of `log tau` (spectrum width). Compute them per posterior draw.
- **Post-hoc sorting** of draws by `tau` is valid only when modes are well separated relative to their posterior widths; otherwise it manufactures structure.
- **Choosing `M`.** Fit `M = 1, 2, 3, ...`; stop when the extra mode's weight posterior piles at zero or when held-out prediction stops improving (section 4). More than three or four modes generally need data spanning several decades [heuristic].

## 4. Model comparison: stretched exponential versus multi-mode

Candidates: single exponential, KWW, `M`-mode sum (`M = 2, 3`), optionally a fractional (Mittag-Leffler) form.

- **Inside a finite window they are close.** For `exp(-t^0.6)` with 0.5 % noise on two decades, three exponentials sit at the noise floor (see `nonlinear-dynamics/references/history-dependent-models.md`, section 6). Expect no preference; the models differ outside the window. Compare by purpose: extrapolation, physical interpretation of `beta`.
- **Pointwise PSIS-LOO on one correlated decay curve overstates the evidence.** LOO assumes conditionally independent observations. Neighbouring points of one smooth curve share the same misfit, so a left-out point is almost predicted by its neighbours through correlated residuals that the model does not represent; flexible models gain. Check residual autocorrelation first.
- **Compare on held-out curves or protocols.** Fit on some curves (waiting times, temperatures, amplitudes, `q` values), score the log predictive density of the rest: `lpd = log mean_s p(y_heldout | theta_s)` over posterior draws. Leave-one-curve-out or leave-future-out are the defaults; for several curves with independent noise, LOO grouped by curve is acceptable.
- **Pareto-`k` > 0.7** from PSIS means the LOO estimate is unreliable; use K-fold by curve instead.
- **Differences:** `elpd_diff` below about 4, or within about 2 standard errors, is not decisive (heuristic); prefer the simpler model.
- **Marginal likelihoods and Bayes factors** depend strongly on prior widths of `tau` and weights. Use them only with scientifically justified priors.
- **Interpretation.** A good KWW fit does not distinguish a broad spectrum of exponential modes from intrinsically non-exponential relaxation; separating them needs extra information (two-time or dynamic-heterogeneity measures, or several observables).

```python
# illustrative, not run
import arviz as az
idatas = {"kww": az.from_numpyro(mcmc_kww, log_likelihood=True), "M2": az.from_numpyro(mcmc_m2, log_likelihood=True), "M3": az.from_numpyro(mcmc_m3, log_likelihood=True)}
print(az.compare(idatas))     # pointwise; the 0.x argument `ic="loo"` raises in ArviZ 1.x; repeat with held-out curves before believing it
```

## 5. Posterior predictive checks

1. Overlay 50 to 100 posterior predictive curves (noise included) and a 90 % band on the data, on a log-time axis, in log `G` or `g2 - 1`.
2. Residuals against `log t`: structure means misfit; lag-1 autocorrelation of residuals as a test statistic (should be near the value under the noise model).
3. Discrepancy statistics: early-time slope `d ln y/d ln t`, long-time plateau, half-time `t_1/2`, area under the curve; posterior predictive p-values near 0 or 1 flag misfit (heuristic).
4. **Predict an unseen protocol** (another amplitude, temperature after shifting, waiting time, `q`), including the noise and the hierarchical spread.
5. Standard plots: `az.plot_ppc` in ArviZ 0.x; in 1.x `plot_ppc` does not exist and `plot_ppc_dist` is the replacement (`plot_loo_pit` exists in arviz-plots 1.3.2; read in its source, not run). `mcmc-diagnostics` does not cover the PPC plot rename, so check the installed ArviZ.

## 6. Diagnostics (mandatory in this stack)

Use at least 4 chains, dispersed initial values, and report all of the following for every fit.

| Check | Target | Call / where |
|---|---|---|
| R-hat | < 1.01 for every parameter | `az.rhat(idata)`, `az.summary(idata)` |
| Bulk and tail ESS | > 400 each (4 chains, >= 100 per chain) | `az.ess(idata, method="bulk")` and `method="tail"` |
| Divergences | 0, or explained and removed by reparameterising | `idata.sample_stats["diverging"].sum()` |
| BFMI | > 0.3 per chain | `az.bfmi(idata)`; plot with `az.plot_energy(idata)` (the 1.x name; read in the arviz-plots source, not run) |
| Max tree depth hits | rare | NumPyro extra fields |

With label switching or merging modes, compute R-hat and ESS on permutation-invariant quantities (`G(t)` at selected times, the weighted mean `log tau`), not on `tau_i`.

## 7. Least-squares warm start, then NUTS

1. **Least-squares point fit** of a log-parameterised model on a log-time grid with `optimistix.least_squares` and `LevenbergMarquardt` (bounds by reparameterisation, covariance from the Jacobian; code in `jax-optimization-pro/references/relaxation-fits.md`). Multi-modal landscapes are normal for sums of exponentials: start from several log-spaced `tau` guesses and keep the lowest cost.
2. **Read `pcov`** as an identifiability screen: a singular or huge covariance, or two `tau` that merge, means too many modes. Reduce `M` or fix parameters before sampling.
3. **Initialise NUTS** from the least-squares solution (`NUTS(model, init_strategy=init_to_value(values=...), dense_mass=True, target_accept_prob=0.9)`) to skip long warm-up. All chains then share one start, which can hide separated modes: also run a check with the default dispersed initialisation, or give each chain a different least-squares local optimum. `MCMC.run(init_params=...)` takes UNCONSTRAINED values for a model kernel, whereas `init_to_value` takes constrained site values: map each least-squares optimum with `numpyro.infer.util.unconstrain_fn` and stack along a leading chain axis (`unconstrain_fn(model, model_args, model_kwargs, params)`, an experimental NumPyro interface; read in the source, not run).
4. **Do not treat least-squares error bars as the answer.** They are local, symmetric and positive-parameter-blind; use them only to size priors and initial values.
5. **Report** the diagnostics table, posterior predictive checks and permutation-invariant summaries.

```python
# illustrative, not run
import jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
numpyro.enable_x64()                                   # float64; before any array is created

def model(t, log_y=None, M=2):                      # y = G(t)/G(0); fractions sum to 1, last one is G_inf
    lo, hi = jnp.log(t.min()), jnp.log(t.max())
    log_tau1 = numpyro.sample("log_tau1", dist.Uniform(lo - jnp.log(10.0), hi))  # fastest mode: one decade below t_min up to t_max
    gap = numpyro.sample("gap", dist.LogNormal(jnp.log(1.5), 0.5).expand([M - 1])) if M > 1 else jnp.zeros(0)
    log_tau = log_tau1 + jnp.concatenate([jnp.zeros(1), jnp.cumsum(gap)])        # positive increments: ordered taus
    w = numpyro.sample("w", dist.Dirichlet(0.5 * jnp.ones(M + 1)))               # M mode fractions + G_inf
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.1))
    y = w[M] + (w[:M] * jnp.exp(-t[:, None] / jnp.exp(log_tau))).sum(1)
    numpyro.deterministic("mean_log_tau", (w[:M] * log_tau).sum() / w[:M].sum()) # permutation-invariant summary
    numpyro.sample("obs", dist.Normal(jnp.log(y), sigma), obs=log_y)

kernel = NUTS(model, init_strategy=init_to_value(values=fit_values),   # fit_values: dict keyed by site names (log_tau1, gap, w, sigma)
              dense_mass=True, target_accept_prob=0.9)
mcmc = MCMC(kernel, num_warmup=1000, num_samples=2000, num_chains=4)
mcmc.run(jax.random.PRNGKey(0), t, log_y=jnp.log(y_obs), M=2, extra_fields=("energy",))
```

## 8. Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Heavy-tailed prior on `tau` | Chains drift to `tau` far beyond the window; ESS tiny | Prior on `log tau` bounded near the window |
| Exchangeable modes, no ordering | R-hat large, bimodal marginals | Ordered increments; permutation-invariant summaries |
| Ordering assumed to solve identifiability | Funnels at merging modes, prior-driven `tau_i` at zero weight | Fewer modes; shrinkage prior on weights; held-out comparison |
| LOO on one curve | Flexible model preferred | Compare on held-out curves or protocols |
| Reporting `<tau>` as the timescale | Depends on the tail model | Report the 1/e time; state tail assumptions |
| Stationary kernel on aging data | `tau` drifts between windows | Model `t_w` dependence |
| Single shared start | Misses separated modes | Dispersed starts or several least-squares optima |
| Least-squares `pcov` as uncertainty | Symmetric, local error bars | Posterior from NUTS |

See also: [relaxation-spectrum-inference](../../relaxation-spectrum-inference/SKILL.md) (relaxation spectra, mode count and kinetic rates, and what to report); [parameter-identifiability](../../parameter-identifiability/SKILL.md) (profile likelihood and Fisher information: whether the data determine the parameters).
