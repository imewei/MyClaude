# Weighted relaxation fits: g₂, stretched and compressed exponentials, Γ(q)

Fitting g₂(q,τ) = b + β exp[−2(Γτ)^α] with honest uncertainty. Model conventions, stationarity checks and the Γ(q) table: [correlation-experimental-data](../../correlation-experimental-data/references/xpcs-analysis.md). Error bars for g₂: [correlation-computational-methods](../../correlation-computational-methods/references/xpcs-correlators.md). Poisson counting data and Bayesian fits: [data-analysis](../../data-analysis/references/uncertainty-and-bayesian-fits.md).

The numerical block below ran with scipy (same model, weights and covariance logic as NLSQ's `fit`). The NLSQ and NumPyro blocks are marked illustrative: NLSQ, JAX and NumPyro were not installed when this was written. The `fit` signature was read from the NLSQ source: `fit(f, xdata, ydata, p0, sigma, absolute_sigma, check_finite, bounds, method, workflow, ...)` with `f(x, *params)`.

## Contents
- Rules
- Worked example (scipy, run)
- The same fit in NLSQ (illustrative)
- Global fit across q
- Hand-off to NUTS (illustrative)
- When pcov is not enough

## Rules

1. Pass empirical error bars as `sigma` with `absolute_sigma=True`, so `pcov` is the covariance in parameter units. With `absolute_sigma=False` the covariance is rescaled by the reduced χ², 2·cost/(n − p) (scipy semantics, read in NLSQ 0.8.2 `core/covariance.py`); use that only when the error bars are known up to a common factor.
2. Reduced χ² near 1 with correct σ means a good model; far above 1 means model misfit, underestimated σ, or correlated residuals; far below 1 means overestimated σ. Look at residuals against τ before trusting any number.
3. Fit ln Γ, not Γ: it removes the positivity bound, equalizes scales across q, and makes the relative error σ(ln Γ) = σ_Γ/Γ directly usable in the log-log fit of Γ(q).
4. Use τ > 0 only. The gradient of (Γτ)^α with respect to α is singular at τ = 0; with `jnp` it typically returns NaN at exactly zero.
5. Bound α (for example 0.2 to 3) and β (0 to 1); a parameter pinned at a bound has no meaningful covariance.
6. β, ln Γ and α are correlated, α with ln Γ strongly (see below). Report the correlation matrix, not only the diagonal. If |ρ| is near 1, constrain β from a static reference or the short-τ plateau.
7. Neighboring lags in a multi-tau curve share data, so their errors are correlated and `pcov` is optimistic; say so, or fit with a coarser lag set.
8. The covariance is a local linearization. Near bounds, with strongly curved likelihoods or with few points, use profile likelihood or the posterior.
9. Derived quantities (⟨τ⟩, Γ₀, exponent n) need the full covariance: delta method σ² = ∇fᵀ C ∇f.
10. Robust losses (`soft_l1`, `huber`, `cauchy`) down-weight outliers; they do not repair a misfit model, and they change what the covariance means. Mask known artifacts (hot pixels, spikes) before fitting.

## Worked example (scipy, run)

Synthetic g₂ at 8 q-bins with β = 0.25, α = 1.4 (compressed), Γ = 60 q (n = 1), empirical σ growing at long lags.

```python
import numpy as np
from scipy.optimize import curve_fit, least_squares
from scipy.special import gamma as gamma_fn

rng = np.random.default_rng(7)

def g2_model(tau, beta, ln_gamma, alpha, b=1.0):
    """g2 = b + beta * exp(-2 (Gamma tau)^alpha); parameters (beta, ln Gamma, alpha); tau > 0."""
    return b + beta * np.exp(-2.0 * (np.exp(ln_gamma) * tau) ** alpha)

# synthetic data: 8 q-bins, Gamma(q) = G0 q^n with n = 1 and a compressed exponent alpha = 1.4
q = np.linspace(0.004, 0.02, 8)                       # 1/Angstrom
G0, n_true, beta_true, alpha_true = 60.0, 1.0, 0.25, 1.4
tau = np.geomspace(1e-3, 3.0, 45)                     # s, lags > 0 only
fits = []
for qj in q:
    gam = G0 * qj**n_true
    sig = 0.003 * np.sqrt(1 + (tau / 0.5) ** 2)       # empirical error bars (grow at long lags)
    y = g2_model(tau, beta_true, np.log(gam), alpha_true) + rng.normal(0, sig)
    p, C = curve_fit(g2_model, tau, y, p0=[0.2, np.log(gam * 1.5), 1.0], sigma=sig, absolute_sigma=True,
                     bounds=([0, -10, 0.2], [1, 10, 3.0]))
    chi2r = np.sum(((y - g2_model(tau, *p)) / sig) ** 2) / (tau.size - 3)
    fits.append((p, C, chi2r))

# correlation matrix of (beta, ln Gamma, alpha) for one q-bin: strong correlations are the rule
C0 = fits[3][1]
corr = C0 / np.sqrt(np.outer(np.diag(C0), np.diag(C0)))
print("corr(beta, lnG, alpha) =", np.round([corr[0, 1], corr[0, 2], corr[1, 2]], 2), " chi2_red =", round(fits[3][2], 2))

# mean relaxation time <tau> = gamma(1/alpha)/(alpha Gamma) with delta-method error (numerical gradient)
def mean_tau(p):
    return gamma_fn(1 / p[2]) / (p[2] * np.exp(p[1]))
p, C, _ = fits[3]
grad = np.array([(mean_tau(p + e) - mean_tau(p - e)) / (2 * 1e-6) for e in 1e-6 * np.eye(3)])
print("<tau> = %.4f +- %.4f s" % (mean_tau(p), np.sqrt(grad @ C @ grad)))

# Gamma(q) = G0 q^n in log-log, sigma(ln Gamma) taken directly from the fit covariance
lnG = np.array([f[0][1] for f in fits]); s_lnG = np.array([np.sqrt(f[1][1, 1]) for f in fits])
A = np.column_stack([np.log(q), np.ones_like(q)])
Cn = np.linalg.inv(A.T @ (A / s_lnG[:, None] ** 2))
n_fit, lnG0 = Cn @ (A.T @ (lnG / s_lnG**2))
chi2_n = np.sum(((lnG - A @ [n_fit, lnG0]) / s_lnG) ** 2) / (q.size - 2)
print("n = %.3f +- %.3f (true %.1f), chi2_red = %.2f" % (n_fit, np.sqrt(Cn[0, 0]), n_true, chi2_n))
assert abs(n_fit - n_true) < 4 * np.sqrt(Cn[0, 0])
alphas = np.array([f[0][2] for f in fits]); s_a = np.array([np.sqrt(f[1][2, 2]) for f in fits])
print("alpha per q-bin:", np.round(alphas, 2), " weighted mean %.3f (true %.1f)" % (np.sum(alphas / s_a**2) / np.sum(1 / s_a**2), alpha_true))

# global fit: shared beta and alpha, Gamma(q) = exp(lnG0) q^n, one residual vector for all q-bins
rng2 = np.random.default_rng(8)
sig = 0.003 * np.sqrt(1 + (tau / 0.5) ** 2)
data = np.array([g2_model(tau, beta_true, np.log(G0 * qj**n_true), alpha_true) + rng2.normal(0, sig) for qj in q])

def resid(theta):
    beta, lnG0, n, alpha = theta
    ln_gamma = lnG0 + n * np.log(q)[:, None]                       # (n_q, 1)
    return ((data - (1.0 + beta * np.exp(-2.0 * (np.exp(ln_gamma) * tau) ** alpha))) / sig).ravel()

res = least_squares(resid, x0=[0.2, np.log(40.0), 1.2, 1.0], bounds=([0, -5, 0, 0.2], [1, 10, 4, 3]))
cov = np.linalg.inv(res.jac.T @ res.jac)                           # absolute sigma: no chi2_red rescaling
err = np.sqrt(np.diag(cov))
chi2r = 2 * res.cost / (res.fun.size - 4)
print("global: beta %.3f+-%.4f  n %.3f+-%.3f  alpha %.3f+-%.3f  chi2_red %.2f" %
      (res.x[0], err[0], res.x[2], err[2], res.x[3], err[3], chi2r))
assert abs(res.x[2] - n_true) < 4 * err[2] and abs(res.x[3] - alpha_true) < 4 * err[3]
```

Output of the run: for the fourth q-bin, corr(β, ln Γ) = −0.24, corr(β, α) = −0.47, corr(ln Γ, α) = +0.86; ⟨τ⟩ = 1.379 ± 0.048 s; the log-log fit gave n = 1.004 ± 0.029 (true 1); per-bin α values 1.35 to 1.44 (weighted mean 1.402); the global fit gave n = 0.997 ± 0.013 and α = 1.428 ± 0.014. The strong ln Γ–α correlation is why α and Γ from a single curve cannot be read independently. In this run ⟨τ⟩ is not better determined than 1/Γ (bin 4: sd ln⟨τ⟩ 0.035 against sd ln Γ 0.031, because corr(ln Γ, α) = +0.86). Which time the data fix depends on the lag window ([parameter-identifiability](../../parameter-identifiability/SKILL.md)), so compare samples on the same window and state which time is reported.

## The same fit in NLSQ (illustrative)

```python
# illustrative, not run
import jax.numpy as jnp
from nlsq import fit

def g2_jax(tau, beta, ln_gamma, alpha):                # f(x, *params), jax.numpy only
    return 1.0 + beta * jnp.exp(-2.0 * (jnp.exp(ln_gamma) * tau) ** alpha)

popt, pcov = fit(
    g2_jax, tau, g2, p0=[0.2, jnp.log(gamma_guess), 1.0],
    sigma=sig, absolute_sigma=True,
    bounds=([0.0, -10.0, 0.2], [1.0, 10.0, 3.0]),
    workflow="auto",
)
```

`workflow="auto"` is enough for a curve of tens of points; the large-data workflows matter when many q-bins, frames or pixels are fit together. Loop over q-bins with `fit`: it runs host-side Python (array conversions, warnings, branching), so it does not trace under `jax.vmap` or `jax.jit` (read in NLSQ 0.8.2, `core/minpack.py`). For a vmapped batch of curves use a pure-JAX solver such as `optimistix.least_squares` inside `jax.jit`.

## Global fit across q

A shared exponent α, shared β and Γ(q) = Γ₀ q^n constrain the fit more than independent bins and give the covariance of n directly (the `least_squares` block above). Share β only when the frame exposure is short compared with every 1/Γ(q); otherwise β_eff varies with q (see the xpcs-analysis reference). For a JAX version, `optimistix.least_squares` accepts the same residual function (documented in the parent skill).

## Hand-off to NUTS (illustrative)

The NLSQ estimate centers the prior and the starting point; NUTS then gives the posterior, including the ln Γ–α banana that `pcov` cannot show.

```python
# illustrative, not run
import jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
import arviz as az

def model(tau, sig, g2=None, ln_g_hat=0.0):
    beta = numpyro.sample("beta", dist.Uniform(0.0, 1.0))
    ln_gamma = numpyro.sample("ln_gamma", dist.Normal(ln_g_hat, 1.0))   # centred on the NLSQ estimate
    alpha = numpyro.sample("alpha", dist.Uniform(0.2, 3.0))
    mu = 1.0 + beta * jnp.exp(-2.0 * (jnp.exp(ln_gamma) * tau) ** alpha)
    numpyro.sample("g2", dist.Normal(mu, sig), obs=g2)

mcmc = MCMC(NUTS(model), num_warmup=1000, num_samples=2000, num_chains=4)
mcmc.run(jax.random.PRNGKey(0), tau, sig, g2=g2, ln_g_hat=popt[1])
idata = az.from_numpyro(mcmc)
print(az.summary(idata))        # r_hat and effective sample size; also check az.bfmi(idata) (summary and bfmi exist in ArviZ 0.x and 1.3; the summary column names are the 0.x ones, check them on 1.x)
```

Report r̂ ≤ 1.01, bulk and tail effective sample size in the hundreds or more, no divergences, and BFMI above about 0.3 (common thresholds, heuristic). Check the posterior predictive of g₂ against the data.

## When pcov is not enough

- Correlated or non-Gaussian errors (multi-tau, shared frames): use a block bootstrap over time segments and refit, and compare the spread with `pcov`.
- Counts rather than g₂: fit the counts with a Poisson likelihood; see data-analysis.
- Non-stationary data: do not fit the time-averaged g₂ with one α; fit age-resolved curves ([xpcs-analysis.md](../../correlation-experimental-data/references/xpcs-analysis.md)).
- Model comparison (α fixed to 1 against free α): ΔBIC or an F-test on χ² from correct σ; a free α that reaches 1 within its error bar needs no extra explanation.

See also: [relaxation-spectrum-inference](../../relaxation-spectrum-inference/SKILL.md) (relaxation spectra, mode count and kinetic rates, and what to report).
