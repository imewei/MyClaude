# Aging and two-time analysis: tested examples

Companion to `../SKILL.md`. Two numpy/scipy examples (run with the seeds shown) and a NumPyro sketch (not run).

## 1. Renewal aging against the arcsine law

A renewal process with Pareto waiting times `ψ(τ) = x τ^(−1−x)`, τ ≥ 1, x = 1/2 has infinite mean waiting time. The probability Π that no renewal occurs in `(t_w, t_w + t]` approaches a function of `t/t_w` only (Dynkin–Lamperti law); for x = 1/2 it is `(2/π) arcsin√(t_w/(t_w+t))`. The minimum waiting time 1 gives finite-`t_w` corrections that shrink as `t_w` grows. This is the simplest model of simple aging (μ = 1) and the null case for the trap model.

```python
import numpy as np

rng = np.random.default_rng(3)
x, R, K = 0.5, 4000, 1500
waits = (1 - rng.random((R, K))) ** (-1 / x)            # psi(tau) = x tau^(-1-x), tau >= 1
events = np.cumsum(waits, axis=1)

def persistence(tw, t):
    idx = (events > tw).argmax(axis=1)                   # first renewal after tw
    nxt = events[np.arange(R), idx]
    assert (events[:, -1] > tw + t).all()                # enough events generated
    return np.mean(nxt > tw + t)

for tw in (1e2, 1e3, 1e4):
    ratios = (0.1, 1.0, 10.0)
    row = [persistence(tw, r * tw) for r in ratios]
    th = [2 / np.pi * np.arcsin(np.sqrt(1 / (1 + r))) for r in ratios]
    print(f"tw={tw:g}: Pi(t/tw=0.1,1,10) =", np.round(row, 3), " arcsine law:", np.round(th, 3))
    if tw >= 1e4:
        assert np.max(np.abs(np.array(row) - th)) < 0.02
```

Observed: at `t_w = 10²` the deviation from the law is up to 0.03; at `10⁴` it is below 0.01. The collapse onto one curve in `t/t_w` is the signature of simple aging.

## 2. Extracting τ(t_w) and μ from a two-time map

Synthetic map: `c₂ = 1 + c₀ exp[−2(t/τ(t̄))^β]` with `τ(t̄) = τ₀ (t̄/t₀)^μ`, μ = 0.8, β = 1.5 (compressed), additive Gaussian noise. For each age `t_w`, average the pair ages `t̄` inside `t_w(1 ± half)`, fit per window, then fit `ln τ` against `ln t_w` with weights from the per-window fit errors. The window half-width shows the age-averaging bias.

```python
import numpy as np
from scipy.optimize import curve_fit

rng = np.random.default_rng(2)
mu_true, beta_true, tau0, t0, c0, sig = 0.8, 1.5, 20.0, 100.0, 0.2, 0.02
tau_of = lambda tbar: tau0 * (tbar / t0) ** mu_true
lags = np.arange(1, 301.0)

def g2_window(tw, half):                                  # average c2 over ages in tw*(1 +/- half)
    tb = np.arange(int(tw * (1 - half)), int(tw * (1 + half)) + 1.0)
    c2 = 1 + c0 * np.exp(-2 * (lags[None, :] / tau_of(tb[:, None])) ** beta_true)
    return (c2 + sig * rng.standard_normal(c2.shape)).mean(0), sig / np.sqrt(tb.size)

model = lambda t, a, tau, beta: 1 + a * np.exp(-2 * (t / tau) ** beta)

def fit_ages(half, tws=(100, 200, 400, 800)):
    out = []
    for tw in tws:
        y, s = g2_window(tw, half)
        p, C = curve_fit(model, lags, y, p0=[0.15, 20, 1.0], sigma=np.full(lags.size, s),
                         absolute_sigma=True, bounds=([0, 1, 0.3], [1, 1e3, 3]))
        out.append((tw, p[1], np.sqrt(C[1, 1]), p[2]))
    return np.array(out)

for half in (0.1, 0.5):
    r = fit_ages(half)
    w = (r[:, 1] / r[:, 2]) ** 2                          # weights = 1/var(ln tau)
    X = np.column_stack([np.ones(len(r)), np.log(r[:, 0])])
    cov = np.linalg.inv(X.T @ (w[:, None] * X)); b = cov @ X.T @ (w * np.log(r[:, 1]))
    print(f"window +/-{half:.0%}: mu = {b[1]:.3f} +/- {np.sqrt(cov[1, 1]):.3f} (true {mu_true}); "
          f"beta fits {r[:, 3].round(2)}")
    assert abs(b[1] - mu_true) < 4 * np.sqrt(cov[1, 1])
```

Observed: ±10 % windows give μ = 0.795 ± 0.004 and β ≈ 1.5; ±50 % windows give μ = 0.799 ± 0.002 but β ≈ 1.36. The shape parameter is biased by averaging across ages while τ(t_w) and μ barely move. The quoted μ uncertainty is the statistical error of the second stage only; it excludes model misspecification and the τ–β covariance. Real XPCS noise is correlated across lags and depends on speckle statistics, so the per-point noise model here is a simplification.

## 3. Hierarchical sketch (NumPyro, ArviZ)

Fit the per-window `ln τ` values with shared μ and an excess-scatter term. A joint fit of all `g₂` curves with shared μ is better because it keeps the τ–β covariance.

```python
# illustrative, not run
import jax, jax.numpy as jnp
import numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
numpyro.enable_x64()                                   # float64; before any array is created

def aging_model(tw, tau_hat, tau_se):
    ln_tau_ref = numpyro.sample("ln_tau_ref", dist.Normal(3.0, 3.0))
    mu = numpyro.sample("mu", dist.Normal(1.0, 1.0))
    extra = numpyro.sample("extra", dist.HalfNormal(0.1))        # scatter beyond fit errors
    ln_tau = ln_tau_ref + mu * jnp.log(tw / tw[0])
    numpyro.sample("obs", dist.Normal(ln_tau, jnp.sqrt((tau_se / tau_hat) ** 2 + extra ** 2)),
                   obs=jnp.log(tau_hat))

mcmc = MCMC(NUTS(aging_model), num_warmup=1000, num_samples=1000, num_chains=4)
mcmc.run(jax.random.PRNGKey(0), tw, tau_hat, tau_se, extra_fields=("energy",))
# then ArviZ: R-hat, ESS, BFMI, divergences
```

## 4. Protocols that set or read the age

| Protocol | What it sets or reads | Control |
|---|---|---|
| Pre-shear then rest | sets `t_w = 0` at cessation | log shear rate and duration |
| Quench to T, hold | sets age by waiting | thermal equilibration time of the cell |
| Age series (several `t_w` before one probe) | reads τ(t_w), μ | same probe at every age |
| Step-up/step-down in T (Kovacs) | reads memory beyond the age | see `science-suite:physical-learning-systems` |
| Large-amplitude strain pulse | rejuvenates | check recovery by repeating the age series |
