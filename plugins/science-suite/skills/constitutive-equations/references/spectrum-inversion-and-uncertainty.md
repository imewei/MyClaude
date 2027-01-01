# Spectrum Inversion and Uncertainty on Relaxation Times

## 1. Forward model

Relaxation spectrum H(τ) ≥ 0 per unit ln τ (Ferry convention), equilibrium modulus G_e (zero for a liquid):

```text
G(t)   = G_e + ∫ H(τ) e^(−t/τ) d ln τ
G'(ω)  = G_e + ∫ H(τ) ω²τ²/(1 + ω²τ²) d ln τ
G''(ω) =       ∫ H(τ) ωτ/(1 + ω²τ²)  d ln τ
```

Discrete (Prony) form: `H = Σ gᵢ δ(ln τ − ln τᵢ)`, so `G'(ω) = G_e + Σ gᵢ ω²τᵢ²/(1+ω²τᵢ²)` and `G''(ω) = Σ gᵢ ωτᵢ/(1+ω²τᵢ²)`.

Retardation spectrum L(τ): `J(t) = J_g + ∫ L(τ)(1 − e^(−t/τ)) d ln τ + t/η₀`. Same structure, same problems.

Moments, for a liquid: `η₀ = ∫ H τ d ln τ`, `J_e⁰ = ∫ H τ² d ln τ / η₀²`, weight-averaged time `∫ H τ² d ln τ / ∫ H τ d ln τ`.

First-order reading: if H is slowly varying on the ln τ axis, `G''(ω) ≈ (π/2) H(1/ω)`; this is exact for constant H because `∫ ωτ/(1+ω²τ²) d ln τ = π/2`. Use it to judge by eye where G'' constrains H, not to invert.

## 2. Why the inversion is ill-posed

- The kernels are smooth, so features of H narrower than about a decade (at percent-level noise) change G' and G'' less than the noise. A solution with spurious structure fits as well as a smooth one.
- Data over ω ∈ [ω_min, ω_max] constrain H only for τ roughly in [1/ω_max, 1/ω_min]. A mode far outside the window is invisible except through its tail: a mode with τ ≫ 1/ω_min acts as a constant G' (a plateau, i.e. G_e), one with τ ≪ 1/ω_max as a purely viscous term (G'' ∝ ω).
- Prony fits with free `(gᵢ, τᵢ)` form a sum-of-exponentials problem with a nearly singular Jacobian; different mode sets reproduce the data within noise.
- Therefore single `τᵢ` have no meaning unless independently motivated. Functionals of H do.

## 3. Method: fixed log grid, non-negative, smoothed

1. Choose a log grid of τ (2-3 points per decade), extending about one decade beyond the data window on each side so that edge effects do not leak into the window.
2. Build the kernel `K` (G' rows over G'' rows). Weight each row by 1/data (relative error), or by the measured standard error.
3. Solve `min_{g ≥ 0} ‖W(K g − d)‖² + λ² ‖D₂ g‖²` with `D₂` the second-difference operator. With `scipy.optimize.nnls` stack the penalty rows under the data rows.
4. Choose λ so the residual rms equals the noise (discrepancy principle), or at the corner of the L-curve, or by marginal likelihood (Bayesian version below). Too large λ over-smooths and biases the moments; too small λ fits noise. Scan λ and watch η₀ and J_e⁰ move.
5. Fit G' and G'' together. Fitting only G'' discards the information in G' that fixes G_e.

## 4. Checked example (numpy and scipy only; run with `python3 -I`)

Synthetic spectrum: log-normal (width 0.8 in ln τ, centered at τ = 1) plus one slow mode at τ = 20, 40 frequencies over four decades, 3 % multiplicative noise.

```python
import numpy as np
from scipy.optimize import nnls, least_squares

rng = np.random.default_rng(1)
w = np.logspace(-2, 2, 40)                                        # rad/s: 4 decades

def kernel(w, tau):                                               # G' rows stacked on G'' rows, per unit g_i
    x = np.outer(w, tau)
    return np.vstack([x**2 / (1 + x**2), x / (1 + x**2)])

tt = np.exp(np.linspace(np.log(1e-4), np.log(1e4), 400))
g_true = 1e3 * np.exp(-np.log(tt) ** 2 / (2 * 0.8**2)) * np.log(tt[1] / tt[0])
tt, g_true = np.append(tt, 20.0), np.append(g_true, 150.0)
d = kernel(w, tt) @ g_true * np.exp(rng.normal(0, 0.03, 2 * w.size))
eta0_true = np.sum(g_true * tt)

def fit_grid(per_dec, lam, offset=0.0, data=d):                   # fixed log grid, g_i >= 0, smoothing lam
    tau = 10 ** (np.arange(-3, 3, 1 / per_dec) + offset)
    A, b = kernel(w, tau) / data[:, None], np.ones(data.size)    # relative-error weights
    D = np.diff(np.eye(tau.size), 2, axis=0) * lam                # 2nd-difference penalty
    g, _ = nnls(np.vstack([A, D]), np.concatenate([b, np.zeros(len(D))]))
    return tau, g, np.sqrt(np.mean(((kernel(w, tau) @ g - data) / data) ** 2))

for pd, off in [(2, 0), (3, 0), (3, .17), (6, 0)]:
    tau, g, rms = fit_grid(pd, 5e-4, off)
    eta0 = np.sum(g * tau)
    print(f"grid {pd}/dec off {off:.2f}: rms {rms:.4f}  eta0 {eta0:.0f} (true {eta0_true:.0f})  Je0 {np.sum(g*tau**2)/eta0**2:.4f}")

def model(p):                                                     # free-tau, K modes, log parameters
    K = p.size // 2
    return kernel(w, np.exp(p[K:])) @ np.exp(p[:K])
K, fits = 5, []
for s in range(12):
    r = np.random.default_rng(10 + s)
    p0 = np.concatenate([np.log(r.uniform(50, 400, K)), np.log(10 ** r.uniform(-2, 2, K))])
    sol = least_squares(lambda p: (model(p) - d) / d, p0)
    fits.append((np.sqrt(np.mean(sol.fun**2)), np.sort(np.exp(sol.x[K:]))))
seen = set()
for rms, taus in sorted(fits, key=lambda f: f[0]):
    key = tuple(np.round(np.log10(np.minimum(taus, 1e4)), 1))      # tau > 1e4 s is outside the data window
    if key not in seen and len(seen) < 3:
        seen.add(key); print(f"free {K}-mode: rms {rms:.4f}  tau_i", np.array2string(taus, precision=2))

tau, g, _ = fit_grid(3, 5e-4)
fit_d = kernel(w, tau) @ g; res = (d - fit_d) / fit_d              # residual bootstrap on the fixed-grid fit
E, J = [], []
for _ in range(200):
    _, gb, _ = fit_grid(3, 5e-4, data=fit_d * (1 + rng.choice(res, res.size)))
    e = np.sum(gb * tau); E.append(e); J.append(np.sum(gb * tau**2) / e**2)
print("eta0 median [5,95]%", np.round(np.percentile(E, [50, 5, 95])), " Je0", np.round(np.percentile(J, [50, 5, 95]), 4))
```

Penalty: λ = 5·10⁻⁴ was chosen by the discrepancy principle (rms of the relative residual ≈ the 0.03 noise; λ = 10⁻⁴ gives rms 0.025, i.e. slight over-fitting; λ = 10⁻³ gives 0.042). Output of that run:

```text
grid 2/dec off 0.00: rms 0.0484  eta0 5782 (true 5762)  Je0 0.0023
grid 3/dec off 0.00: rms 0.0290  eta0 5766 (true 5762)  Je0 0.0021
grid 3/dec off 0.17: rms 0.0323  eta0 5772 (true 5762)  Je0 0.0022
grid 6/dec off 0.00: rms 0.0251  eta0 5762 (true 5762)  Je0 0.0021
free 5-mode: rms 0.0245  tau_i [2.69e-01 9.14e-01 2.76e+00 1.88e+01 2.29e+09]
free 5-mode: rms 0.0249  tau_i [ 0.1   0.28  0.96  2.99 19.51]
free 5-mode: rms 0.0249  tau_i [ 0.27  0.27  0.95  2.97 19.5 ]
eta0 median [5,95]% [5787. 5743. 5827.]  Je0 [0.0022 0.0021 0.0023]
```

Reading it:
- The free-τ fits all reach rms 0.0245-0.0249, below the 0.03 noise, yet the mode times differ completely; one 5-mode solution places a mode at 10⁹ s to mimic a plateau the truth does not have. That is the non-uniqueness. (The fixed-grid fits are penalised, so their rms sits closer to 0.03; the 2/decade grid is too coarse to reach it.)
- η₀ is reproduced to 0.1-0.4 % across grids at this penalty. J_e⁰ is the fragile functional: with the weaker penalty λ = 10⁻⁴ the 6/decade grid gave J_e⁰ = 0.0050 (η₀ = 5892) against 0.0021 here, because J_e⁰ is set by the slow tail that the data barely constrain.
- The bootstrap interval (η₀ 5743-5827, J_e⁰ 0.0021-0.0023) covers noise only and is narrower than the penalty-to-penalty change in J_e⁰. Grid and penalty belong in the reported uncertainty: repeat the fit over several and report the spread.

## 5. Free-τ least-squares route and its limit

Write the residual vector in `jax.numpy` and solve with `optimistix.least_squares`; get `pcov = (JᵀJ)⁻¹` from `jax.jacfwd` at the solution (recipe in `science-suite:jax-optimization-pro`, `references/relaxation-fits.md`). For a free-τ Prony fit stack G' and G'' into one real vector, parametrise `log gᵢ`, `log τᵢ`, and fit log-moduli so residuals are relative. Then:

- Singular values of the Jacobian at the optimum: if they decay over many decades the fit is sloppy; `pcov` then reports small errors along stiff directions and huge or meaningless ones along the rest. Do not quote `±` on individual τ.
- A mode whose `log τᵢ` leaves the data window, or two modes that merge, shows the mode count is too high; drop a mode and refit.
- Intervals on functionals: draw parameters from `N(popt, pcov)` only when `pcov` is trustworthy; otherwise bootstrap (above) or sample.

## 6. Bayesian version (NumPyro)

A fixed grid with a random-walk prior on `log g` gives a posterior band on H(τ); the band widens outside the data window, which is the correct statement of what the data say. Multiplicative noise matches the 3 % noise model above.

```python
# illustrative, not run
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

numpyro.enable_x64()                              # float64; call before any array is created

def spectrum_model(K, tau, y_obs=None):          # K: (2*len(w), len(tau)) kernel as above; y_obs: [G', G'']
    n = tau.size
    log0 = numpyro.sample("log0", dist.Normal(6.0, 3.0))
    s = numpyro.sample("s", dist.HalfNormal(0.5))                    # roughness of log g along ln tau
    steps = numpyro.sample("steps", dist.Normal(jnp.zeros(n - 1), 1.0))   # non-centred random walk
    log_g = log0 + jnp.concatenate([jnp.zeros(1), jnp.cumsum(s * steps)])
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.1))            # relative noise
    numpyro.deterministic("eta0", jnp.sum(jnp.exp(log_g) * tau))
    numpyro.sample("y", dist.LogNormal(jnp.log(K @ jnp.exp(log_g)), sigma), obs=y_obs)

mcmc = MCMC(NUTS(spectrum_model), num_warmup=1000, num_samples=1000, num_chains=4)
mcmc.run(jax.random.PRNGKey(0), K, tau, y_obs=d, extra_fields=("energy",))
# ArviZ: az.from_numpyro(mcmc); report R-hat, ESS (bulk and tail), BFMI, divergences; plot band of exp(log_g) vs tau.
```

Free-mode variant: `log τ_k = log τ_1 + cumsum(positive increments)` enforces ordering and prevents label switching; expect multimodal posteriors when K exceeds what the data can identify (a symptom, not a sampler bug). Choose K by predictive score (ArviZ LOO or WAIC), not by in-sample fit.

## 7. What to report

- The grid, the penalty and how λ was chosen; residual rms against the noise estimate.
- Intervals on η₀ (or the plateau modulus), ⟨τ⟩ or the loss-peak position, G(t) on a time grid, J_e⁰ with a warning when its interval is wide.
- The τ window the data constrain; any statement outside it is extrapolation.
- Sensitivity: the same functional from a second grid and a second regulariser.
- Never: "τ₃ = 18.8 ± 0.4 s" from a free Prony fit without the identifiability checks of §5.

See also: [relaxation-spectrum-inference](../../relaxation-spectrum-inference/SKILL.md) (relaxation spectra, mode count and kinetic rates, and what to report); [memory-variable-dynamics](../../memory-variable-dynamics/SKILL.md) (memory models as first-order ODEs, Kovacs and stiffness checks, identifying protocols).
