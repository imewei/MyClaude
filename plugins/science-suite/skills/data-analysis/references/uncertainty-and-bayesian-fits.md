# Honest uncertainty for scattering and relaxation data

Counting statistics through a reduction, fitting counts, covariance of fitted parameters, and Bayesian fits with NumPyro and ArviZ. Reduction itself: [correlation-experimental-data](../../correlation-experimental-data/references/saxs-waxs-gisaxs-reduction.md). Relaxation (g₂) fits: [relaxation-fits](../../jax-optimization-pro/references/relaxation-fits.md).

The Poisson block below ran (numpy, scipy, seeded). The NumPyro block is illustrative: JAX, NumPyro and ArviZ were not installed when this was written.

## Contents
- Propagation rules through a reduction
- Fitting counts: why σ = √N is biased
- Covariance and derived quantities
- Overall-scale and other systematic terms
- Bayesian fit (NumPyro, ArviZ)
- Reporting checklist

## Propagation rules through a reduction

| Step | Rule |
|------|------|
| Raw photon counts N in a pixel | Poisson: variance = mean; the observed N is an estimate, not the variance |
| Sum over pixels or frames | counts add, variances add; the sum is again Poisson |
| Ratio of sums Σ N_i / Σ c_i (known corrections c_i) | variance ΣN_i/(Σc_i)², exact at any count rate |
| Division by a monitor M | relative variances add: (σ_I/I)² = (σ_N/N)² + (σ_M/M)² |
| Subtraction (background, solvent) | variances add; scale factors multiply σ by the same factor |
| Transmission, thickness, absolute-scale constant | common to all q: an overall-scale uncertainty, not independent per-point error |
| Interpolation, pixel splitting, smoothing | correlates neighbours: the covariance matrix is no longer diagonal |
| Integrating detector (gain g ≠ 1, read noise) | variance = g·counts + read noise; calibrate from repeated identical frames |

Zero or single counts: σ = √N = 0 gives infinite weight. Use the Poisson likelihood below, merge bins until counts are about 20 or more, or use iteratively reweighted least squares with weights 1/λ from the previous iteration.

## Fitting counts: why σ = √N is biased

Weighting a least-squares fit with σ² = N (Neyman χ²) down-weights points that fluctuated high and up-weights those that fluctuated low, so low-count regions (the tail, the background) pull the fit systematically low. Maximizing the Poisson likelihood reduces this bias (it is asymptotically unbiased; at low counts a residual bias remains, as the run below shows for the background). So does iteratively reweighted least squares with weights 1/λ frozen from the previous iteration, which converges to the Poisson ML estimate. Minimizing the Pearson χ² Σ(N − λ)²/λ directly, with λ inside the weight, is biased high by about half a count per bin (for constant λ, λ̂² = ⟨N²⟩ = λ² + λ, so λ̂ ≈ λ + ½). The covariance comes from the Fisher information, I_jk = Σ_i (∂λ_i/∂θ_j)(∂λ_i/∂θ_k)/λ_i, and the estimator covariance is I⁻¹ (asymptotic).

```python
import numpy as np
from scipy.optimize import curve_fit, minimize

def lorentz(q, A, xi, bg):
    return A / (1 + (q * xi) ** 2) + bg

def fit_poisson(q, N, p0, bounds):
    """Poisson maximum likelihood; covariance from the Fisher information sum_i (dlam/dp_j)(dlam/dp_k)/lam."""
    nll = lambda p: np.sum(lorentz(q, *p) - N * np.log(lorentz(q, *p)))
    p = minimize(nll, p0, bounds=bounds, method="L-BFGS-B").x
    lam, h = lorentz(q, *p), 1e-6
    J = np.column_stack([(lorentz(q, *(p + h * e)) - lorentz(q, *(p - h * e))) / (2 * h) for e in np.eye(3)])
    return p, np.linalg.inv(J.T @ (J / lam[:, None]))

rng = np.random.default_rng(3)
q = np.linspace(0.005, 0.2, 40)
truth = np.array([30.0, 20.0, 0.5])                   # A, xi, background (counts per q-bin)
bounds = [(1e-3, 300), (1.0, 200), (1e-6, 10)]
rows = {"neyman": [], "poisson": []}
sig_fisher = []
for _ in range(400):
    N = rng.poisson(lorentz(q, *truth)).astype(float)
    pn, _ = curve_fit(lorentz, q, N, p0=truth, sigma=np.sqrt(np.maximum(N, 1)), absolute_sigma=True,
                      bounds=([b[0] for b in bounds], [b[1] for b in bounds]))
    pp, cov = fit_poisson(q, N, truth, bounds)
    rows["neyman"].append(pn); rows["poisson"].append(pp); sig_fisher.append(np.sqrt(np.diag(cov)))
for k, v in rows.items():
    v = np.array(v)
    print("%-8s mean (A, xi, bg) = %s, bias %% = %s" % (k, np.round(v.mean(0), 2), np.round(100 * (v.mean(0) / truth - 1), 1)))
v = np.array(rows["poisson"])
print("Poisson: empirical std %s vs mean Fisher sigma %s" % (np.round(v.std(0), 2), np.round(np.mean(sig_fisher, 0), 2)))
assert abs(np.array(rows["neyman"]).mean(0)[1] / truth[1] - 1) > abs(v.mean(0)[1] / truth[1] - 1)
```

Result of the run (400 synthetic curves; counts fall to about 1 per bin in the tail): Neyman weighting gave biases of +2.7% (A), +12.2% (ξ), −68.9% (background); Poisson maximum likelihood gave +1.5%, +2.9%, +9.9%. The Fisher standard errors matched the empirical scatter for A (2.74 against 2.79) and roughly for ξ (2.83 against 2.49); for the background, near its positivity bound, the Gaussian error (0.81) overstated the empirical scatter (0.58) because the sampling distribution is skewed, which is where profile likelihood or the posterior is the right summary.

## Covariance and derived quantities

- Weighted least squares with correct absolute σ: Cov ≈ (JᵀWJ)⁻¹ with W = diag(1/σ²); if σ is known only up to a factor, scale by the reduced χ² (scipy `absolute_sigma=False`).
- Report the correlation matrix. Strong correlations are normal: (β, α, Γ) for g₂, (A, ξ) for Lorentzians, (R_g, I(0)) for Guinier.
- Derived quantity f(θ): σ_f² = ∇fᵀ C ∇f (delta method). Examples: ⟨τ⟩ from (Γ, α); R_g from the Guinier slope s as σ_Rg = 3σ_s/(2R_g); specific surface from K_P and the invariant.
- Pixel splitting, multi-tau averaging and smoothing correlate points, so the diagonal-weights covariance is optimistic. Check with a block bootstrap over time segments or independent pixel groups.
- Check linearization: if the likelihood is visibly non-quadratic (bounds, small N), use profile likelihood or the posterior.
- Reduced χ² far from 1 with a correct model means σ is wrong or points are correlated; do not rescale silently, state it.

## Overall-scale and other systematic terms

Transmission, thickness, flux and the absolute-scale constant multiply the whole curve. Keep them out of the per-point σ. If the amplitude is predicted by a physical model (volume fraction times contrast), give the model a scale nuisance parameter with a prior of the measured relative uncertainty, for example LogNormal(0, 0.05); if the amplitude is a free parameter the scale is degenerate with it and only affects what the amplitude means. Background-subtraction choices (solvent fraction, container) are systematic: repeat the fit with the plausible range and report the spread.

## Bayesian fit (NumPyro, ArviZ)

Workflow: least-squares or maximum likelihood estimate as a warm start, NUTS for the posterior, ArviZ diagnostics before any result is used.

```python
# illustrative, not run
import jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
import arviz as az
numpyro.enable_x64()                                   # float64; before any array is created

def lorentz(q, A, xi, bg):
    return A / (1 + (q * xi) ** 2) + bg

def model(q, N=None):
    A = numpyro.sample("A", dist.LogNormal(jnp.log(30.0), 1.0))       # weakly informative, positive
    xi = numpyro.sample("xi", dist.LogNormal(jnp.log(20.0), 1.0))
    bg = numpyro.sample("bg", dist.LogNormal(jnp.log(0.5), 1.0))
    numpyro.sample("N", dist.Poisson(lorentz(q, A, xi, bg)), obs=N)   # raw counts per bin, per-pixel corrections c_i folded into the rate if needed

mcmc = MCMC(NUTS(model), num_warmup=1000, num_samples=2000, num_chains=4)
mcmc.run(jax.random.PRNGKey(0), q, N=N, extra_fields=("energy",))
idata = az.from_numpyro(mcmc)
print(az.summary(idata))                     # r_hat, ess_bulk, ess_tail (summary exists in ArviZ 0.x and 1.3; these column names are the 0.x ones, check them on 1.x)
print(az.bfmi(idata))                        # energy diagnostic
```

- Raw counts with known per-pixel correction c_i: rate = c_i · I_model. After normalization the data are not Poisson; fit the raw counts, or use a Gaussian likelihood on the normalized data only when counts are large.
- For intensity data with Gaussian errors use `dist.Normal(model, sigma)`; fit ln I only when σ_I/I is small.
- Priors: positive scale parameters get LogNormal or HalfNormal; state them and check prior sensitivity on one parameter.
- Diagnostics to report: r̂ ≤ 1.01, bulk and tail effective sample size in the hundreds or more per parameter, zero divergences, BFMI above about 0.3 (common thresholds; heuristic). Then a posterior predictive check against the data and a residual plot in σ units.
- For long XPCS series or many q-bins, use consensus or parallel chains per q-bin, then combine through a hierarchical model for Γ(q) = Γ₀ q^n with shared α.

## Reporting checklist

- [ ] Counting errors carried through every step; correlated points acknowledged
- [ ] Poisson likelihood or model-variance weights for low counts
- [ ] Covariance and correlation matrix (or posterior) reported, not only standard errors
- [ ] Overall-scale and background-subtraction systematics reported separately
- [ ] Residuals in σ units shown, reduced χ² stated
- [ ] Seeds, versions and priors recorded

See also: [parameter-identifiability](../../parameter-identifiability/SKILL.md) (profile likelihood and Fisher information: whether the data determine the parameters).
