# Prototype notes for soft-matter relaxation, memory and scattering models

Applies `SKILL.md` to the research program: polymer networks, nanocomposites, glassy and aging dynamics, in situ scattering. Technical detail on the models is in the science-suite hubs (`science-suite:statistical-physics-hub`, `science-suite:continuum-mechanics-and-rheology`, `science-suite:bayesian-inference`); this file covers prototype conventions and known-limit checks only.

Contents: 1 Stack and seeds; 2 Known limits for validation pass 1 and 2; 3 Runnable limit checks; 4 Relaxation fits with honest uncertainty; 5 Simple memory models; 6 Scattering simulation.

## 1. Stack and seeds

- Python: JAX with float64 (`jax.config.update("jax_enable_x64", True)`; relaxation fits span decades and lose precision in float32), Optimistix for the least-squares warm start, NumPyro with ArviZ diagnostics for uncertainty, Diffrax for ODE-based memory models, optax for gradient-based fitting. Julia: SciML and Turing in the matching environment.
- One root seed per run, stored in the output metadata. JAX: one `jax.random.PRNGKey(seed)`, split per use, never reuse a key. NumPy: `np.random.default_rng(seed)`. Julia: pass an explicit `Random.Xoshiro(seed)`. Record package versions from `uv.lock` or `Manifest.toml`.
- Parametrise a time constant as `ln(tau)` and work in units where the relevant `tau` is of order one.

## 2. Known limits to validate against

| Prototype | Limit or exact result | Pass |
|---|---|---|
| Stretched exponential `exp[-(t/tau)^alpha]` | `alpha = 1` is a single exponential; mean time `<t> = tau*Gamma(1+1/alpha)`, which is not `tau` for `alpha != 1` | 1 |
| Maxwell mode `G(t) = G0 exp(-t/tau)` | `G' = G0 (w tau)^2/(1+(w tau)^2)`, `G'' = G0 (w tau)/(1+(w tau)^2)`, crossover at `w tau = 1`; also checks the time-to-frequency transform used for any other `G(t)` | 1 |
| Sphere form factor | `P(0) = 1`, `P(q) = 1 - (qR)^2/5` at small `q` | 1 |
| Hysteron ensemble (Preisach type) | return-point memory by construction | 2 |
| Complex Gaussian (Ornstein-Uhlenbeck) speckle field | `g2 = 1 + beta*exp(-2*Gamma*tau)` with `beta = 1` for fully developed speckle | 2 |
| Same field with a time-dependent rate `Gamma_k` | `C(t1,t2) = 1 + exp(-2*sum Gamma_k*dt)` over the interval; equal lags at different ages differ | 2 |

Pass 3 (convergence) applies to any time-stepping model; for an ODE memory model, the linear limit should reproduce the Maxwell result above.

## 3. Runnable limit checks

numpy and scipy only; run on numpy 2 and scipy 1.18, all checks pass. The deterministic checks use tight tolerances. The Monte Carlo checks (speckle) use 0.02 to 0.03, a few standard errors of the estimator at these sample sizes; derive the tolerance for your estimator from its standard error instead of reusing the 1e-3 that suits deterministic solvers.

```python
import numpy as np
from scipy.integrate import quad
from scipy.special import gamma


def check_stretched_mean_time(tau=2.0, alpha=0.5):
    """Mean relaxation time of exp[-(t/tau)^alpha] is tau*Gamma(1+1/alpha) = (tau/alpha)*Gamma(1/alpha)."""
    num = quad(lambda t: np.exp(-((t / tau) ** alpha)), 0, np.inf)[0]
    assert np.isclose(num, tau * gamma(1 + 1 / alpha), rtol=1e-6)
    assert np.isclose(tau * gamma(1 + 1 / 1.0), tau)  # alpha = 1 returns tau


def check_maxwell_moduli(G0=3.0, tau=0.7, w=1.9):
    """G(t) = G0 exp(-t/tau): G' = G0 (w tau)^2/(1+(w tau)^2), G'' = G0 (w tau)/(1+(w tau)^2); G' = G'' at w tau = 1."""
    g = lambda t: G0 * np.exp(-t / tau)
    Gp = w * quad(lambda t: g(t) * np.sin(w * t), 0, np.inf, limit=400)[0]
    Gpp = w * quad(lambda t: g(t) * np.cos(w * t), 0, np.inf, limit=400)[0]
    x = w * tau
    assert np.isclose(Gp, G0 * x**2 / (1 + x**2), rtol=1e-6)
    assert np.isclose(Gpp, G0 * x / (1 + x**2), rtol=1e-6)


def sphere_form_factor(q, R):
    x = np.asarray(q * R, dtype=float)
    return (3 * (np.sin(x) - x * np.cos(x)) / x**3) ** 2


def check_sphere_small_q(R=5.0):
    """P(0) = 1 and P(q) = 1 - (qR)^2/5 + O(q^4) (Guinier, Rg^2 = 3R^2/5)."""
    q = 0.01
    assert np.isclose(sphere_form_factor(q, R), 1 - (q * R) ** 2 / 5, atol=1e-5)


def preisach_state(history, up, down):
    """Relays with switch-up threshold `up` and switch-down threshold `down` (down < up); returns the +-1 states."""
    s = -np.ones_like(up)
    for x in history:
        s[x >= up] = 1.0
        s[x <= down] = -1.0
    return s


def check_return_point_memory(seed=0, n=500):
    """Return-point memory: after an inner excursion, returning to an earlier reversal value restores the state."""
    rng = np.random.default_rng(seed)
    centre, width = rng.normal(0, 0.6, n), rng.uniform(0.05, 0.8, n)
    up, down = centre + width / 2, centre - width / 2
    base = [-2.0, 1.0, -0.5]  # saturate down, up to 1.0, down to -0.5 (the reversal point)
    s_ref = preisach_state(base, up, down)
    s_back = preisach_state(base + [0.4, -0.5], up, down)  # inner excursion to 0.4 < 1.0, return to -0.5
    assert np.array_equal(s_ref, s_back)
    assert not np.array_equal(s_ref, preisach_state(base + [0.4], up, down))  # the excursion did change the state


def check_siegert_ou(gamma_rate=0.05, n_pix=4000, n_t=300, seed=1):
    """Complex Gaussian OU field: g1 = exp(-Gamma tau); intensity g2 = 1 + beta*|g1|^2 with beta = 1 (fully developed speckle)."""
    rng = np.random.default_rng(seed)
    rho = np.exp(-gamma_rate)
    cn = lambda size: (rng.standard_normal(size) + 1j * rng.standard_normal(size)) / np.sqrt(2)
    E = np.empty((n_t, n_pix), complex)
    E[0] = cn(n_pix)
    for k in range(1, n_t):
        E[k] = rho * E[k - 1] + np.sqrt(1 - rho**2) * cn(n_pix)
    I = np.abs(E) ** 2
    for lag in (1, 5, 20):
        g2 = np.mean(I[:-lag] * I[lag:]) / np.mean(I) ** 2
        assert np.isclose(g2, 1 + np.exp(-2 * gamma_rate * lag), atol=0.02), (lag, g2)




def check_two_time_aging(n_pix=20000, n_t=200, seed=2):
    """Non-stationary OU field with rate Gamma_k: C(t1,t2) = 1 + exp(-2 * sum_{k=t1}^{t2-1} Gamma_k), pixel average only."""
    rng = np.random.default_rng(seed)
    rates = 0.02 + 0.08 * np.exp(-np.arange(n_t) / 60.0)  # dynamics slow down with age
    cn = lambda size: (rng.standard_normal(size) + 1j * rng.standard_normal(size)) / np.sqrt(2)
    E = np.empty((n_t, n_pix), complex)
    E[0] = cn(n_pix)
    for k in range(1, n_t):
        rho = np.exp(-rates[k - 1])
        E[k] = rho * E[k - 1] + np.sqrt(1 - rho**2) * cn(n_pix)
    I = np.abs(E) ** 2
    for t1, lag in ((5, 5), (120, 5), (120, 20)):
        t2 = t1 + lag
        c = np.mean(I[t1] * I[t2]) / (np.mean(I[t1]) * np.mean(I[t2]))
        assert np.isclose(c, 1 + np.exp(-2 * rates[t1:t2].sum()), atol=0.03), (t1, lag, c)
    # same lag, different age: the stationary assumption would give equal values; here they differ
    c_early = np.mean(I[5] * I[10]) / (np.mean(I[5]) * np.mean(I[10]))
    c_late = np.mean(I[120] * I[125]) / (np.mean(I[120]) * np.mean(I[125]))
    assert c_early < c_late - 0.1


if __name__ == "__main__":
    for f in (check_stretched_mean_time, check_maxwell_moduli, check_sphere_small_q, check_return_point_memory, check_siegert_ou, check_two_time_aging):
        f()
        print("ok", f.__name__)
```

## 4. Relaxation fits with honest uncertainty

Do not report a stretched-exponential `tau` and `alpha` as independent numbers with the covariance of one least-squares fit as the total uncertainty. The two are strongly correlated, and the specimen-to-specimen spread is usually larger. Use a profile likelihood or a posterior for the pair, and a specimen-level model when there is more than one specimen. Fix the model comparison before looking at data: stretched exponential against a multi-mode fit, compared by predictive accuracy on a held-out specimen, because points within one specimen are correlated and a pointwise criterion overstates the evidence.

```python
# illustrative, not run
import jax
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def model(t, spec, n_spec, y=None):
    """Stretched exponential per specimen; non-centred ln(tau) across specimens."""
    mu = numpyro.sample("mu_ln_tau", dist.Normal(0.0, 3.0))
    s = numpyro.sample("s_ln_tau", dist.HalfNormal(0.5))
    alpha = numpyro.sample("alpha", dist.Uniform(0.2, 2.0))
    amp = numpyro.sample("amp", dist.Normal(1.0, 0.2))
    base = numpyro.sample("base", dist.Normal(0.0, 0.1))
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.1))
    with numpyro.plate("specimen", n_spec):
        z = numpyro.sample("z", dist.Normal(0.0, 1.0))
    ln_tau = numpyro.deterministic("ln_tau", mu + s * z)
    mean = base + amp * jnp.exp(-((t / jnp.exp(ln_tau[spec])) ** alpha))
    numpyro.sample("obs", dist.Normal(mean, sigma), obs=y)


mcmc = MCMC(NUTS(model), num_warmup=1000, num_samples=1000, num_chains=4)
mcmc.run(jax.random.PRNGKey(0), t, spec, n_spec, y=y)
```

Check with ArviZ: R-hat, bulk and tail ESS, divergences, and the joint posterior of `ln_tau` and `alpha`. With three to five specimens `s_ln_tau` is mostly set by its prior: say so, and run a prior-sensitivity check. Warm-start the sampler from a least-squares fit. Report `alpha > 1` as such; do not clip it to 1.

## 5. Simple memory models

- **Hysteron ensemble (Preisach type).** Independent relays with switching thresholds `down < up` have return-point memory exactly, so it serves as a positive control for a read-out pipeline: if the pipeline cannot find memory in this model, it will not find it in data. It is a phenomenological model and says nothing about the microscopic mechanism.
- **Multi-mode relaxation.** A sum of Maxwell modes under Boltzmann superposition is linear; it reproduces step-history responses but not amplitude-dependent memory. If the data show amplitude-dependent memory, a linear prototype is the wrong model, and that is itself a finding.
- **State-variable or kinetic models of aging.** Write them as ODEs (Diffrax or the Julia SciML stack), check the linear and stationary limit analytically, and use an implicit solver if the rates span decades.

## 6. Scattering simulation

Reduce simulated data with the same pipeline as measured data, including noise. A photon-limited detector needs Poisson sampling of `I` before correlation. Pass 2 for XPCS code is the Ornstein-Uhlenbeck field in section 3 (stationary and aging variants); form-factor and structure-factor code is checked against the sphere limit and against `S(q) -> 1` for a dilute system. A quoted relaxation time must say whether it refers to `g1` or to `g2 - 1`; they differ by `2**(1/alpha)` (`tau_2 = tau_1 * 2**(-1/alpha)`).
