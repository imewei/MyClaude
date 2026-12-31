---
name: point-processes
disable-model-invocation: true
description: Model self-exciting event data with Hawkes processes (parametric and non-parametric EM/HawkesEM kernel estimation), mutually exciting multivariate processes, Bayesian Hawkes with non-parametric backgrounds (HSGP), renewal processes, and inhomogeneous Poisson / Cox processes with GP intensities. Use when the observations are irregular event timestamps rather than a regularly sampled series — earthquake aftershocks, trade arrivals, neuron spike trains, social-media cascades, infectious-disease events, or any clustered-in-time process. Use proactively when the user mentions Hawkes, self-exciting, point process, temporal point process, renewal process, inter-arrival, NRPP, branching ratio, excitation kernel, non-parametric Hawkes, EM Hawkes, or the `tick` library.
---

# Point Processes & Self-Exciting Dynamics

Workhorse tools for event-time data where ARMA/GARCH do not apply — the observations are a sequence of irregular timestamps, not a regular grid.

## Expert Agent

For event-time modeling, self-exciting dynamics, and Bayesian point-process inference, delegate to:

- **`statistical-physicist`**: Stochastic processes, branching-process theory, inference on rate functions.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`
- **`ml-expert`** (secondary): ML workflows for Hawkes fitting and survival modeling.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/ml-expert.md`

---

## When to reach for a point process

| Data shape | Right tool |
|------------|------------|
| Regular time grid (samples per second, hour, day) | ARMA/SARIMA/GARCH — see `time-series-analysis` |
| Irregular event timestamps; clustering / aftershocks suspected | **Hawkes process** (parametric excitation kernel) |
| Event rate depends on an external regressor, but no self-excitation | Inhomogeneous Poisson / Cox process with GP intensity |
| Multiple event types that influence each other | **Multivariate Hawkes** (cross-excitation matrix) |
| Non-parametric background rate μ(t) with parametric excitation | Bayesian Hawkes with **HSGP** background — see below |
| Deterministic continuous dynamics between stochastic jumps | **PDMP** — see `catalyst-reactions` |
| Pure chemical master equation (small populations, discrete states) | Gillespie SSA — see `catalyst-reactions` |

---

## Parametric Hawkes in Python

For an exponential kernel the likelihood has an exact recursion and is convex in the baseline and the branching matrix, so SciPy is enough.
(`tick` was the usual library, but in 0.8.0.2 on Python 3.12 its learners, `HawkesExpKern` and `HawkesEM` included, fail on construction.
Use it only in an environment where they are known to work.)

```python
import numpy as np
from scipy.optimize import minimize


def simulate_hawkes(mu, A, beta, T, rng):
    """Ogata thinning for intensity_i = mu_i + sum_j sum_{t_jk < t} A[i, j] * beta * exp(-beta * (t - t_jk))."""
    t, excitation, events = 0.0, np.zeros(len(mu)), [[] for _ in mu]
    while True:
        bound = (mu + excitation).sum()  # intensity only decays until the next event
        wait = rng.exponential(1 / bound)
        t += wait
        if t > T:
            return [np.array(e) for e in events]
        excitation *= np.exp(-beta * wait)
        intensity = mu + excitation
        if rng.uniform() * bound < intensity.sum():
            j = rng.choice(len(mu), p=intensity / intensity.sum())
            events[j].append(t)
            excitation += beta * A[:, j]


def fit_hawkes(events, beta, T):
    """Exact maximum likelihood for the baseline mu and the branching matrix A at a fixed decay beta."""
    d = len(events)
    times, marks = np.concatenate(events), np.repeat(np.arange(d), [len(e) for e in events])
    order = np.argsort(times)
    times, marks = times[order], marks[order]
    R, state, last = np.zeros((len(times), d)), np.zeros(d), 0.0  # R[k, j]: decayed sum over earlier events of node j
    for k, (t, j) in enumerate(zip(times, marks)):
        state = state * np.exp(-beta * (t - last))
        R[k], last = state, t
        state[j] += beta
    compensator = np.array([(1 - np.exp(-beta * (T - e))).sum() for e in events])

    def fit_node(i):  # the likelihood separates over the receiving node, and each part is convex
        X = np.column_stack([np.ones((marks == i).sum()), R[marks == i]])
        c = np.concatenate([[T], compensator])
        nll = lambda x: (c @ x - np.log(X @ x).sum(), c - X.T @ (1 / (X @ x)))
        fit = minimize(nll, np.full(d + 1, 0.1), jac=True, bounds=[(1e-8, None)] + [(0, None)] * d)
        if not fit.success:
            raise RuntimeError(f"node {i}: {fit.message}")
        return fit.x

    x = np.array([fit_node(i) for i in range(d)])
    return x[:, 0], x[:, 1:]


# A 2-node mutually exciting process; A[i, j] = expected children on node i per event on node j
mu, A, beta, T = np.array([0.1, 0.2]), np.array([[0.3, 0.0], [0.1, 0.4]]), 3.0, 20_000.0
events = simulate_hawkes(mu, A, beta, T, np.random.default_rng(0))
mu_hat, A_hat = fit_hawkes(events, beta, T)
assert np.allclose(mu_hat, mu, atol=0.02) and np.allclose(A_hat, A, atol=0.05)
assert max(abs(np.linalg.eigvals(A_hat))) < 1  # branching ratio below one: stationary
```

The **branching ratio** — the spectral radius of the branching matrix `A` — controls stability. `spectral_radius < 1` is the stationarity condition; above it, the process is explosive.

---

## Bayesian Hawkes with HSGP background (JAX / NumPyro)

When the background rate μ(t) is non-parametric and you want fully-Bayesian uncertainty on both μ and the excitation kernel, combine NumPyro's **Hilbert-space Gaussian process** approximation (`numpyro.contrib.hsgp`) — O(M) cost with M basis functions — with a parametric excitation factor inside a single `@model`.

```python
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.contrib.hsgp.approximation import hsgp_squared_exponential

numpyro.enable_x64()

def hawkes_hsgp(event_times, T_end, M=20):
    length = numpyro.sample("length", dist.LogNormal(0.0, 1.0))
    alpha  = numpyro.sample("alpha",  dist.HalfNormal(1.0))       # excitation scale
    beta   = numpyro.sample("decay",  dist.HalfNormal(1.0))       # excitation decay; the HSGP owns the site name "beta"
    # HSGP log-rate background on a grid covering the whole window [0, T_end]
    grid    = jnp.linspace(0.0, T_end, 512)
    mu_grid = jnp.exp(hsgp_squared_exponential(
        x=grid - T_end / 2, alpha=1.0, length=length, ell=T_end, m=M,  # centered: the window stays inside (-ell, ell)
    ))
    mu_events = jnp.interp(event_times, grid, mu_grid)
    # Self-excitation term: sum over strictly prior events
    dt     = event_times[:, None] - event_times[None, :]
    mask   = dt > 0
    excite = alpha * jnp.sum(jnp.exp(-beta * jnp.where(mask, dt, 0.0)) * mask, axis=1)  # mask before exp: no inf * 0
    lam_t  = mu_events + excite            # intensity just before each event
    # Log-likelihood on [0, T_end]: sum log lambda(t_i) - compensator, where the
    # compensator = background integral + sum_i (alpha/beta)(1 - exp(-beta (T_end - t_i)))
    compensator = jnp.trapezoid(mu_grid, grid) + (alpha / beta) * jnp.sum(
        -jnp.expm1(-beta * (T_end - event_times))  # = 1 - exp(.), accurate for small beta*dt in float32
    )
    numpyro.factor("loglik", jnp.sum(jnp.log(lam_t)) - compensator)
```

Sample with NUTS from `numpyro-core-mastery`, diagnose with `mcmc-diagnostics`. If the posterior is multimodal (e.g. excitation kernel competes with a flexible background), route to `consensus-mcmc-pigeons` via juliacall.

---

## Julia ecosystem

| Package | Role |
|---------|------|
| **`PointProcesses.jl`** | Unified `AbstractPointProcess` interface — Poisson, Hawkes, marked processes; `simulate`, `logdensity`, `fit_mle`. Best starting point in Julia -- **caveat: registry tagging is pending** (per this repo's CLAUDE.md prohibited-package list), so it is **not currently installable/usable**. Use the SciPy fit above or this skill's other Julia packages instead. |
| **`HawkesProcesses.jl`** | Lightweight Hawkes simulation and MLE fitting; focused on univariate / low-dimensional multivariate cases. |
| **`MultivariateHawkesProcesses.jl`** | Large-dimensional mutually exciting Hawkes; branching-ratio estimation on graphs. |
| **`Turing.jl` + `PointProcesses.jl`** | Fully-Bayesian Hawkes by wrapping the log-density in a `Turing.@model`. Compose with `consensus-mcmc-pigeons` for multimodal posteriors. **Blocked** while `PointProcesses.jl` registry tagging is pending -- see caveat above. |

---

## Diagnostics specific to point processes

Standard time-series diagnostics don't apply. The key tool is the **time-rescaling theorem**: a correctly fit point process, when transformed by its cumulative conditional intensity, becomes a unit-rate Poisson process. The transformed inter-event intervals should then be IID `Exponential(1)`.

- **Rescaled-residuals KS test** — transform events via `Λ(t) = ∫ λ(s) ds`; test the resulting inter-arrival times against `Exponential(1)`.
- **QQ plot of rescaled residuals** — visual analog of the KS test.
- **Autocorrelation of residuals** — should be flat if excitation is fully captured.

For the fit above, the log-likelihood is minus the sum over nodes of `fit.fun`; return it from `fit_node` as well if you need it. For the Bayesian path, use posterior-predictive rescaled residuals and compare to the null via PSIS-LOO in ArviZ.

---

## Composition with neighboring skills

- **Time series analysis** — regularly sampled series, GARCH, state-space. See `time-series-analysis`.
- **NumPyro core mastery** — NUTS sampler, HSGP, `numpyro.factor` patterns. See `numpyro-core-mastery`.
- **Turing model design** — Julia-side Bayesian Hawkes via `@model`. See `turing-model-design`.
- **Consensus MCMC with Pigeons** — multimodal escape hatch for Bayesian Hawkes. See `consensus-mcmc-pigeons`.
- **MCMC diagnostics** — R-hat / ESS / PSIS-LOO on Bayesian fits (the rescaled-residuals test itself is described under Diagnostics above). See `mcmc-diagnostics`.
- **Catalyst reactions** — Gillespie SSA on **biochemical reaction networks** specifically. See `catalyst-reactions`.
- **Stochastic dynamics** — general physics **jump-diffusion SDEs** (dx = f dt + g dW + J dN) outside the reaction-network context (Lévy flights, shot noise, regime-switching Langevin). See `stochastic-dynamics`.
- **Bayesian inference hub** — parent routing. See `bayesian-inference`.

---

## Checklist

- [ ] Confirmed the data is event-time (timestamps), not a regular grid
- [ ] Picked univariate vs multivariate vs marked based on the event types
- [ ] Verified **spectral radius < 1** for stationarity on any fitted Hawkes adjacency
- [ ] Used HSGP background (`numpyro.contrib.hsgp`) when μ(t) is non-parametric
- [ ] Ran the rescaled-residuals KS test on the final fit
- [ ] For Bayesian fits: checked R-hat / ESS and PSIS-LOO via `mcmc-diagnostics`
- [ ] If the posterior was multimodal, escalated to Pigeons via `consensus-mcmc-pigeons`
