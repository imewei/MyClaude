---
name: nlsq-core-mastery
disable-model-invocation: true
description: Master NLSQ library for high-performance curve fitting (150-270x faster than SciPy). Use when fitting >10K points, parameter estimation, robust optimization, streaming datasets (100M+ points), or migrating from SciPy. Also covers weighted fits of relaxation and scattering curves (stretched or compressed exponential g₂, Γ(q) power laws, Guinier or peak fits) with sigma, parameter covariance and correlation matrix, and the hand-off to NumPyro; posterior sampling itself goes to bayesian-inference.
sources:
  - https://github.com/imewei/NLSQ
  - https://pypi.org/project/nlsq/
  - https://nlsq.readthedocs.io/
---

# NLSQ Core Mastery

## Expert Agent

For complex optimization problems, GPU acceleration setup, and large-scale curve fitting, delegate to the expert agent:

- **`jax-pro`**: Unified specialist for Nonlinear Least Squares (NLSQ) and Core JAX optimization.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/jax-pro.md`
  - *Capabilities*: Large-scale fitting (100M+ points), hybrid streaming optimization, and custom loss functions.

## Workflow Selection

| Workflow | Description | Memory Strategy | Use Case |
|----------|-------------|-----------------|----------|
| `auto` | **Default**. Local optimization | Auto-select | Standard fitting, known initial guess |
| `auto_global` | Global optimization (multi-start) | Auto-select | Multi-modal, unknown initial guess |
| `hpc` | Checkpointed global search | Streaming | Long-running HPC jobs |

## Standard Fitting

```python
from nlsq import fit
import jax.numpy as jnp

def model(x, A, lambda_, c):          # f(x, *params), jax.numpy only (see references/api_reference.md)
    return A * jnp.exp(-lambda_ * x) + c

# workflow="auto" handles memory management automatically
popt, pcov = fit(model, x, y, p0=[5.0, 0.5, 1.0], workflow="auto")
```

## Weighted Fits and Parameter Covariance

Relaxation and scattering curves carry per-point error bars. Pass them as `sigma` with `absolute_sigma=True`; then `pcov` is the covariance in parameter units, and `np.sqrt(np.diag(pcov))` is the standard error.

```python
# illustrative, not run (the `fit` signature is read from the NLSQ source)
def g2(tau, beta, ln_gamma, alpha):    # g2 = 1 + beta exp[-2 (Gamma tau)^alpha], tau > 0 only
    return 1.0 + beta * jnp.exp(-2.0 * (jnp.exp(ln_gamma) * tau) ** alpha)

popt, pcov = fit(g2, tau, y, p0=[0.2, jnp.log(g0), 1.0], sigma=sig, absolute_sigma=True,
                 bounds=([0.0, -10.0, 0.2], [1.0, 10.0, 3.0]), workflow="auto")
corr = pcov / jnp.sqrt(jnp.outer(jnp.diag(pcov), jnp.diag(pcov)))
```

Fit ln Γ, bound the exponent, exclude τ = 0, report the correlation matrix and reduced χ², and propagate derived quantities with the full covariance. `pcov` is optimistic for correlated points (multi-tau) and near bounds; use a bootstrap or NUTS (NLSQ estimate as warm start) there. Worked example, global fit across q, ln Γ–α correlation and the NumPyro hand-off: `references/relaxation-fits.md`.

## Global Optimization

```python
# workflow="auto_global" enables multi-start optimization
# Requires bounds for sampling space
result = fit(
    model, x, y,
    p0=[5.0, 0.5, 1.0],
    bounds=([0,0,0], [10, 5, 5]),
    workflow="auto_global"
)
```

## Large Datasets (Streaming)

The `workflow` parameter automatically selects streaming for large datasets (>100M points).

```python
# workflow="hpc" ensures checkpoints and streaming
result = fit(
    model, x_100M, y_100M, p0, bounds,
    workflow="hpc",
    checkpoint_dir="/scratch/checkpoints"
)
```

## Loss Selection

| Data | Loss | Outliers |
|------|------|----------|
| Clean | `linear` | 0% |
| Minor | `soft_l1` | <5% |
| Moderate | `huber` | 5-10% |
| Heavy | `cauchy` | 10-20% |
| Extreme | `arctan` | >20% |

## Algorithm: TRF vs LM

- **TRF**: Bounded, >10K points, robust
- **LM**: Unbounded, <10K points, fast

## Mixed Precision

Off for scientific fits. It needs the user's explicit authorization for a named fit, a float64 reference comparison and a disclosed error; use `StreamingOptimizer` or chunking for memory limits.

```python
from nlsq.config import configure_mixed_precision
configure_mixed_precision(enable=True)  # 50% memory savings; only with that authorization
```

## Parallel Optimization

| Strategy | Implementation | Use Case |
|----------|----------------|----------|
| **Batching** | Python loop over curves with `fit`; for vmapped batches use a pure-JAX solver (`optimistix.least_squares`) inside `jax.jit` | many independent curves |
| **Data Parallel** | `jax.pmap` / DDP | 100M+ data points (1 curve) |
| **Hybrid** | `StreamingOptimizer` | Infinite data stream (online) |
| **Pipeline** | `jax.lax.scan` | Sequential dependencies |

## Diagnostics

```python
from scripts.diagnose_optimization import diagnose_result
# fit() returns (popt, pcov); diagnose_result needs the full optimizer result
# object (e.g. from CurveFit or StreamingOptimizer), not that tuple.
diagnose_result(full_result)  # Check convergence metrics
```

## Pitfalls

| Issue | Solution |
|-------|----------|
| Divergence | Multi-start optimization |
| Ill-conditioned | `hybrid_streaming` method |
| OOM | Use appropriate API tier |
| JAX tracer errors | `jnp.where`, `lax.cond` |

**Outcome**: Fast GPU/TPU curve fitting with automatic memory management

## Related JAX Optimization Tools

NLSQ is specialized for **large-scale curve fitting** (150–270× faster than SciPy is the project-reported figure for large GPU fits; speedup depends on workload, hardware, and whether JIT compilation and transfers are timed, so measure on your own problem: `scripts/benchmark_comparison.py` times one cold call per size including JIT compilation, so also time a warmed second call and block on the result before stopping the timer). For other optimization tasks in JAX, use the following companion libraries — all three are Patrick Kidger / DeepMind successors to the now-archived JAXopt:

| Task | Tool | Key API |
|------|------|---------|
| General root-finding / NLSQ / minimization | **Optimistix** | `optx.root_find`, `optx.least_squares`, `optx.minimise`; `Newton`, `LevenbergMarquardt`, `Dogleg`, `GaussNewton`, `BFGS`, `NonlinearCG`, `NelderMead` |
| Gradient-based optimization (training) | **Optax** | `optax.adam`/`adamw`/`sgd`/`lbfgs`, `optax.chain`, schedules, clipping; also hosts losses/projections from JAXopt |
| Linear solvers | **Lineax** | `lineax.linear_solve`, operator-based: `LU`, `Cholesky`, `QR`, `SVD`, `CG`, `GMRES`, `BiCGStab` |
| ODE-constrained fitting | **Diffrax + Optimistix/NLSQ** | Fit parameters of a dynamical system via `diffeqsolve` inside the loss (Neural ODE / UDE style) |

```python
# NLSQ  = GPU curve fit (large data, a single model)
from nlsq import fit
result = fit(model, x, y, p0=p0, workflow="auto")

# Optimistix  = general NLSQ / root-finding (arbitrary residual, small scale)
import optimistix as optx
solver = optx.LevenbergMarquardt(rtol=1e-6, atol=1e-8)
sol = optx.least_squares(residual_fn, solver, y0=p0, args=(x, y))
```

> **Rule of thumb**: use NLSQ for ≥10⁴-point curve fits (hot GPU path). Use Optimistix when residuals are few but the Jacobian or constraints are complex. They compose — NLSQ for the outer data fit, Optimistix for inner sub-problems.

## Checklist

- [ ] Verify workflow selection matches dataset size: `auto` for standard, `auto_global` for multi-modal, `hpc` for >100M points
- [ ] Confirm initial guess `p0` is physically reasonable to avoid local minima
- [ ] Check that bounds are set for `auto_global` and `hpc` workflows
- [ ] Select loss function based on outlier fraction (linear for clean, cauchy/arctan for heavy outliers)
- [ ] Choose TRF for bounded problems >10K points, LM for unbounded <10K points
- [ ] Keep float64 for memory-constrained workloads (`StreamingOptimizer`, chunking); `configure_mixed_precision` only with the user's explicit authorization
- [ ] Run `diagnose_result()` to verify convergence metrics after fitting
- [ ] Validate fitted parameters against physical constraints and expected ranges
- [ ] Confirm checkpoint directory exists and is writable for `hpc` workflow
- [ ] For weighted fits: `sigma` with `absolute_sigma=True`, correlation matrix reported, reduced χ² near 1, residuals checked against the independent variable

## Further reading in this skill

- `references/relaxation-fits.md`: open for stretched or compressed exponential g₂ fits, Γ(q) power laws, shared-parameter global fits, delta-method errors and the NumPyro/ArviZ hand-off.
- `references/api_reference.md`, `references/convergence_diagnostics.md`, `references/loss_functions.md`: API, convergence checks and robust losses.
