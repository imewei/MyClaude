---
name: chaos-attractors
disable-model-invocation: true
description: Chaos characterization and attractor analysis with DynamicalSystems.jl (Julia) and JAX. Covers Lyapunov exponents (variational, QR), attractor reconstruction (Takens embedding), fractal dimension (correlation, Kaplan-Yorke), recurrence analysis, and Poincare sections. Use JAX vmap for parallel Lyapunov computation over parameter grids. Use when computing Lyapunov spectra, reconstructing attractors from time series, or quantifying chaotic behavior.
---

# Chaos Characterization & Attractor Analysis

Characterize chaotic dynamics using Lyapunov exponents, attractor reconstruction, fractal dimensions, recurrence quantification, and Poincare sections.

## Expert Agents

For chaos analysis, attractor reconstruction, and nonlinear dynamics, delegate to:

- **`nonlinear-dynamics-expert`**: Specialist for dynamical systems, bifurcation analysis, and chaos quantification.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/nonlinear-dynamics-expert.md`
  - *Capabilities*: Lyapunov spectra, attractor reconstruction, recurrence analysis, fractal dimension estimation.

- **`julia-pro`**: Julia language specialist for DynamicalSystems.jl ecosystem.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`
  - *Capabilities*: High-performance dynamical systems computation, type-stable implementations, SciML integration.

## System Construction (DynamicalSystems.jl)

### Continuous Systems

```julia
using DynamicalSystems, StaticArrays

function lorenz_rule(u, p, t)
    σ, ρ, β = p
    x, y, z = u
    return SVector(σ*(y - x), x*(ρ - z) - y, x*y - β*z)
end

u0 = SVector(1.0, 0.0, 0.0)
p = [10.0, 28.0, 8/3]
ds = CoupledODEs(lorenz_rule, u0, p)
```

### Discrete Systems

```julia
function henon_rule(u, p, n)
    a, b = p
    x, y = u
    return SVector(1.0 - a*x^2 + y, b*x)
end

u0 = SVector(0.1, 0.1)
p = [1.4, 0.3]
ds = DeterministicIteratedMap(henon_rule, u0, p)
```

**Key**: Always use `SVector` for state vectors -- enables stack allocation and automatic Jacobian computation.

## Lyapunov Exponents

### Maximum Lyapunov Exponent

```julia
lambda_max = lyapunov(ds, 10000)   # largest exponent only
```

### Full Lyapunov Spectrum

```julia
lambdas = lyapunovspectrum(ds, 10000)  # all exponents
```

### Convergence Tracking

```julia
# lyapunovspectrum has no convergence flag: repeat with longer runs and compare
for N in (2_500, 5_000, 10_000)
    println(N, " => ", lyapunovspectrum(ds, N; Ttr = 100))
end
# Accept when the last two lengths agree within your tolerance. Use an absolute one:
# a flow has a zero exponent, so a relative change means nothing there.
```

### Kaplan-Yorke Dimension

```julia
D_KY = kaplanyorke_dim(lambdas)
# D_KY = j + (1/|λ_{j+1}|) * Σ_{i=1}^{j} λ_i
# where j is largest index with Σ_{i=1}^{j} λ_i >= 0
```

## Attractor Reconstruction (Takens Embedding)

Reconstruct attractor geometry from scalar time series using delay coordinates.

### Step 1: Estimate Delay (tau)

```julia
using DelayEmbeddings

tau = estimate_delay(x, "mi_min")   # first minimum of mutual information
# Alternatives: "ac_zero" (autocorrelation zero crossing), "ac_min"
```

### Step 2: Estimate Embedding Dimension

```julia
E1 = delay_afnn(x, tau, 1:8)   # Cao's method: E₁(d) levels off near 1 once d is large enough
d = findfirst(i -> abs(E1[i+1] - E1[i]) <= 0.05 && E1[i] > 0.5, 1:length(E1)-1)
# d === nothing: no convergence (noise, or too short a series); plot E1
```

### Step 3: Embed

```julia
Y = embed(x, d, tau)   # returns StateSpaceSet of delay vectors
# Y[i] = (x[i], x[i+tau], x[i+2*tau], ..., x[i+(d-1)*tau])
```

**Validation**: Compare reconstructed attractor dimension with known system dimension. Takens theorem guarantees faithful reconstruction when d >= 2*D_box + 1.

## Fractal Dimension

### Correlation Dimension (Grassberger-Procaccia)

```julia
radii = estimate_boxsizes(data)                       # log-spaced radii over the data's scales
C = correlationsum(data, radii; w = 10)               # Theiler window w skips time-correlated neighbours
Dc = grassberger_proccacia_dim(data, radii; w = 10)   # slope of the linear region of log C vs log r
# C(r) ~ r^{D_c}: plot log C against log radii and check that the linear region is real
```

### Generalized Dimensions

| Order q | Name | Measures |
|---------|------|----------|
| 0 | Box-counting D_0 | Geometric coverage |
| 1 | Information D_1 | Shannon entropy scaling |
| 2 | Correlation D_2 | Pair correlation scaling |

For strange attractors: D_0 > D_1 > D_2 (multifractal hierarchy).

## Recurrence Analysis

### Recurrence Matrix

```julia
using RecurrenceAnalysis

R = RecurrenceMatrix(data, epsilon)   # epsilon = recurrence threshold
# R[i,j] = 1 if ||x_i - x_j|| < epsilon
```

### Recurrence Quantification Analysis (RQA)

| Measure | Symbol | Chaos Signature |
|---------|--------|-----------------|
| Recurrence Rate | RR | Low (~1-5%) for chaos |
| Determinism | DET | Moderate (60-80%) |
| Max diagonal length | L_max | Finite (related to 1/lambda_max) |
| Entropy of diagonals | ENTR | High for complex dynamics |
| Laminarity | LAM | Low for chaos, high for intermittency |

```julia
res = rqa(R)   # not `rqa = rqa(R)`, which would shadow the function
# Access: res.RR, res.DET, res.Lmax, res.ENTR, res.LAM
```

**Threshold selection**: Choose epsilon so that RR is between 1-5%. Too large masks structure; too small yields sparse matrix.

## Poincare Sections

```julia
plane = (3, 27.0)   # intersect z = 27.0 (variable index, value)
# ds: a continuous system such as the Lorenz CoupledODEs above (not the Hénon map)
psos = poincaresos(ds, plane, 10000)
# Returns StateSpaceSet of intersection points
# Reveals: fixed points (period-1), closed curves (quasiperiodic), fractal dust (chaos)
```

## JAX Parallel Lyapunov Computation

Compute maximum Lyapunov exponent across a parameter grid using JAX vmap.

```python
import jax
import jax.numpy as jnp
from functools import partial

jax.config.update("jax_enable_x64", True)

# Lorenz system
def lorenz(state, t, sigma, rho, beta):
    x, y, z = state
    return jnp.array([sigma*(y - x), x*(rho - z) - y, x*y - beta*z])

# Lorenz Jacobian
def lorenz_jacobian(state, sigma, rho, beta):
    x, y, z = state
    return jnp.array([
        [-sigma, sigma, 0.0],
        [rho - z, -1.0, -x],
        [y, x, -beta]
    ])

# RK4 integrator step
def rk4_step(f, y, t, dt, *args):
    k1 = f(y, t, *args)
    k2 = f(y + 0.5*dt*k1, t + 0.5*dt, *args)
    k3 = f(y + 0.5*dt*k2, t + 0.5*dt, *args)
    k4 = f(y + dt*k3, t + dt, *args)
    return y + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

# Coupled state + variational (tangent) equations, integrated together with RK4
def lorenz_tangent(y, t, sigma, rho, beta):
    s, w = y[:3], y[3:]
    return jnp.concatenate([lorenz(s, t, sigma, rho, beta),
                            lorenz_jacobian(s, sigma, rho, beta) @ w])

# Variational equation for max Lyapunov exponent (check convergence as dt shrinks, scaling n_steps so n_steps*dt stays fixed)
@partial(jax.jit, static_argnames="n_steps")  # scan length must be static
def max_lyapunov(rho_val, n_steps=10000, dt=0.01):
    sigma, beta = 10.0, 8.0/3.0
    state = jnp.array([1.0, 0.0, 0.0])
    w = jnp.array([1.0, 0.0, 0.0])  # perturbation vector

    def step(carry, _):
        state, w, lyap_sum = carry
        # Advance state and perturbation together
        y = rk4_step(lorenz_tangent, jnp.concatenate([state, w]), 0.0, dt, sigma, rho_val, beta)
        state, w = y[:3], y[3:]
        # Renormalize the perturbation
        w_norm = jnp.linalg.norm(w)
        w = w / w_norm
        lyap_sum = lyap_sum + jnp.log(w_norm)
        return (state, w, lyap_sum), None

    (_, _, lyap_sum), _ = jax.lax.scan(step, (state, w, 0.0), None, length=n_steps)
    return lyap_sum / (n_steps * dt)

# Sweep over 10000 rho values in parallel
rho_values = jnp.linspace(0.0, 200.0, 10000)
lyap_spectrum = jax.vmap(max_lyapunov)(rho_values)
# Shape: (10000,) -- one lambda_max per rho value
```

**Performance**: vmap compiles a single fused kernel; 10000 parameter values run in one GPU dispatch.

## Python Counterparts

Julia's `DynamicalSystems.jl` umbrella has no single Python equivalent — the ecosystem is a set of focused, NumPy-based libraries. Pick by task:

| Task | Python package | Key API |
|------|---------------|---------|
| Lyapunov (Rosenstein / Eckmann), Hurst, DFA | **`nolds`** | `nolds.lyap_r`, `nolds.lyap_e`, `nolds.hurst_rs`, `nolds.dfa`, `nolds.sampen`, `nolds.corr_dim` |
| Recurrence plots + RQA, recurrence networks, visibility graphs | **`pyunicorn`** | `RecurrencePlot`, `RecurrenceNetwork`, `VisibilityGraph`, `ClimateNetwork`, `EventSynchronization` |
| Permutation / sample / SVD / spectral entropy, Higuchi / Katz / Petrosian fractal dim | **`antropy`** | `perm_entropy`, `sample_entropy`, `higuchi_fd`, `detrended_fluctuation`, `lziv_complexity` |
| Multiscale / multivariate / bidimensional entropy | **`EntropyHub`** | `SampEn`, `PermEn`, `DispEn`, `MvMSEn`, `hXMSEn` |
| Topological signal analysis (persistent homology on time series) | **`teaspoon`** (repo: `TeaspoonTDA/teaspoon`) | `SP`, `TDA`, `ML`, `DAF`, ordinal-partition networks |
| Simplex / S-map / convergent cross mapping | **`pyEDM`** | `Simplex`, `SMap`, `CCM`, `Multiview`, `EmbedDimension` |

```python
# nolds: Lyapunov + DFA on a scalar time series
import nolds
lambda_max = nolds.lyap_r(x, emb_dim=5, lag=1)       # Rosenstein method
alpha = nolds.dfa(x)                                  # DFA alpha exponent
H = nolds.hurst_rs(x)                                 # Hurst exponent

# pyunicorn: recurrence plot + RQA (PyRQA is unmaintained; use pyunicorn)
from pyunicorn.timeseries import RecurrencePlot
rp = RecurrencePlot(x, recurrence_rate=0.05)
rqa = {"DET": rp.determinism(), "LAM": rp.laminarity(), "Lmax": rp.max_diaglength()}
```

**Notes**: `pyRQA` abandoned (use `pyunicorn`). `PyDSTool` unmaintained (use **BifurcationKit.jl** or AUTO-07p; see `bifurcation-analysis`). `EntropyHub` install from source. None are JAX-native; use `vmap` pattern above for GPU sweeps.

## Julia → Python interop via PythonCall.jl

For Julia codebases needing `nolds`/`antropy`/`pyEDM`/`pyunicorn`/`teaspoon`, use `PythonCall.jl` + `CondaPkg.jl`:

```julia
using PythonCall
nolds = pyimport("nolds")
lyap  = pyconvert(Float64, nolds.lyap_r(Py(x), emb_dim=5, lag=1))
```

**Caveats**: `Py(x)` copies data; GIL serializes `@threads`. Call Python once per full series, use `Distributed.jl` for parallelism. Prefer `PythonCall.jl` over legacy `PyCall.jl`.

## Chaos Classification

| lambda_max | D_KY | Behavior |
|------------|------|----------|
| < 0 | Integer | Stable fixed point |
| = 0 | Integer | Limit cycle or quasiperiodic torus (continuous time: zero exponent along the flow) |
| > 0 (one positive exponent) | Often non-integer (not required) | Chaotic (strange attractor) |
| > 0 (two or more positive exponents) | High | Hyperchaos (count of positive exponents, not size of lambda_max) |

**Rule**: Count the number of positive Lyapunov exponents -- equals the number of expanding directions (chaos dimension).

## Common Pitfalls

| Pitfall | Consequence | Fix |
|---------|-------------|-----|
| Short integration time | Lyapunov exponents not converged | Use >= 10000 steps; check convergence plot |
| Wrong embedding delay (tau) | Attractor reconstruction artifacts | Use mutual information minimum, not autocorrelation |
| Epsilon too large in RQA | Recurrence matrix saturated | Target RR = 1-5%; use fixed-mass neighbors |
| Ignoring transients | Initial conditions bias spectra | Discard first 10-20% of trajectory as transient |
| Float32 in an integration | Accumulated numerical drift | Use Float64 throughout, vmap sweeps included |

## Checklist

- [ ] System defined with SVector for performance
- [ ] Lyapunov exponents converged (check last 20%)
- [ ] Transients discarded before analysis
- [ ] Embedding parameters (tau, d) estimated from data
- [ ] Fractal dimension consistent with Kaplan-Yorke
- [ ] Recurrence threshold yields RR in 1-5%
- [ ] Float64 used for single-trajectory analysis
