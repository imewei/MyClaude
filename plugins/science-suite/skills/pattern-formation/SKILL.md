---
name: pattern-formation
disable-model-invocation: true
description: Spatiotemporal pattern formation in reaction-diffusion and related PDE systems. Covers Turing instability analysis, dispersion relations, reaction-diffusion on graphs, Swift-Hohenberg equation, spiral waves, amplitude equations (Ginzburg-Landau), and history dependence of patterns (subcritical onset with hysteresis and bistability, Eckhaus wavelength band, Cahn-Hilliard phase separation and arrested coarsening). Julia (MethodOfLines.jl, ModelingToolkit.jl) for symbolic PDE, JAX for GPU pseudo-spectral methods. Use when analyzing Turing patterns, simulating reaction-diffusion or phase-separation PDEs, or deriving amplitude equations. Glassy aging goes to glass-and-collective-dynamics.
---

# Pattern Formation

Spatiotemporal pattern formation in reaction-diffusion and related PDE systems. Combines Julia symbolic PDE tools with JAX GPU-accelerated pseudo-spectral solvers.

## Expert Agents

For complex pattern formation problems, delegate to the appropriate expert agent:

- **`nonlinear-dynamics-expert`**: Turing instability analysis, bifurcation of spatial modes, amplitude equation derivation.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/nonlinear-dynamics-expert.md`
- **`julia-pro`**: Symbolic PDE construction (ModelingToolkit.jl), method-of-lines discretization, stiff ODE solvers.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`
- **`jax-pro`**: GPU pseudo-spectral time-stepping, vmap over parameter sweeps, JIT-compiled spatial simulations.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/jax-pro.md`

## Turing Instability Analysis

A homogeneous steady state that is **stable without diffusion** can become unstable when diffusion is introduced, provided the diffusion ratio D_v / D_u is sufficiently large (short-range activator, long-range inhibitor).

### Dispersion Relation

Linearise the reaction-diffusion system about the homogeneous steady state. For wavenumber k, the growth rate satisfies:

```text
omega(k) = max eigenvalue of [ J - D * k^2 ]
```

where J is the Jacobian of the reaction kinetics and D = diag(D_u, D_v).

**Instability criteria:** (1) tr(J) < 0, det(J) > 0 (stable without diffusion); (2) D_v * J_11 + D_u * J_22 > 0; (3) (D_v * J_11 + D_u * J_22)^2 > 4 * D_u * D_v * det(J).

### JAX: Dispersion Relation Sweep

```python
import jax
import jax.numpy as jnp
from jax import vmap, jit

jax.config.update("jax_enable_x64", True)

def dispersion(k, J, D):
    """Growth rate omega(k) for 2-component RD system."""
    M = J - D * k**2
    eigvals = jnp.linalg.eigvals(M)  # J is nonsymmetric: general eigensolver, not eigvalsh
    return jnp.max(eigvals.real)

# Sweep over wavenumbers
k_vals = jnp.linspace(0.0, 10.0, 500)
D = jnp.diag(jnp.array([1.0, 40.0]))  # D_v / D_u = 40
J = jnp.array([[0.5, -1.0], [1.0, -1.5]])

omega = vmap(dispersion, in_axes=(0, None, None))(k_vals, J, D)
k_crit = k_vals[jnp.argmax(omega)]  # most unstable wavenumber
```

### Julia: Symbolic Turing Analysis

```julia
using Symbolics, LinearAlgebra
@variables k D_u D_v a b c d
J = [a b; c d]
D = Diagonal([D_u, D_v])
M = J - D * k^2
det_M = det(M)
# Solve det_M == 0 for critical k
```

## Reaction-Diffusion Systems

### Gray-Scott Model (JAX)

Two-species (U, V) with feed rate F and kill rate k on a 2D periodic grid:

```python
import jax
import jax.numpy as jnp
from jax import jit

jax.config.update("jax_enable_x64", True)

def laplacian_2d(u, dx):
    """Periodic 2D Laplacian via nearest-neighbour finite differences."""
    return (jnp.roll(u, 1, 0) + jnp.roll(u, -1, 0)
          + jnp.roll(u, 1, 1) + jnp.roll(u, -1, 1)
          - 4 * u) / dx**2

@jit
def gray_scott_step(state, dt, dx, D_u, D_v, F, k):
    U, V = state
    lap_U = laplacian_2d(U, dx)
    lap_V = laplacian_2d(V, dx)
    reaction = U * V**2
    dU = D_u * lap_U - reaction + F * (1.0 - U)
    dV = D_v * lap_V + reaction - (F + k) * V
    return (U + dt * dU, V + dt * dV)
```

### FitzHugh-Nagumo (Julia + MethodOfLines.jl)

Periodic 2D FitzHugh-Nagumo PDESystem with `MOLFiniteDifference` and `ROCK2`: `references/excitable-media-code.md`.

## Reaction-Diffusion on Graphs

Replace the spatial Laplacian with the **graph Laplacian** L = D_deg - A, where D_deg is the degree matrix and A the adjacency matrix. Turing instability on networks depends on the Laplacian eigenspectrum rather than continuous wavenumbers.

### Julia: RD on Watts-Strogatz Graph

```julia
using Graphs, DifferentialEquations, LinearAlgebra, Random
using OrdinaryDiffEqStabilizedRK   # ROCK2 lives in this sub-package
Random.seed!(0)  # explicit seed: graph rewiring and the initial noise below

g = watts_strogatz(100, 4, 0.3)  # 100 nodes, rewiring prob 0.3
A = Float64.(adjacency_matrix(g))
D_deg = Diagonal(vec(sum(A, dims=2)))
L = D_deg - A  # graph Laplacian

function rd_on_graph!(du, u, p, t)
    N = size(L, 1)
    U = @view u[1:N]; V = @view u[N+1:end]
    dU = @view du[1:N]; dV = @view du[N+1:end]
    LU = L * U; LV = L * V  # matrix products outside @. (dotting would broadcast L .* U)
    @. dU = -p.D_u * LU + U - U^3 - V
    @. dV = -p.D_v * LV + p.eps * (U - p.a * V - p.b)
end

u0 = vcat(0.01 * randn(100), zeros(100))
p = (D_u=1.0, D_v=10.0, eps=0.1, a=0.5, b=0.1)
prob = ODEProblem(rd_on_graph!, u0, (0.0, 200.0), p)
sol = solve(prob, ROCK2())
```

## Swift-Hohenberg Equation

The Swift-Hohenberg equation models pattern selection near onset:

```text
du/dt = r*u - (1 + nabla^2)^2 u + N(u)
```

where N(u) is typically a cubic nonlinearity (e.g., -u^3 or quadratic-cubic). The sign of the cubic coefficient sets sub- or supercritical onset (see History Dependence of Patterns).

### JAX: Pseudo-Spectral Semi-Implicit Step

```python
import jax
import jax.numpy as jnp
from jax import jit

jax.config.update("jax_enable_x64", True)

@jit
def swift_hohenberg_step(u_hat, dt, r, kx, ky):
    """Semi-implicit pseudo-spectral time step for Swift-Hohenberg."""
    k2 = kx**2 + ky**2
    linear_op = r - (1.0 - k2)**2  # linear part in Fourier space
    # Nonlinearity in physical space
    u = jnp.fft.irfft2(u_hat)
    nl = -u**3
    nl_hat = jnp.fft.rfft2(nl)
    # Semi-implicit: treat linear implicitly, nonlinear explicitly
    u_hat_new = (u_hat + dt * nl_hat) / (1.0 - dt * linear_op)
    return u_hat_new
```

## Spiral Waves

Spiral waves arise in excitable media (e.g., FitzHugh-Nagumo, Barkley model). The spiral **tip** is located at the intersection of the iso-contours u = u* and v = v* in physical space (thresholds chosen inside the excitable range).

### Tip Tracking via Contour Intersection

Contour-intersection tip finder (`skimage.measure.find_contours`): `references/excitable-media-code.md`.

## Amplitude Equations: Complex Ginzburg-Landau

Near onset of oscillatory instability, the envelope evolves under the Complex Ginzburg-Landau equation (CGLE):

```text
dA/dt = A + (1 + i*c1)*nabla^2 A - (1 + i*c2)|A|^2 A
```

### JAX: Pseudo-Spectral CGLE Step

```python
@jit
def cgle_step(A_hat, dt, c1, c2, k2):
    """Semi-implicit pseudo-spectral step for CGLE."""
    linear_coeff = 1.0 - (1.0 + 1j * c1) * k2
    A = jnp.fft.ifft2(A_hat)
    nl = -(1.0 + 1j * c2) * jnp.abs(A)**2 * A
    nl_hat = jnp.fft.fft2(nl)
    A_hat_new = (A_hat + dt * nl_hat) / (1.0 - dt * linear_coeff)
    return A_hat_new
```

## History Dependence of Patterns

- **Subcritical onset** (Swift-Hohenberg with `+b3 u^3 - u^5`, `b3 > 0`): flat and patterned states coexist for `-9 b3^2/40 < r < 0` (weakly nonlinear, 1D), so ramping `r` up and down traces a hysteresis loop. Measure it at several ramp rates and extrapolate to rate zero.
- **Wavelength is not unique:** stripes of wavenumber `1 + q` are Eckhaus-stable for `q^2 < r/12` (1D supercritical Swift-Hohenberg). The realised wavelength depends on the quench or ramp history and changes only through defect motion.
- **Phase separation (Cahn-Hilliard):** `sigma(k) = -M k^2 (f'' + kappa k^2)`; a deeper quench gives a finer initial scale. Diffusive coarsening `L ~ t^(1/3)` erases it unless gelation or a long-range term arrests it.

Derivations, a runnable 1D check and the ramp protocol: `references/hysteresis-and-phase-separation.md`.

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---------|---------|-----|
| CFL violation in explicit Euler | Blow-up after few steps | Use dt < dx^2 / (4 * D_max) or semi-implicit scheme |
| Insufficient grid resolution | Patterns merge or disappear | Ensure dx < pi / k_crit (Nyquist for critical mode) |
| Wrong diffusion ratio | No Turing patterns form | Verify D_v / D_u >> 1 and check instability criteria analytically |
| Aliasing in pseudo-spectral | Spurious high-k energy growth | Apply 2/3-rule dealiasing or exponential filter |
| Graph Laplacian sign convention | Diffusion amplifies instead of smooths | Ensure L = D_deg - A (positive semi-definite), flux term is -D * L * u |

## Checklist

- [ ] Verify Turing instability criteria analytically before running simulations (tr(J) < 0, det(J) > 0, diffusion ratio condition)
- [ ] Confirm grid resolution satisfies Nyquist: dx < pi / k_crit for the most unstable wavenumber
- [ ] Check CFL condition for explicit time-stepping: dt < dx^2 / (4 * D_max)
- [ ] Apply 2/3-rule dealiasing or exponential filter in pseudo-spectral methods
- [ ] Validate dispersion relation omega(k) identifies correct critical wavenumber k_crit
- [ ] Ensure graph Laplacian L = D_deg - A is positive semi-definite with lambda_1 = 0
- [ ] Verify spiral wave tip tracking uses contour intersection (not thresholding alone)
- [ ] Confirm amplitude equation coefficients (c1, c2 in CGLE) match the physical regime
- [ ] Test pattern persistence with longer integration times to rule out transient structures
- [ ] For subcritical onset, measure the hysteresis loop at several ramp rates and compare the fold with a long-time simulation or continuation

## Further reading in this skill

- `references/hysteresis-and-phase-separation.md`: subcritical Swift-Hohenberg and its fold, Eckhaus band, Cahn-Hilliard linear theory. Open it when a pattern's state depends on how it was reached.
- `references/excitable-media-code.md`: FitzHugh-Nagumo `MethodOfLines.jl` system and spiral-tip tracking code (moved out of this file).
