---
name: stochastic-dynamics
disable-model-invocation: true
description: Model stochastic dynamics using master equations, Fokker-Planck, Langevin dynamics, the generalized Langevin equation (memory kernel, non-Markovian dynamics, Markovian embedding, Mori-Zwanzig), Green-Kubo transport theory, and jump-diffusion SDEs (dx = f dt + g dW + J dN). Use when simulating noise-driven systems, estimating a memory kernel from a trajectory, computing transport coefficients or the stress-relaxation modulus G(t), or simulating physics jump-diffusion SDEs (for biochemical reaction networks use catalyst-reactions). Rare-event rates go to rare-events-sampling; fluctuation theorems and entropy production to non-equilibrium-theory.
---

# Stochastic Dynamics & Transport

Stochastic processes and transport properties from microscopic dynamics.

## Expert Agent

For stochastic modeling, Langevin simulations, and rare event sampling, delegate to the expert agent:

- **`statistical-physicist`** or **`simulation-expert`**:
  - **`statistical-physicist`**: For theoretical framework, Fokker-Planck equations, and transport theory.
    - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`
  - **`simulation-expert`**: For numerical implementation of Langevin dynamics and rare event sampling.
    - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/simulation-expert.md`

## Framework Selection

| Framework | Use Case | Equation |
|-----------|----------|----------|
| Master Equation | Discrete states | dP_n/dt = Σ[W_{mn}P_m - W_{nm}P_n] |
| Fokker-Planck | Probability evolution | ∂P/∂t = -∂(μF·P)/∂x + D·∂²P/∂x² |
| Langevin | Stochastic trajectories | dx/dt = μF(x) + √(2D)ξ(t) |

## Gillespie Algorithm (Master Equation)

```python
rng = np.random.default_rng(0)  # explicit seed

def gillespie_step(propensities, rng):
    total_rate = sum(propensities)
    tau = rng.exponential(1/total_rate)
    reaction = rng.choice(len(propensities), p=np.asarray(propensities)/total_rate)
    return tau, reaction
```

## Langevin Dynamics

```python
def langevin_step(x, F, mu, D, dt, rng):
    # Euler-Maruyama integration
    return x + mu*F(x)*dt + np.sqrt(2*D*dt)*rng.standard_normal(np.shape(x))  # one draw per component
```

White noise: ⟨ξ(t)ξ(t')⟩ = δ(t-t')

## Green-Kubo Relations

| Property | Formula |
|----------|---------|
| Diffusion | D = (1/d) ∫₀^∞ ⟨v(t)·v(0)⟩ dt (d = spatial dimension) |
| Viscosity | η = (V/kT)∫₀^∞⟨σ_xy(t)σ_xy(0)⟩ dt (σ_xy: intensive stress component, kinetic + virial) |
| Thermal conductivity | κ = V/(d k_B T²) · ∫₀^∞⟨j_q(t)·j_q(0)⟩ dt (T² multiplies k_B; j_q: heat-flux density) |

**Einstein relations**: D = kT·μ (diffusion-mobility)

**Relaxation modulus**: liquid, G(t) = (V/kT)⟨σ_xy(t)σ_xy(0)⟩ and η = ∫₀^∞G dt (needs G → 0). Solid or permanent network
(NVT): G(t) = G_eq + C(t), C the connected autocorrelation (decays to 0), G_eq = μ_A − μ_F; the raw autocorrelation plateaus at the
quenched-stress variance, not at G_eq, and η is undefined. Formulas: `non-equilibrium-theory`
(`references/dissipation-and-fluctuation-relations.md`).

## Generalized Langevin equation (non-Markovian dynamics)

Projecting out fast variables gives memory (Mori-Zwanzig). For a tagged coordinate x (mass m) with potential of mean force W:

```text
m dv/dt = -W'(x) - ∫₀^t K(t-s) v(s) ds + F_R(t),     ⟨F_R(t)F_R(s)⟩ = kT K(|t-s|)
```

Assumes a stationary canonical bath and K independent of x. Markov limit: K = 2γδ(t), γ = ∫₀^∞K dt, D = kT/γ.
Markovian embedding: K(t) = Σ_k (γ_k/τ_k) e^(-t/τ_k) (γ_k ≥ 0) is exact with one auxiliary Ornstein-Uhlenbeck
variable per mode, dz_k = -(z_k + γ_k v)/τ_k dt + (√(2kTγ_k)/τ_k) dW_k, m dv/dt = -W' + Σ_k z_k. Estimate K(t)
from stationary force and velocity correlators with the second-kind Volterra equation
kT K(t) = ⟨F(t)F(0)⟩ − ∫₀^t K(s)⟨F(t−s)v(0)⟩ ds; the raw ⟨F(t)F(0)⟩ is not K(t). Do not use these on
aging, sheared or driven data without checking stationarity. Test whether memory is needed (implied-timescale
plateau, Chapman-Kolmogorov) before fitting one.

## Further reading in this skill

- `references/numerical-fokker-planck.md`: `py-pde` time-dependent example and DOLFINx notes.
- `references/gle-memory-kernels.md`: full GLE derivation and assumptions, Laplace-domain results, embedding, kernel
  estimation pitfalls, tracer-microrheology link, and a run-checked numpy example. Open it before fitting a kernel
  or building an embedded SDE.

## Rare Event Sampling

Method selection, rates and code: `rare-events-sampling`.

| Method | Approach |
|--------|----------|
| Forward Flux Sampling | Cross interfaces sequentially |
| Transition Path Sampling | Sample reactive trajectories |
| Metadynamics | History-dependent bias |

## Applications

| System | Method |
|--------|--------|
| Brownian motion | Langevin, overdamped |
| Chemical kinetics | Master equation, Gillespie |
| Polymer dynamics | Langevin (Rouse/Zimm) |
| Transport properties | Green-Kubo, NEMD |
| Glass / network relaxation | Stress autocorrelation G(t); GLE with memory kernel |

## JAX-accelerated Langevin pattern

Euler-Maruyama on a differentiable potential, vectorized across replicas for ensemble statistics. `jax.vmap` over the batch axis + `jax.lax.scan` over time gives a full GPU-utilizing loop in ~20 lines.

```python
import jax, jax.numpy as jnp, jax.random as jr

jax.config.update("jax_enable_x64", True)

def langevin_step(x, key, grad_U, dt, kT):
    force = -grad_U(x)
    noise = jr.normal(key, x.shape)
    return x + force * dt + jnp.sqrt(2 * kT * dt) * noise

def simulate_ensemble(U, x0, key, n_steps, dt, kT):
    grad_U = jax.grad(U)
    def body(carry, key_t):
        x = carry
        x = jax.vmap(lambda xi, k: langevin_step(xi, k, grad_U, dt, kT))(
            x, jr.split(key_t, x.shape[0]))
        return x, x
    keys = jr.split(key, n_steps)
    _, traj = jax.lax.scan(body, x0, keys)
    return traj                                   # (n_steps, n_replicas, d)
```

See `jax-physics-applications` for the thermostat/integrator catalog and `advanced-simulations` for the production MD stack.

## Numerical Fokker-Planck

When the state space is 1-2D (or 3D for simple geometries), solve the Fokker-Planck PDE directly rather than sampling its stationary distribution via Langevin. Two regimes: **time-dependent** propagation of P(x, t) and **stationary** solution via the zero-eigenvalue eigenvector of the generator.

### Tool selection

| Tool | Geometry | Use when |
|------|----------|----------|
| **`py-pde`** (Python) | Structured grids (Cartesian, cylindrical, spherical, polar) | Rapid prototyping of 1D/2D FP; define the operator as a `PDE` class with periodic / Dirichlet / Neumann / no-flux boundaries in a few lines |
| **`DOLFINx`** (Python, modern FEniCSx) | Unstructured FEM, arbitrary geometry | Irregular domain, spatially-varying drift/diffusion, or when you need mass-conserving flux BCs that a grid can't express |
| **`firedrake`** (Python) | Unstructured FEM, high-order | Same niche as DOLFINx; alternative form-language implementation |
| **`MethodOfLines.jl`** (Julia) | Structured grids | MOL discretization feeding into any DifferentialEquations.jl solver — stiff implicit integration comes free |
| **`Gridap.jl`** / **`Ferrite.jl`** (Julia) | Unstructured FEM | Julia-native FEM; pair with `DifferentialEquations.jl` for time integration |

### Time-dependent FP and irregular domains

Overdamped FP in 2D, `∂ₜP = -∇·(μF P) + D ∇²P`, with `F = -∇U`: define the operator as a `py-pde` `PDE` on a
`CartesianGrid` (structured grids), or use DOLFINx with implicit Euler and Lagrange elements (curved boundaries,
spatially varying drift/diffusion; `NonlinearProblem` + SNES for reactive terms). Worked `py-pde` and DOLFINx
snippets: `references/numerical-fokker-planck.md`. Full catalog: `numerical-methods-implementation`.

### Stationary distribution via the generator eigenproblem

Zero-eigenvalue eigenvector of `L†` (periodic or no-flux boundaries only; a mass-conserving `L†` is singular, so use a small
positive shift-invert `sigma` or replace one row by the normalization). Recipe and Julia pointers: `references/numerical-fokker-planck.md`.

### When to use FP-PDE vs Langevin ensemble

| Regime | Prefer |
|--------|--------|
| High dimension (≥ 4) | Langevin ensemble — FP PDE discretization scales as N^d |
| Want stationary distribution on a 1D/2D potential | Eigenproblem of `L†` — no time-to-equilibrium wait |
| Rare-event tails matter | Langevin + forward-flux sampling (see `rare-events-sampling`) |
| Committor / reaction-coordinate PDE | FP PDE with Dirichlet BCs on the two basins; DOLFINx is the right tool |
| Drift is learned from data | Langevin ensemble (grad via autodiff); see `bayesian-ude-workflow` for uncertainty

## Stochastic differential equations — library choices

| Library | Strengths | Integrator choices |
|---------|-----------|--------------------|
| **`diffrax`** (JAX) | AD-friendly, composes with NumPyro / Equinox / Optax; solvers implement the `AbstractSolver` protocol | `EulerHeun`, `ItoMilstein`, `StratonovichMilstein`, `SPaRK`, `SRA1`, `SlowRK` |
| **`DifferentialEquations.jl` / `StochasticDiffEq.jl`** | Largest SDE solver catalog in any language; adaptive strong/weak order control | `EM`, `SRIW1`, `SRA1`, `SOSRA`, `ImplicitEM`, `SKenCarp` (stiff) |
| **`sdeint`** (Python) | NumPy reference; no GPU | `itoEuler`, `itoSRI2`, `stratHeun`, `stratKP2iS` |
| **`torchsde`** | PyTorch-native for learned SDEs | `srk`, `reversible-heun`, `midpoint` |

See `sciml-and-diffeq` for the surrounding SciML ecosystem and `jax-diffeq-pro` for Diffrax integration with NumPyro likelihoods.

## Research applications

- **Rare events** — combine ensemble pattern with FFS or weighted ensemble (`rare-events-sampling`). BAR/Jarzynski free-energy: `non-equilibrium-theory`.
- **Learning drift from data** — fit U(x) with Lux/Equinox MLP; see `bayesian-ude-workflow` for uncertainty.
- **Jump-diffusion / PDMP** — physical jumps (stick-slip, Levy, regime switches) via `JumpProcesses.jl`. For **biochemical reaction networks** (mass-action, Gillespie SSA) route to `catalyst-reactions`.

## Best Practices

| Practice | Implementation |
|----------|----------------|
| Match timescales | Timestep << relaxation time |
| Overdamped limit | Use when inertia negligible |
| Convergence check | Integrate correlations sufficiently |
| Validate Einstein | Check D = kT·μ relation |
| Sample sufficiently | Long trajectories for statistics |

## Composition with neighboring skills

- SDE/ODE numerics → `sciml-and-diffeq`, `jax-diffeq-pro`
- Bayesian UDE posterior on drift → `bayesian-ude-workflow`, `bayesian-ude-jax`
- Rare-event samplers (WESTPA, OPS, milestoning, FFS) → `rare-events-sampling`
- Fluctuation theorems (Jarzynski/Crooks/BAR) → `non-equilibrium-theory`
- Chemical reaction jump processes → `catalyst-reactions`

## Checklist

- [ ] Appropriate framework selected
- [ ] Noise strength correctly parameterized
- [ ] Timestep small enough for stability
- [ ] Correlation functions converged
- [ ] Transport coefficients validated
- [ ] Einstein relations checked
