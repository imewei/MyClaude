---
name: active-matter
disable-model-invocation: true
description: Model active matter including self-propelled particles, flocking, pattern formation, and collective behavior. Use when simulating ABPs, Vicsek model, MIPS, reaction-diffusion systems, designing bio-inspired materials, or asking how active (nonequilibrium) driving relates to memory and adaptation. Cyclic-shear training and memory protocols go to physical-learning-systems; aging and rejuvenation to glass-and-collective-dynamics.
---

# Active Matter & Complex Systems

Model self-propelled particles, pattern formation, and collective behavior.

## Expert Agent

For simulating active matter systems, analyzing collective motion, and modeling non-equilibrium phase transitions, delegate to the expert agent:

- **`statistical-physicist`**: Unified specialist for Statistical Physics, Soft Matter, and Active Matter.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`
  - *Capabilities*: Active Brownian Particles (ABP) simulation, MIPS analysis, and topological defect tracking.

## Active Matter Models

| Model | Dynamics | Application |
|-------|----------|-------------|
| Active Brownian Particles | dr/dt = v₀n̂ + √(2D)ξ | Colloids, bacteria |
| Vicsek | θ_i(t+1) = ⟨θ⟩ + noise | Flocking, swarms |
| MIPS | Activity → phase separation | Bacterial colonies |
| Toner-Tu | Hydrodynamic active fluids | 2D flocking order |

## Active Brownian Particles

```python
import numpy as np

rng = np.random.default_rng(0)

def abp_step(r, theta, v0, Dr, Dt, dt):
    r = r + v0 * np.array([np.cos(theta), np.sin(theta)]) * dt     # new array: `r +=` would overwrite stored frames
    r = r + np.sqrt(2*Dt*dt) * rng.standard_normal(2)
    theta = theta + np.sqrt(2*Dr*dt) * rng.standard_normal()
    return r, theta
```

**Parameters**: v₀ (propulsion), D_r (rotational diffusion), D_t (translational diffusion)

**Check**: in 2D, `MSD(t) = 4 D_t t + (2v₀²/D_r)[t − (1 − e^(−D_r t))/D_r]`, so the long-time diffusivity is `D_eff = D_t + v₀²/(2D_r)`. A vectorised version of this update reproduced the formula within 1% (20,000 particles, seed 0).

### JAX-accelerated ensemble ABP

For production active-matter simulation (thousands of particles, many replicas), vectorize across the particle axis with `jax.vmap` and scan over time with `jax.lax.scan`:

```python
# illustrative, not run
import jax, jax.numpy as jnp, jax.random as jr
jax.config.update("jax_enable_x64", True)              # default is float32

def abp_step(state, key, v0, Dt, Dr, dt):
    r, theta = state                                   # (N, 2), (N,)
    k1, k2 = jr.split(key)
    fwd = v0 * jnp.stack([jnp.cos(theta), jnp.sin(theta)], -1)
    r = r + fwd * dt + jnp.sqrt(2 * Dt * dt) * jr.normal(k1, r.shape)
    theta = theta + jnp.sqrt(2 * Dr * dt) * jr.normal(k2, theta.shape)
    return (r, theta), r                               # carry, emit positions

def simulate_abp(N, T, key, v0, Dt, Dr, dt, L):
    k0, k1, k_scan = jr.split(key, 3)                  # separate key for time stepping
    r0 = jr.uniform(k0, (N, 2), minval=0.0, maxval=L)
    theta0 = jr.uniform(k1, (N,), minval=0.0, maxval=2 * jnp.pi)
    keys = jr.split(k_scan, T)
    _, traj = jax.lax.scan(lambda s, k: abp_step(s, k, v0, Dt, Dr, dt), (r0, theta0), keys)
    return traj                                        # (T, N, 2)
```

`jax.vmap` this across a replica axis to run independent ensembles on one GPU; see `stochastic-dynamics` for the Langevin base pattern.

## Pattern Formation

### Reaction-Diffusion (Turing)

```text
∂u/∂t = D_u∇²u + f(u,v)
∂v/∂t = D_v∇²v + g(u,v)
```

| Condition | Pattern |
|-----------|---------|
| D_u ≠ D_v | Necessary for a Turing instability, not sufficient: needs a kinetics-stable homogeneous steady state with an unstable mode at nonzero wavenumber |
| Specific kinetics | Spots, stripes, labyrinths |

### FitzHugh-Nagumo

```text
∂u/∂t = D∇²u + u(u-a)(1-u) - v
∂v/∂t = ε(u - γv)
```

Produces: Traveling waves, spirals, excitable media

## Collective Behavior

### Boids Rules (Swarm Dynamics)

1. **Cohesion**: Move toward center of mass
2. **Alignment**: Match neighbors' velocity
3. **Separation**: Avoid collisions

### Chemotaxis (Keller-Segel)

```text
∂ρ/∂t = D∇²ρ - χ∇·(ρ∇c)
```

Applications: Cell aggregation, wound healing

## Computational Methods

| Method | Use Case |
|--------|----------|
| Agent-based | Discrete particles, interactions |
| Continuum PDE | Large-scale patterns |
| Spectral methods | Periodic domains |
| Adaptive mesh | Sharp interfaces |

## Materials Applications

| Application | Principle |
|-------------|-----------|
| Active metamaterials | Self-propelling structures |
| Bio-inspired materials | Artificial cilia, self-healing |
| Microfluidic control | Bacteria-driven mixing |
| Swarm robotics | Collective decision-making |

## Nonequilibrium Driving, Memory & Adaptation (Scope Boundary)

This skill covers units that convert internal energy into motion (ABPs, Vicsek, MIPS, active gels). What connects to memory and physical learning, and what does not:

- **Driving as a protocol.** Activity acts as athermal agitation. `D_eff` above gives a scale to compare with thermal annealing, but an effective temperature is a heuristic that fails when statistics are non-Boltzmann. Active forces can anneal or rejuvenate dense glassy or jammed systems (established in simulation); using activity to write a retrievable memory in a soft network is an open question.
- **Cyclic shear is driven, not active.** Oscillatory-shear training, return-point memory, and Kovacs protocols are in `science-suite:physical-learning-systems`; aging kinetics in `science-suite:glass-and-collective-dynamics`.
- **Learning rules assume an energy.** Coupled learning and equilibrium propagation need one energy minimised by the state and reciprocal couplings. Self-propulsion and non-reciprocal interactions break this, so those rules do not apply as written; learning in active or non-reciprocal networks is open.
- **Adaptation in active systems** (chemotactic sensitivity that adapts to the ambient signal, as in Barkai-Leibler-type models of bacterial chemotaxis; the Keller-Segel model above has no adaptation) is feedback control of a driven system. It is physical learning only if the material's own structure stores the change. The same test separates homeostatic materials, whose chemo-mechanical feedback loop regulates a set point without external control (He et al., Nature 487, 214, 2012), from materials that learn. Machine-learning "active learning" (query selection) is a different subject: `science-suite:machine-learning`.

## Best Practices

| Practice | Implementation |
|----------|----------------|
| Choose appropriate model | ABP for particles, PDE for continuum |
| Validate phase behavior | Check for MIPS, flocking transitions |
| Scale correctly | Match length/time scales to physics |
| Test collective emergence | Verify order parameters |

---

## Python / JAX ↔ Julia ecosystem map

| Role | Python / JAX | Julia |
|---|---|---|
| Active-particle MD (production GPU) | **`HOOMD-blue`** with `hoomd.md.force.Active`; **`ESPResSo`**; **`LAMMPS`** `fix propel/self` (sets a force, so v₀ = f/γ) with `fix brownian` | `Molly.jl` (pure Julia, GPU via CUDA.jl); `LAMMPS.jl` wrapper |
| Lattice Vicsek / run-and-tumble models | hand-rolled with **`numba`** or **`jax`** (`jax.lax.scan` over spins) | hand-rolled with `StaticArrays` + `KernelAbstractions.jl` |
| Order parameters & defect tracking | **`freud.order.Nematic`**, **`freud.order.Hexatic`**, **`scikit-image`** topological-defect tracking | via `freud` through `PythonCall`; or hand-rolled nearest-neighbor Q_l |
| MIPS detection / cluster analysis | **`freud.cluster.Cluster`**, **`scipy.spatial.cKDTree`** | `NearestNeighbors.jl` + hand-rolled connected-components |
| Reaction-diffusion / pattern PDEs | **`py-pde`**, **`fipy`** | `MethodOfLines.jl` + `DifferentialEquations.jl` (symbolic PDE pipeline; see `neural-pde`) |
| Bayesian inference of activity / self-propulsion rate | NumPyro on JAX ABP trajectories | Turing.jl + `StochasticDiffEq`; see `bayesian-ude-workflow` for the hybrid approach |

> **Stay in Julia** when the active-matter system is coupled to a symbolic reaction-diffusion PDE (MTK + MethodOfLines pipeline) or when the workflow shares the session with SciML sensitivity analysis for activity-parameter inference. **Drop to HOOMD-blue / ESPResSo / LAMMPS** for production GPU-accelerated particle MD with established force-field libraries, established visualization pipelines (OVITO), and the full `freud` analysis ecosystem downstream. The JAX ABP pattern above is the right call when you need a tight differentiable loop (learning self-propulsion from data, Bayesian activity inference) rather than conventional simulation throughput.

## Checklist

- [ ] Model selection matches physics
- [ ] Parameters in realistic regime
- [ ] Phase behavior characterized
- [ ] Collective order measured
- [ ] Boundary conditions appropriate
- [ ] Time scales resolved

See also: [stimuli-responsive-autonomous-materials](../stimuli-responsive-autonomous-materials/SKILL.md) (self-oscillating gels and fuel- or light-driven materials).
