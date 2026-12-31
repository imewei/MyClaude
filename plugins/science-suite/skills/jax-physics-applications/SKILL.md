---
name: jax-physics-applications
disable-model-invocation: true
description: Physics simulations using JAX-based libraries (JAX-MD, JAX-CFD, PINNs). Use when implementing molecular dynamics, computational fluid dynamics, physics-informed neural networks with PDE constraints, quantum computing algorithms (VQE, QAOA), multi-physics coupling, or differentiable physics for gradient-based optimization.
---

# JAX Physics Applications

> **Precision.** Call `jax.config.update("jax_enable_x64", True)` before any array is created. Flax NNX layers default to `param_dtype=jnp.float32` even with x64 on: pass `param_dtype=jnp.float64` to each layer. `nnx.BatchNorm` creates its running mean and variance in float32 regardless: overwrite them after construction (`m.mean = nnx.BatchStat(jnp.zeros(n, jnp.float64))`, `m.var = nnx.BatchStat(jnp.ones(n, jnp.float64))`).

Differentiable physics simulations with JAX-MD, JAX-CFD, and PINNs.

## Expert Agent

For complex physics simulations, differentiable modeling, and multi-physics coupling, delegate to the expert agent:

- **`jax-pro`**: Unified specialist for Computational Physics (JAX-MD/CFD), PINNs, and differentiable simulations.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/jax-pro.md`
  - *Capabilities*: Molecular dynamics, Navier-Stokes solvers, neural ODEs, and physics-informed learning.

---

## Domain Selection

| Domain | Library | Use Case |
|--------|---------|----------|
| Molecular Dynamics | JAX-MD | Particles, polymers, materials |
| Computational Fluids | JAX-CFD | Navier-Stokes, turbulence |
| PDE Solving | PINNs (Flax) | Heat, wave, diffusion |
| Quantum Computing | Cirq/PennyLane | VQE, QAOA |

---

## Molecular Dynamics (JAX-MD)

The released `jax-md` 0.2.29 needs `jax<0.11`; [jax_md_advanced](references/jax_md_advanced.md) has the install line for JAX 0.12.1.

```python
import jax
import jax.numpy as jnp
from jax_md import space, energy, simulate, quantity

jax.config.update("jax_enable_x64", True)

# 1. Define simulation space
displacement_fn, shift_fn = space.periodic(10.0)

# 2. Define energy function
energy_fn = energy.lennard_jones_pair(displacement_fn, sigma=1.0, epsilon=1.0)

# 3. Initialize system
key = jax.random.PRNGKey(0)
grid = (jnp.arange(8) + 0.5) * 10.0 / 8  # 512 particles on a lattice; random positions overlap and overflow
R = jnp.stack(jnp.meshgrid(grid, grid, grid), axis=-1).reshape(-1, 3)

# 4. Create integrator (NVE ensemble)
init_fn, apply_fn = simulate.nve(energy_fn, shift_fn, dt=0.005)
state = init_fn(key, R, kT=1.0, mass=1.0)

# 5. Run simulation
@jax.jit
def step_fn(state):
    return apply_fn(state)

for _ in range(10000):
    state = step_fn(state)

# 6. Compute observables
kinetic_energy = quantity.kinetic_energy(momentum=state.momentum, mass=state.mass)
temperature = quantity.temperature(momentum=state.momentum, mass=state.mass)
```

**Validation**: Energy drift < 0.01%, momentum ≈ 0, RDF matches expected structure.

---

## Computational Fluids (JAX-CFD)

```python
import jax_cfd.base as cfd
import jax_cfd.spectral as spectral

# 1. Define grid
grid = cfd.grids.Grid((256, 256), domain=((0, 2*jnp.pi), (0, 2*jnp.pi)))

# 2. Initial vorticity (Taylor-Green vortex: u = sin x cos y, v = -cos x sin y -> w = 2 sin x sin y)
x, y = grid.mesh()
vorticity_hat = jnp.fft.rfftn(2 * jnp.sin(x) * jnp.sin(y))

# 3. Spectral Navier-Stokes step (vorticity in Fourier space; velocity is divergence-free by construction)
viscosity, dt = 1e-3, 0.001
ns2d = spectral.equations.NavierStokes2D(viscosity, grid, smooth=True)
step_fn = jax.jit(spectral.time_stepping.crank_nicolson_rk4(ns2d, dt))

# 4. Time integration
for step in range(10000):
    vorticity_hat = step_fn(vorticity_hat)
```

**Validation**: ∇·u = 0 (mass conservation), energy decay matches analytical solution.

---

## Physics-Informed Neural Networks

```python
import jax
import jax.numpy as jnp
import flax.nnx as nnx
import optax

jax.config.update("jax_enable_x64", True)

# Heat equation: ∂u/∂t = α ∇²u
class HeatPINN(nnx.Module):
    def __init__(self, *, rngs: nnx.Rngs):
        self.dense1 = nnx.Linear(2, 64, param_dtype=jnp.float64, rngs=rngs)
        self.dense2 = nnx.Linear(64, 64, param_dtype=jnp.float64, rngs=rngs)
        self.dense3 = nnx.Linear(64, 1, param_dtype=jnp.float64, rngs=rngs)

    def __call__(self, x, t):
        xt = jnp.stack([x, t], axis=-1)
        h = nnx.tanh(self.dense1(xt))
        h = nnx.tanh(self.dense2(h))
        return self.dense3(h)

def pinn_loss(model, x_pde, t_pde, x_bc, t_bc, x_ic, u_ic, alpha=0.01):
    def u_fn(x, t): return model(x, t)[0]  # scalar output (jax.grad needs a scalar); u_ic has shape (N,)

    # PDE residual: ∂u/∂t - α ∂²u/∂x² = 0
    u_t = jax.vmap(jax.grad(u_fn, argnums=1))(x_pde, t_pde)
    u_xx = jax.vmap(jax.grad(jax.grad(u_fn, argnums=0), argnums=0))(x_pde, t_pde)
    loss_pde = jnp.mean((u_t - alpha * u_xx) ** 2)

    # Boundary conditions: u(0,t) = u(L,t) = 0
    loss_bc = jnp.mean(jax.vmap(u_fn)(x_bc, t_bc) ** 2)

    # Initial condition
    loss_ic = jnp.mean((jax.vmap(u_fn)(x_ic, jnp.zeros_like(x_ic)) - u_ic) ** 2)

    return loss_pde + 100 * loss_bc + 100 * loss_ic

# Training
model = HeatPINN(rngs=nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)

for epoch in range(10000):
    loss, grads = nnx.value_and_grad(pinn_loss)(model, x_pde, t_pde, x_bc, t_bc, x_ic, u_ic)
    optimizer.update(model, grads)
```

**Validation**: PDE residual < 1e-4, BC error < 1e-5.

---

## Variational Quantum Eigensolver

```python
import cirq
import numpy as np
import optax

# H2 molecule ground state
def create_vqe_circuit(qubits, params):
    circuit = cirq.Circuit()
    for qubit in qubits:
        circuit.append(cirq.H(qubit))

    param_idx = 0
    for _ in range(3):  # Layers
        for qubit in qubits:
            circuit.append(cirq.ry(params[param_idx])(qubit))
            param_idx += 1
        for i in range(len(qubits) - 1):
            circuit.append(cirq.CNOT(qubits[i], qubits[i+1]))

    return circuit

H = h2_matrix  # (16, 16) Hermitian H2 qubit Hamiltonian, user-supplied (e.g. built with OpenFermion; this example is an unrestricted minimization: the ansatz does not conserve electron number and starts from |+>^4, so it converges toward the lowest eigenvalue over all sectors, which need not be the two-electron H2 ground state)

def compute_energy(params):  # Cirq is not JAX-traceable: no jax.jit / jax.grad on this function
    qubits = cirq.LineQubit.range(4)
    circuit = create_vqe_circuit(qubits, np.asarray(params))
    state = cirq.Simulator(dtype=np.complex128).simulate(circuit).final_state_vector
    return float(np.real(np.vdot(state, H @ state)))  # <psi|H|psi>

def parameter_shift_grad(params):  # exact for ry gates (each parameter used once)
    shift = lambda i, s: compute_energy(params.at[i].add(s))
    return jnp.array([(shift(i, jnp.pi / 2) - shift(i, -jnp.pi / 2)) / 2 for i in range(len(params))])

# Optimize
params = jax.random.normal(jax.random.PRNGKey(0), (12,)) * 0.1  # 3 layers x 4 qubits
optimizer = optax.adam(0.01)
opt_state = optimizer.init(params)

for step in range(1000):
    energy, grads = compute_energy(params), parameter_shift_grad(params)
    updates, opt_state = optimizer.update(grads, opt_state)
    params = optax.apply_updates(params, updates)
```

**Validation**: the variational energy is never below exact diagonalization of the same matrix; check that the gap (≥ 0) is within chemical accuracy (< 1.6 mHa). Compare like with like: this ansatz changes electron number, so the check is only meaningful with a number-preserving ansatz started from a two-electron state, compared with exact diagonalization in that sector; the example as written does not guarantee that.

---

## Parallel Physics Strategies

| Method | Implementation | Use Case |
|--------|----------------|----------|
| **Domain Decomposition** | `jax.sharding` Mesh | Large spatial grids (CFD/MD) |
| **Ensemble Parallel** | `jax.vmap` / `pmap` | Independent trajectories/replicas |
| **Operator Splitting** | Sequential steps | Pipelining physics solvers |
| **Distributed FFT** | `jax.experimental.mesh_utils` | Spectral methods on multi-node |

```python
import jax
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding
from jax.experimental import mesh_utils

jax.config.update("jax_enable_x64", True)

# Setup device mesh
devices = mesh_utils.create_device_mesh((8,))
mesh = Mesh(devices, axis_names=('data',))

# Shard particles across devices
sharding = NamedSharding(mesh, P('data'))
R_sharded = jax.device_put(R, sharding)

@jax.jit
def parallel_md_step(R):
    return md_step_fn(R)

for step in range(100000):
    R_sharded = parallel_md_step(R_sharded)
```

---

## Validation Checklist

| Domain | Checks |
|--------|--------|
| MD | Energy drift < 0.01%, momentum ≈ 0, RDF correct |
| CFD | ∇·u = 0, CFL < 1, energy decay matches |
| PINNs | PDE residual < 1e-4, BC satisfied |
| Quantum | Energy ≥ exact in the same sector, gap within tolerance, no barren plateaus |

---

## Delegation

| Delegate To | When |
|-------------|------|
| jax-pro | Core JAX transforms, memory optimization |
| neural-network-master | Novel PINN architectures |
| simulation-expert | LAMMPS/GROMACS integration |

---

## Bundled Files

Open the one the task needs; paths are relative to this file.

- API quick reference across the libraries: [api_reference](references/api_reference.md)
- By method: [jax_md_advanced](references/jax_md_advanced.md), [jax_cfd_advanced](references/jax_cfd_advanced.md), [pinns_advanced](references/pinns_advanced.md), [quantum_jax](references/quantum_jax.md)
- Before trusting a result: [physics_validation](references/physics_validation.md)
- Complete scripts in `scripts/`: `md_lennard_jones.py`, `cfd_taylor_green.py`, `pinn_heat_equation.py` (10,000 epochs, a few minutes on a CPU), `vqe_hydrogen.py`
- Text diagrams of workflows and multi-physics coupling, and a short checklist: `assets/`

## Checklist

- [ ] Select appropriate physics library (JAX-MD, JAX-CFD)
- [ ] Validate conservation laws (energy, mass, momentum)
- [ ] Use gradient checkpointing for long trajectories
- [ ] Enable multi-device sharding for large systems
- [ ] Verify PINN satisfies PDE and boundary conditions
- [ ] Profile with JAX profiler before scaling
