# JAX Physics Applications API Quick Reference

Quick reference for key functions and modules in JAX-MD, JAX-CFD, and quantum computing libraries.

## JAX-MD API

### Core Modules
```python
import jax
import jax.numpy as jnp
from jax_md import space, energy, simulate, quantity, partition  # jax-md 0.2.29 needs jax<0.11; newer JAX: see jax_md_advanced.md

jax.config.update("jax_enable_x64", True)
```

### space - Spatial Functions

**Displacement and Shifting:**
```python
# Periodic boundary conditions
displacement_fn, shift_fn = space.periodic(10.0)

# Free boundary conditions
displacement_fn, shift_fn = space.free()

# Distance calculation
r = space.distance(displacement_fn(R1, R2))

# Start from a lattice: random points overlap, and the LJ energy then overflows
grid = (jnp.arange(8) + 0.5) * 10.0 / 8
R = jnp.stack(jnp.meshgrid(grid, grid, grid), axis=-1).reshape(-1, 3)
```

### energy - Potential Energy Functions

**Pair Potentials:**
```python
# Lennard-Jones potential
energy_fn = energy.lennard_jones_pair(
    displacement_fn,
    species=None,      # Optional species array
    sigma=1.0,         # Distance parameter
    epsilon=1.0        # Energy parameter
)

# Soft sphere potential
energy_fn = energy.soft_sphere_pair(
    displacement_fn,
    sigma=1.0,
    epsilon=1.0,
    alpha=2.0          # Exponent
)
```

**Neighbor Lists:**
```python
# Returns the list and the matching energy together
neighbor_fn, nbr_energy_fn = energy.lennard_jones_neighbor_list(
    displacement_fn,
    10.0,                       # Box size
    sigma=1.0,
    epsilon=1.0,
    r_cutoff=2.5,               # Interaction cutoff
    dr_threshold=0.5,           # Rebuild threshold
    capacity_multiplier=1.25    # Extra capacity
)

neighbors = neighbor_fn.allocate(R)   # outside jit
neighbors = neighbors.update(R)       # inside jit; then check neighbors.did_buffer_overflow
energy_val = nbr_energy_fn(R, neighbor=neighbors)

# For a custom potential, the list alone:
neighbor_fn = partition.neighbor_list(displacement_fn, 10.0, r_cutoff=2.5, dr_threshold=0.5)
```

### simulate - Time Integration

**NVE Ensemble (Microcanonical):**
```python
init_fn, apply_fn = simulate.nve(
    energy_fn,
    shift_fn,
    dt=0.005           # Timestep
)

state = init_fn(key, R, kT=1.0, mass=1.0)  # kT draws the initial velocities
state = apply_fn(state)  # Single step
```

**NVT Ensemble (Nose-Hoover Thermostat):**
```python
init_fn, apply_fn = simulate.nvt_nose_hoover(
    energy_fn,
    shift_fn,
    dt=0.005,
    kT=1.0,            # Target temperature
    tau=0.5            # Thermostat time constant
)
```

**NVT Ensemble (Langevin Dynamics):**
```python
init_fn, apply_fn = simulate.nvt_langevin(
    energy_fn,
    shift_fn,
    dt=0.005,
    kT=1.0,
    gamma=0.1          # Friction coefficient
)
```

**NPT Ensemble (Nose-Hoover Thermostat and Barostat):**
```python
# The box changes: positions are fractional and the energy accepts `box`
displacement_fn, shift_fn = space.periodic_general(10.0, fractional_coordinates=True)
energy_fn = energy.lennard_jones_pair(displacement_fn)
init_fn, apply_fn = simulate.npt_nose_hoover(
    energy_fn,
    shift_fn,
    dt=0.005,
    kT=1.0,
    pressure=1.0,
    thermostat_kwargs={"tau": 0.5},  # Time constants
    barostat_kwargs={"tau": 5.0}
)
state = init_fn(key, R / 10.0, box=jax.numpy.array(10.0), mass=1.0)
box = simulate.npt_box(state)
```

### quantity - Observable Calculations

```python
# Kinetic energy
KE = quantity.kinetic_energy(momentum=state.momentum, mass=state.mass)

# Temperature
T = quantity.temperature(momentum=state.momentum, mass=state.mass)

# Pressure (energy_fn must accept `box`, as in the NPT example)
P = quantity.pressure(energy_fn, state.position, box, KE)

# Stress tensor
stress = quantity.stress(energy_fn, state.position, box, mass=state.mass, velocity=state.velocity)
```

---

## JAX-CFD API

### Core Modules
```python
import jax
import jax.numpy as jnp
import jax_cfd.base as cfd
import jax_cfd.spectral as spectral

jax.config.update("jax_enable_x64", True)
```

### grids - Computational Grid

```python
# 2D grid
grid = cfd.grids.Grid((64, 64), domain=((0, 2 * jnp.pi), (0, 2 * jnp.pi)))
x, y = grid.mesh()                  # cell centers; grid.mesh(offset=(1, 0.5)) gives the x-faces
dx, dy = grid.step

# 3D grid
grid3 = cfd.grids.Grid((16, 16, 16), domain=((0, 1), (0, 1), (0, 1)))
```

### Fields, Boundary Conditions and Operators

A `GridVariable` carries its grid, offset and boundary condition, so the operators do not take a grid argument.

```python
periodic = cfd.boundaries.periodic_boundary_conditions(ndim=2)
velocity = cfd.initial_conditions.filtered_velocity_field(jax.random.PRNGKey(0), grid, maximum_velocity=1.0)
scalar = cfd.grids.GridVariable(cfd.grids.GridArray(jnp.sin(x), grid.cell_center, grid), periodic)

div = cfd.finite_differences.divergence(velocity)           # div u
grad = cfd.finite_differences.central_difference(scalar)    # tuple of d(phi)/dx_i
lap = cfd.finite_differences.laplacian(scalar)              # Laplacian of phi
tendency = cfd.advection.advect_van_leer(scalar, velocity, dt=1e-3)  # -div(u phi)
```

### Time Stepping

```python
step = cfd.equations.semi_implicit_navier_stokes(density=1.0, viscosity=1e-2, dt=1e-3, grid=grid)
velocity = jax.jit(cfd.funcutils.repeated(step, 10))(velocity)   # advection, diffusion, pressure projection
velocity = cfd.pressure.projection(velocity)                     # the projection alone
```

### spectral - Periodic Boxes

```python
ns2d = spectral.equations.NavierStokes2D(1e-3, grid, smooth=True)
spectral_step = jax.jit(spectral.time_stepping.crank_nicolson_rk4(ns2d, 1e-3))
vorticity_hat = spectral_step(jnp.fft.rfftn(2 * jnp.sin(x) * jnp.sin(y)))   # state: rfft of the vorticity

kx, ky = grid.rfft_mesh()   # cycles per unit length; multiply by 2*pi for wavenumbers
```

See `jax_cfd_advanced.md` for large eddy simulation, a Poisson solve and validation.

---

## Flax NNX API (for PINNs)

### Module Definition

```python
import jax
import jax.numpy as jnp
import flax.nnx as nnx

jax.config.update("jax_enable_x64", True)

class MyModel(nnx.Module):
    def __init__(self, *, rngs: nnx.Rngs):
        self.dense1 = nnx.Linear(input_dim, hidden_dim, param_dtype=jnp.float64, rngs=rngs)
        self.dense2 = nnx.Linear(hidden_dim, output_dim, param_dtype=jnp.float64, rngs=rngs)

    def __call__(self, x):
        x = nnx.relu(self.dense1(x))
        x = self.dense2(x)
        return x

# Instantiate
model = MyModel(rngs=nnx.Rngs(0))
```

### Common Layers

```python
# Linear layer
layer = nnx.Linear(in_features, out_features, param_dtype=jnp.float64, rngs=rngs)

# Convolution
layer = nnx.Conv(in_features, out_features, kernel_size=(3, 3), param_dtype=jnp.float64, rngs=rngs)

# Dropout
layer = nnx.Dropout(rate=0.1, rngs=rngs)

# Batch normalization
layer = nnx.BatchNorm(num_features, param_dtype=jnp.float64, rngs=rngs)
layer.mean = nnx.BatchStat(jnp.zeros(num_features, jnp.float64))
layer.var = nnx.BatchStat(jnp.ones(num_features, jnp.float64))
```

### Activations

```python
# Common activations
x = nnx.relu(x)
x = nnx.tanh(x)
x = nnx.sigmoid(x)
x = nnx.softmax(x)
x = nnx.gelu(x)
```

### Optimization

```python
import optax

# Create optimizer
optimizer = nnx.Optimizer(model, optax.adam(learning_rate=1e-3), wrt=nnx.Param)

# Training step
loss, grads = nnx.value_and_grad(loss_fn)(model, inputs, targets)
optimizer.update(model, grads)
```

---

## Optax API (Optimizers)

### Common Optimizers

```python
import optax

# Adam optimizer
optimizer = optax.adam(learning_rate=1e-3)

# SGD with momentum
optimizer = optax.sgd(learning_rate=0.01, momentum=0.9)

# AdamW (Adam with weight decay)
optimizer = optax.adamw(learning_rate=1e-3, weight_decay=1e-4)

# Lion optimizer
optimizer = optax.lion(learning_rate=1e-4)
```

### Learning Rate Schedules

```python
# Exponential decay
schedule = optax.exponential_decay(
    init_value=1e-3,
    transition_steps=1000,
    decay_rate=0.96
)

# Cosine decay
schedule = optax.cosine_decay_schedule(
    init_value=1e-3,
    decay_steps=10000
)

# Warmup + cosine decay
schedule = optax.warmup_cosine_decay_schedule(
    init_value=0.0,
    peak_value=1e-3,
    warmup_steps=1000,
    decay_steps=10000
)

# Use schedule with optimizer
optimizer = optax.adam(learning_rate=schedule)
```

### Gradient Transformations

```python
# Gradient clipping
optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adam(1e-3)
)

# Gradient accumulation
optimizer = optax.MultiSteps(
    optax.adam(1e-3),
    every_k_schedule=4
)
```

---

## Diffrax API (Differential Equations)

### ODE Solvers

```python
import diffrax

# Define ODE: dy/dt = f(t, y, args)
def vector_field(t, y, args):
    return -y  # Exponential decay

# Solve ODE
solution = diffrax.diffeqsolve(
    diffrax.ODETerm(vector_field),
    solver=diffrax.Dopri5(),      # Runge-Kutta 4(5)
    t0=0.0,
    t1=10.0,
    dt0=0.1,
    y0=jnp.array([1.0]),
    saveat=diffrax.SaveAt(ts=jnp.linspace(0, 10, 100))
)

# Access results
times = solution.ts
values = solution.ys
```

### Common Solvers

```python
# Explicit methods
solver = diffrax.Euler()           # Forward Euler (1st order)
solver = diffrax.Heun()            # Heun's method (2nd order)
solver = diffrax.Dopri5()          # Dormand-Prince 4(5)
solver = diffrax.Tsit5()           # Tsitouras 4(5)

# Implicit methods (for stiff problems)
solver = diffrax.ImplicitEuler()
solver = diffrax.Kvaerno5()

# SDE solvers (stochastic differential equations)
solver = diffrax.EulerHeun()       # Euler-Heun for SDEs
```

---

## Quantum Computing APIs

### Cirq (Google)

```python
import cirq
import numpy as np

# Create qubits
qubits = cirq.LineQubit.range(4)

# Build circuit
circuit = cirq.Circuit()
circuit.append(cirq.H(qubits[0]))                    # Hadamard
circuit.append(cirq.CNOT(qubits[0], qubits[1]))     # CNOT
circuit.append(cirq.ry(0.5)(qubits[2]))             # Ry rotation
circuit.append(cirq.rz(0.3)(qubits[3]))             # Rz rotation

# Simulate
simulator = cirq.Simulator(dtype=np.complex128)  # the default is complex64
result = simulator.simulate(circuit)
state_vector = result.final_state_vector
```

### PennyLane (Xanadu)

```python
import pennylane as qml

# Define device
dev = qml.device('default.qubit', wires=4)

# Define quantum function
@qml.qnode(dev, interface='jax')
def circuit(params):
    qml.RY(params[0], wires=0)
    qml.RZ(params[1], wires=1)
    qml.CNOT(wires=[0, 1])
    return qml.expval(qml.PauliZ(0))

# Compute expectation value (differentiable)
params = jnp.array([0.5, 0.3])
expectation = circuit(params)

# Compute gradient with JAX
gradient = jax.grad(circuit)(params)
```

---

## Common Patterns

### JAX Transformations for Physics

```python
import jax

jax.config.update("jax_enable_x64", True)

# JIT compilation
@jax.jit
def md_step(state):
    return apply_fn(state)

# Automatic differentiation
energy_fn = lambda R: compute_energy(R)
force_fn = lambda R: -jax.grad(energy_fn)(R)  # Forces = -∇E

# Vectorization
distances = jax.vmap(lambda R1, R2: space.distance(displacement_fn(R1, R2)))

# Parallelization
@jax.pmap
def parallel_md_step(state_per_device):
    return md_step(state_per_device)
```

### Device Sharding

```python
import jax
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding
from jax.experimental import mesh_utils

jax.config.update("jax_enable_x64", True)

# Create device mesh
devices = mesh_utils.create_device_mesh((8,))
mesh = Mesh(devices, axis_names=('data',))

# Shard data
sharding = NamedSharding(mesh, P('data'))
R_sharded = jax.device_put(R, sharding)
```

---

## Further Documentation

For complete API documentation, see:
- **JAX-MD**: https://github.com/google/jax-md
- **JAX-CFD**: https://github.com/google/jax-cfd
- **Flax**: https://flax.readthedocs.io/
- **Optax**: https://optax.readthedocs.io/
- **Diffrax**: https://docs.kidger.site/diffrax/
- **Cirq**: https://quantumai.google/cirq
- **PennyLane**: https://pennylane.ai/
