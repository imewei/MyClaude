# Advanced JAX-MD Patterns

The blocks run in order as one program: later blocks use names from the setup block. Reduced Lennard-Jones units (σ = ε = m = k_B = 1) throughout.

The released `jax-md` 0.2.29 needs `jax<0.11`. For JAX 0.12.1, install a tested commit of its main branch (JAX 0.12.2 fails to import):

```bash
pip install "jax==0.12.1" "jax-md @ git+https://github.com/jax-md/jax-md@a279379b55110a9a9cb29957b9775ad7da8dbe90"
```

## Table of Contents
1. [Setup](#setup)
2. [Neighbor Lists for Large Systems](#neighbor-lists)
3. [Custom Potentials](#custom-potentials)
4. [Thermostats and Barostats](#thermostats-barostats)
5. [Coarse-Grained Models](#coarse-grained-models)

## Setup {#setup}

```python
import jax
import jax.numpy as jnp
import numpy as np
from jax_md import energy, quantity, simulate, space

jax.config.update("jax_enable_x64", True)

# 512 particles on a lattice. Uniform random positions overlap, and the LJ energy then overflows.
box = 10.0
grid = (jnp.arange(8) + 0.5) * box / 8
R = jnp.stack(jnp.meshgrid(grid, grid, grid), axis=-1).reshape(-1, 3)
key = jax.random.PRNGKey(0)

displacement_fn, shift_fn = space.periodic(box)
```

## Neighbor Lists for Large Systems {#neighbor-lists}

All pairs cost O(N²); a neighbor list brings this to O(N). `lennard_jones_neighbor_list` returns the list and the energy together, so both use the same cutoff.

```python
neighbor_fn, lj_nbr_energy = energy.lennard_jones_neighbor_list(
    displacement_fn,
    box,
    r_cutoff=2.5,
    dr_threshold=0.5,  # rebuild when a particle has moved more than half of this
    capacity_multiplier=1.25,  # spare room; raise it for dense or clustering systems
)
init_fn, apply_fn = simulate.nve(lj_nbr_energy, shift_fn, dt=0.005)

neighbors = neighbor_fn.allocate(R)  # allocate outside jit: it chooses array sizes
state = init_fn(key, R, kT=1.0, mass=1.0, neighbor=neighbors)


@jax.jit
def nve_steps(state, neighbors):
    def body(_, carry):
        state, neighbors = carry
        neighbors = neighbors.update(state.position)
        return apply_fn(state, neighbor=neighbors), neighbors

    return jax.lax.fori_loop(0, 100, body, (state, neighbors))


chunks = extra = 0
while chunks < 20:
    new_state, new_neighbors = nve_steps(state, neighbors)
    if new_neighbors.did_buffer_overflow:  # the result is wrong: enlarge the list and repeat the chunk
        extra += 16
        neighbors = neighbor_fn.allocate(state.position, extra_capacity=extra)
        continue
    state, neighbors, chunks = new_state, new_neighbors, chunks + 1
```

The list is built from a cell list automatically when the box holds at least three cells per side; `disable_cell_list=True` turns that off. JAX-MD has no separate cell-list energy functions.

## Custom Potentials {#custom-potentials}

An energy function takes positions and returns a scalar; forces come from `jax.grad`. Two rules keep the gradient finite:

- Leave out `i == j`. The distance there is 0 and its gradient is NaN, even when `jnp.where` drops the value afterwards. Index the pairs instead.
- When a term diverges at the cutoff, make the argument safe first and select the result second (see `v2`).

### Embedded Atom Method (EAM)

For metals: a pair term plus an embedding energy of the local electron density. The three functions are toy shapes, not a fitted element.

```python
def eam_energy(R, rho_fn, phi_fn, F_fn, displacement_fn):
    """E = Σᵢ F(ρᵢ) + Σ_{i<j} φ(rᵢⱼ), with ρᵢ = Σ_{j≠i} ρ(rᵢⱼ)"""
    n = R.shape[0]
    i, j = jnp.triu_indices(n, k=1)
    r = space.distance(jax.vmap(displacement_fn)(R[i], R[j]))
    rho_pair = rho_fn(r)
    rho = jnp.zeros(n).at[i].add(rho_pair).at[j].add(rho_pair)
    return jnp.sum(F_fn(rho)) + jnp.sum(phi_fn(r))


def eam_toy(R):
    return eam_energy(
        R,
        rho_fn=lambda r: jnp.exp(-3.0 * r),
        phi_fn=lambda r: jnp.exp(-2.0 * r) / r,
        F_fn=lambda rho: -jnp.sqrt(rho),
        displacement_fn=displacement_fn,
    )


eam_forces = -jax.grad(eam_toy)(R)
```

### Stillinger-Weber Potential

Three-body potential for silicon (Stillinger and Weber 1985; Å and eV). Both terms go smoothly to zero at `r = aσ`, with `a = 1.8`.

```python
def stillinger_weber_energy(R, displacement_fn, sigma=2.0951, epsilon=2.1683):
    A, B, a = 7.049556277, 0.6022245584, 1.80
    lam, gamma = 21.0, 1.20
    n = R.shape[0]

    def tail(x, strength):
        """exp(strength / (x - a)) inside the cutoff, 0 outside"""
        inside = x < a
        return jnp.where(inside, jnp.exp(strength / (jnp.where(inside, x, 0.0) - a)), 0.0)

    def v2(r):
        x = r / sigma
        return epsilon * A * (B * x**-4 - 1.0) * tail(x, 1.0)

    i, j = jnp.triu_indices(n, k=1)
    two_body = jnp.sum(v2(space.distance(jax.vmap(displacement_fn)(R[i], R[j]))))

    # Triplets (centre c, ends p < q). O(N³): for small cells only; use a neighbor list beyond a few hundred atoms.
    # NumPy, not jnp: the index lists depend only on n, and a boolean mask cannot be traced by jit.
    c, p, q = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    keep = (p < q) & (p != c) & (q != c)
    c, p, q = c[keep], p[keep], q[keep]
    dp = jax.vmap(displacement_fn)(R[p], R[c])
    dq = jax.vmap(displacement_fn)(R[q], R[c])
    rp, rq = space.distance(dp), space.distance(dq)
    cos_theta = jnp.sum(dp * dq, axis=-1) / (rp * rq)
    three_body = epsilon * lam * jnp.sum(
        (cos_theta + 1 / 3) ** 2 * tail(rp / sigma, gamma) * tail(rq / sigma, gamma)
    )
    return two_body + three_body


# Diamond silicon, one cubic cell repeated 2x2x2. Expected: -4.3366 eV per atom (= -2ε) at a = 5.431 Å.
a0 = 5.431
fcc = jnp.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
basis = jnp.concatenate([fcc, fcc + 0.25])
cells = jnp.stack(jnp.meshgrid(*[jnp.arange(2)] * 3), axis=-1).reshape(-1, 1, 3)
R_si = ((cells + basis).reshape(-1, 3)) * a0
si_displacement, _ = space.periodic(2 * a0)
energy_per_atom = stillinger_weber_energy(R_si, si_displacement) / len(R_si)
```

## Thermostats and Barostats {#thermostats-barostats}

```python
lj_energy = energy.lennard_jones_pair(displacement_fn)


def run(apply_fn, state, n_steps):
    return jax.lax.fori_loop(0, n_steps, lambda _, s: apply_fn(s), state)
```

### Nosé-Hoover Thermostat (NVT Ensemble)

Deterministic; keeps useful dynamics when `tau` is long compared with the collision time.

```python
init_fn, apply_fn = simulate.nvt_nose_hoover(lj_energy, shift_fn, dt=0.005, kT=1.0, tau=0.5)
nvt_state = run(apply_fn, init_fn(key, R, mass=1.0), 2000)
```

### Langevin Thermostat (Stochastic)

The state carries its own random key, so do not pass one per step. Friction changes the dynamics: do not read diffusion or relaxation times from a strongly damped run.

```python
init_fn, apply_fn = simulate.nvt_langevin(lj_energy, shift_fn, dt=0.005, kT=1.0, gamma=0.1)
langevin_state = run(apply_fn, init_fn(key, R, mass=1.0), 2000)
```

### Nosé-Hoover Barostat (NPT Ensemble)

The box changes, so positions are fractional (`periodic_general`) and the energy function must accept `box`.

```python
npt_displacement, npt_shift = space.periodic_general(box, fractional_coordinates=True)
npt_energy = energy.lennard_jones_pair(npt_displacement)
init_fn, apply_fn = simulate.npt_nose_hoover(npt_energy, npt_shift, dt=0.005, pressure=1.0, kT=1.0)
npt_state = init_fn(key, R / box, box=jnp.array(box), mass=1.0)


def pressure(state):
    ke = quantity.kinetic_energy(momentum=state.momentum, mass=state.mass)
    return quantity.pressure(npt_energy, state.position, simulate.npt_box(state), ke)


def sample(state, _):
    state = run(apply_fn, state, 10)
    return state, pressure(state)


npt_state = run(apply_fn, npt_state, 5000)  # equilibrate, then average
npt_state, pressures = jax.lax.scan(sample, npt_state, length=1000)
mean_pressure = pressures.mean()  # single values fluctuate widely; compare the mean with the target
```

## Coarse-Grained Models {#coarse-grained-models}

### Dissipative Particle Dynamics (DPD)

Soft repulsion plus pairwise friction and noise. Friction and noise act along the pair axis with equal and opposite force, so momentum is conserved, and `σ² = 2γkT` sets the temperature (Groot and Warren 1997).

```python
def dpd_forces(R, V, key, displacement_fn, dt, kT=1.0, a=25.0, gamma=4.5, rc=1.0):
    n = R.shape[0]
    i, j = jnp.triu_indices(n, k=1)  # one random number per pair
    d = jax.vmap(displacement_fn)(R[i], R[j])
    r = space.distance(d)
    e = d / r[:, None]
    w = jnp.where(r < rc, 1.0 - r / rc, 0.0)
    noise = jnp.sqrt(2 * gamma * kT / dt) * jax.random.normal(key, r.shape)
    friction = -gamma * w**2 * jnp.sum(e * (V[i] - V[j]), axis=-1)
    F = (a * w + friction + w * noise)[:, None] * e
    return jnp.zeros_like(R).at[i].add(F).at[j].add(-F)


def dpd_step(carry, key, displacement_fn, shift_fn, dt=0.02):
    """Groot-Warren modified velocity Verlet with λ = 1/2; m = 1"""
    R, V, F = carry
    R = shift_fn(R, V * dt + 0.5 * F * dt**2)
    F_new = dpd_forces(R, V + 0.5 * F * dt, key, displacement_fn, dt)
    V = V + 0.5 * (F + F_new) * dt
    return (R, V, F_new), jnp.mean(V**2)  # kT from equipartition


dpd_displacement, dpd_shift = space.periodic(4.0)  # density 3: 192 beads in a box of side 4
key, k1, k2 = jax.random.split(key, 3)
R_dpd = jax.random.uniform(k1, (192, 3)) * 4.0  # overlap is fine here: the repulsion is soft
start = (R_dpd, jnp.zeros_like(R_dpd), jnp.zeros_like(R_dpd))
(R_dpd, V_dpd, _), kT_history = jax.lax.scan(
    lambda c, k: dpd_step(c, k, dpd_displacement, dpd_shift), start, jax.random.split(k2, 4000)
)
dpd_kT = kT_history[1000:].mean()  # about 1.0; the excess grows with dt
```

### Typed Beads with Bonds and Angles

The form of MARTINI-style force fields: a type matrix for the non-bonded term, harmonic bonds, and cosine-harmonic angles. The numbers are placeholders. For published MARTINI parameters, exclusions and electrostatics, run GROMACS or OpenMM and use this form for differentiable or inverse problems.

```python
species = jnp.arange(len(R)) % 2
sigma_matrix = jnp.array([[1.0, 1.0], [1.0, 1.0]])
epsilon_matrix = jnp.array([[1.0, 0.5], [0.5, 1.0]])  # symmetric
nonbonded = energy.lennard_jones_pair(displacement_fn, species=species, sigma=sigma_matrix, epsilon=epsilon_matrix)


def bonded_energy(R, bonds, angles, r0=1.25, kb=100.0, theta0=jnp.pi, ka=25.0):
    disp = jax.vmap(displacement_fn)
    r = space.distance(disp(R[bonds[:, 0]], R[bonds[:, 1]]))
    u, v = disp(R[angles[:, 0]], R[angles[:, 1]]), disp(R[angles[:, 2]], R[angles[:, 1]])
    cos_theta = jnp.sum(u * v, axis=-1) / (space.distance(u) * space.distance(v))
    return jnp.sum(0.5 * kb * (r - r0) ** 2) + jnp.sum(0.5 * ka * (cos_theta - jnp.cos(theta0)) ** 2)


bonds = jnp.array([[0, 1], [1, 2]])  # each row: bead indices
angles = jnp.array([[0, 1, 2]])  # middle index is the vertex


def cg_energy(R):
    return nonbonded(R) + bonded_energy(R, bonds, angles)


cg_forces = -jax.grad(cg_energy)(R)
```

`nonbonded` still acts between bonded beads. Subtract those pairs if the force field excludes them.

### Adaptive Resolution (H-AdResS)

Mixes the two energies of each molecule: `E = Σ_m [w_m E_m^atomistic + (1 - w_m) E_m^CG]`. Both inputs are per molecule, so a system total does not work here.

```python
def resolution_weight(x, center, displacement_fn, r_inner, r_outer):
    """1 in the atomistic region, 0 in the coarse-grained region, smooth in between"""
    r = space.distance(jax.vmap(displacement_fn, (0, None))(x, center))  # nearest periodic image
    s = jnp.clip((r - r_inner) / (r_outer - r_inner), 0.0, 1.0)
    return 1.0 - 3 * s**2 + 2 * s**3


def h_adress_energy(R_com, e_atomistic, e_cg, center, displacement_fn, r_inner=2.0, r_outer=4.0):
    w = resolution_weight(R_com, center, displacement_fn, r_inner, r_outer)
    return jnp.sum(w * e_atomistic + (1 - w) * e_cg)
```

The gradient of `w` adds a drift force that pushes molecules through the transition region. Compensate it with a free-energy correction, and check that the density profile is flat. (Force-based AdResS interpolates forces instead; it conserves momentum but has no Hamiltonian.)

## Performance Tips

1. **Use a neighbor list** above about 1,000 particles
2. **Put many steps in one `jit`** with `lax.fori_loop` or `lax.scan`; a Python loop pays dispatch cost on every step
3. **Keep float64** (`jax_enable_x64`) for energy conservation and long runs; it costs speed on a GPU
4. **Profile memory** with `jax.profiler.save_device_memory_profile()` for large systems
5. **Run independent replicas** with `jax.vmap` on one device, or sharded over several

## Common Pitfalls

- **Neighbor list overflow**: `did_buffer_overflow` is the only sign; check it after every compiled chunk
- **Energy drift in NVE**: reduce `dt`, and call `neighbors.update` every step (it rebuilds once a particle has moved `dr_threshold / 2`). To update less often, raise `dr_threshold`
- **Thermostat oscillations**: increase `tau`
- **NaN forces**: look for `i == j` pairs, or a term that diverges at its cutoff
