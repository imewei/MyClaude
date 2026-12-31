# Advanced JAX-CFD Patterns

The blocks run in order (tested with `jax-cfd` 0.2.1 and JAX 0.8). `jax_cfd` holds three solvers: `jax_cfd.base` (finite volumes on a
staggered grid), `jax_cfd.collocated` (not covered here) and `jax_cfd.spectral` (periodic boxes). It covers incompressible flow on uniform grids. It has no compressible solver, no
interface tracking and no adaptive mesh refinement; the compressible and immersed-boundary blocks below are plain JAX.

Fields are `GridVariable` objects that carry their offset on the cell and their boundary condition, so operators take the field alone:
`cfd.finite_differences.divergence(v)`, not `divergence(v, grid)`.

## Incompressible Flow, Checked Against Taylor-Green

```python
import jax
import jax.numpy as jnp
import jax_cfd.base as cfd

jax.config.update("jax_enable_x64", True)

fd = cfd.finite_differences
nu, dt = 0.05, 5e-3
grid = cfd.grids.Grid((64, 64), domain=((0, 2 * jnp.pi), (0, 2 * jnp.pi)))
periodic = cfd.boundaries.periodic_boundary_conditions(2)


def taylor_green(t):
    """Exact solution; component i lives on the faces normal to axis i."""
    decay = jnp.exp(-2 * nu * t)
    xu, yu = grid.mesh(offset=(1, 0.5))
    xv, yv = grid.mesh(offset=(0.5, 1))
    arrays = (jnp.cos(xu) * jnp.sin(yu) * decay, -jnp.sin(xv) * jnp.cos(yv) * decay)
    return cfd.initial_conditions.wrap_variables(arrays, grid, (periodic, periodic))


step = cfd.equations.semi_implicit_navier_stokes(density=1.0, viscosity=nu, dt=dt, grid=grid)
v = jax.jit(cfd.funcutils.repeated(step, 200))(taylor_green(0.0))

error = max(float(jnp.abs(a.data - b.data).max()) for a, b in zip(v, taylor_green(200 * dt)))
assert error < 2e-3
assert float(jnp.abs(fd.divergence(v).data).max()) < 1e-10  # mass conservation
```

The time step must satisfy both `cfd.equations.stable_time_step(max_velocity, max_courant_number, nu, grid)` and the accuracy needed.

## Large Eddy Simulation (Smagorinsky)

`subgrid_models` builds the strain rate, the filter width and the eddy viscosity `(cs * delta)**2 * |S|` at the right offsets.

```python
from jax_cfd.base import subgrid_models

# jax-cfd 0.2.1 still calls aliases that JAX removed in 0.6
for name in ("tree_flatten", "tree_leaves", "tree_map", "tree_structure", "tree_unflatten"):
    setattr(jax, name, getattr(jax.tree_util, name))

v0 = cfd.initial_conditions.filtered_velocity_field(jax.random.PRNGKey(0), grid, maximum_velocity=2.0, peak_wavenumber=4)
les_step = subgrid_models.explicit_smagorinsky_navier_stokes(
    dt=dt, cs=0.2, forcing=None, density=1.0, viscosity=1e-3, grid=grid
)
dns_step = cfd.equations.semi_implicit_navier_stokes(density=1.0, viscosity=1e-3, dt=dt, grid=grid)


def kinetic_energy(v):
    return 0.5 * sum(float(jnp.mean(u.data**2)) for u in v)


les = jax.jit(cfd.funcutils.repeated(les_step, 200))(v0)
dns = jax.jit(cfd.funcutils.repeated(dns_step, 200))(v0)
assert kinetic_energy(les) < kinetic_energy(dns) < kinetic_energy(v0)  # the model removes extra energy
```

## Scalar and Volume-Fraction Transport

`advect_van_leer` limits the flux, so a volume fraction stays in [0, 1] (up to round-off) and its total is conserved. It still smears the
interface over a few cells. For a sharp interface use a dedicated volume-of-fluid or level-set code.

```python
xc, yc = grid.mesh()
disk = ((xc - jnp.pi) ** 2 + (yc - jnp.pi / 2) ** 2 < 0.6**2).astype(jnp.float64)
alpha0 = cfd.grids.GridVariable(cfd.grids.GridArray(disk, grid.cell_center, grid), periodic)
carrier = taylor_green(0.0)


@jax.jit
def transport(alpha, _):
    tendency = cfd.advection.advect_van_leer(alpha, carrier, dt)
    return alpha.bc.impose_bc(alpha.array + dt * tendency), None


alpha, _ = jax.lax.scan(transport, alpha0, length=400)
assert abs(float(alpha.data.sum() / alpha0.data.sum()) - 1) < 1e-10
assert -1e-8 < float(alpha.data.min()) and float(alpha.data.max()) < 1 + 1e-8
```

## Spectral Poisson Solve

The k = 0 eigenvalue is zero. Dividing by it turns the whole field into NaN, so set that mode to zero (the solution then has zero mean).
`grid.rfft_mesh()` returns frequencies in cycles per unit length: multiply by 2π.

```python
@jax.jit
def poisson(rhs):
    kx, ky = grid.rfft_mesh()
    k2 = (2 * jnp.pi) ** 2 * (kx**2 + ky**2)
    k2_safe = jnp.where(k2 == 0, 1.0, k2)
    return jnp.fft.irfftn(jnp.where(k2 == 0, 0.0, -jnp.fft.rfftn(rhs) / k2_safe), s=rhs.shape)


exact = jnp.sin(2 * xc) * jnp.cos(3 * yc)
assert float(jnp.abs(poisson(-13 * exact) - exact).max()) < 1e-12
```

## Compressible Euler with Shock Capturing (plain JAX)

A minimal second-order scheme: minmod-limited reconstruction, HLL flux, SSP-RK2. The check is the Sod shock tube, whose exact densities
are 0.4263 left of the contact and 0.2656 right of it.

```python
GAMMA = 1.4


def primitive(U):
    rho, mom, E = U
    u = mom / rho
    return jnp.stack([rho, u, (GAMMA - 1) * (E - 0.5 * rho * u**2)])


def conserved(W):
    rho, u, p = W
    return jnp.stack([rho, rho * u, p / (GAMMA - 1) + 0.5 * rho * u**2])


def flux(W):
    rho, u, p = W
    E = p / (GAMMA - 1) + 0.5 * rho * u**2
    return jnp.stack([rho * u, rho * u**2 + p, (E + p) * u])  # the energy flux is (E + p) u


def hll(WL, WR):
    cL, cR = jnp.sqrt(GAMMA * WL[2] / WL[0]), jnp.sqrt(GAMMA * WR[2] / WR[0])
    sL = jnp.minimum(jnp.minimum(WL[1] - cL, WR[1] - cR), 0.0)
    sR = jnp.maximum(jnp.maximum(WL[1] + cL, WR[1] + cR), 0.0)
    return (sR * flux(WL) - sL * flux(WR) + sL * sR * (conserved(WR) - conserved(WL))) / (sR - sL)


def minmod(a, b):
    return jnp.where(a * b > 0, jnp.sign(a) * jnp.minimum(jnp.abs(a), jnp.abs(b)), 0.0)


def euler_rhs(U, dx):
    W = jnp.pad(primitive(U), ((0, 0), (2, 2)), mode="edge")  # outflow boundaries
    slope = minmod(W[:, 1:-1] - W[:, :-2], W[:, 2:] - W[:, 1:-1])
    center = W[:, 1:-1]
    F = hll((center + 0.5 * slope)[:, :-1], (center - 0.5 * slope)[:, 1:])
    return -(F[:, 1:] - F[:, :-1]) / dx


n = 800
dx, dt_euler = 1.0 / n, 0.4 / n / 2.2  # CFL 0.4; the fastest wave of the Sod problem is about 2.2
xs = (jnp.arange(n) + 0.5) * dx
sod = conserved(jnp.where(xs < 0.5, jnp.array([[1.0], [0.0], [1.0]]), jnp.array([[0.125], [0.0], [0.1]])))


@jax.jit
def euler_step(U, _):
    U1 = U + dt_euler * euler_rhs(U, dx)
    return 0.5 * (U + U1 + dt_euler * euler_rhs(U1, dx)), None


U, _ = jax.lax.scan(euler_step, sod, length=round(0.2 / dt_euler))
rho = primitive(U)[0]
assert abs(float(rho[int(0.60 * n)]) - 0.4263) < 2e-3
assert abs(float(rho[int(0.75 * n)]) - 0.2656) < 2e-3
```

## Immersed Boundary Method (plain JAX)

Interpolation and spreading use the same regularized delta function (Peskin's 4-point kernel). Its weights sum to one, so spreading
conserves the total force and interpolation reproduces a uniform flow.

```python
h = 2 * jnp.pi / 64


def peskin(r):
    r = jnp.abs(r)
    inner = (3 - 2 * r + jnp.sqrt(jnp.maximum(1 + 4 * r - 4 * r**2, 0.0))) / 8
    outer = (5 - 2 * r - jnp.sqrt(jnp.maximum(-7 + 12 * r - 4 * r**2, 0.0))) / 8
    return jnp.where(r < 1, inner, jnp.where(r < 2, outer, 0.0))


def weights(points, xg, yg):
    """(n_points, nx, ny) kernel weights on a periodic box of side 2*pi."""
    wrap = lambda d: (d + jnp.pi) % (2 * jnp.pi) - jnp.pi
    dx = wrap(points[:, 0, None, None] - xg) / h
    dy = wrap(points[:, 1, None, None] - yg) / h
    return peskin(dx) * peskin(dy)


def interpolate(field, w):
    return jnp.einsum("pij,ij->p", w, field)


def spread(force, w):
    """Force per point -> force density on the grid."""
    return jnp.einsum("p,pij->ij", force, w) / h**2


theta = jnp.linspace(0, 2 * jnp.pi, 100, endpoint=False)
points = jnp.stack([jnp.pi + jnp.cos(theta), jnp.pi + jnp.sin(theta)], axis=-1)
w = weights(points, xc, yc)
assert jnp.allclose(interpolate(jnp.ones_like(xc), w), 1.0)
assert abs(float(spread(jnp.cos(theta) + 0.3, w).sum() * h**2) - 30.0) < 1e-10
```

For no-slip, apply the direct-forcing density `spread((u_target - interpolate(u, w)) * ds * h / dt, w)` before the pressure projection, with
`ds` the spacing of the boundary points (about `h`). On a staggered grid compute separate weights for each velocity component from
`grid.mesh(offset)`.

## Memory: Checkpoint the Time Loop

Reverse-mode differentiation stores every step. Checkpointing inner segments of a scan cuts memory from O(steps) to about
O(sqrt(steps)) for one extra forward pass.

```python
def rollout_loss(v0, outer=10, inner=10):
    segment = jax.checkpoint(cfd.funcutils.repeated(step, inner))
    final, _ = jax.lax.scan(lambda v, _: (segment(v), None), v0, length=outer)
    return sum(jnp.sum(u.data**2) for u in final)


gradient = jax.grad(rollout_loss)(taylor_green(0.0))
assert all(bool(jnp.isfinite(g.data).all()) for g in gradient)
```

## Validation Checklist

- Taylor-Green error falls by about 4 when the grid spacing halves and `dt` falls by 4 (second order in space, first order in time). At a fixed
  `dt = 5e-3` it stops falling at 128 cells, and 256 cells are unstable.
- `divergence(v)` stays at round-off after each projection.
- Without forcing, kinetic energy decays, and for Taylor-Green it follows `exp(-4 * nu * t)`.
- Channel flow (`cfd.boundaries.channel_flow_boundary_conditions(2)`) relaxes to the parabolic profile.
