# Kuramoto, Chimera and Epidemic Code

Reference for **network-coupled-dynamics**: implementation code moved out of `SKILL.md` to keep the skill lean. Equations, the master stability function, definitions and pitfalls stay in `SKILL.md`.

> **[verify]** The Julia blocks use the older `ODEVertex` / `StaticEdge` / `network_dynamics` interface, believed to match NetworkDynamics.jl 0.8.x; later releases changed the API (version boundary from memory, not confirmed here). Pin `NetworkDynamics = "0.8"` or check the current documentation before running. All blocks are illustrative and were not run here, except the numpy snippet in the bimodal-detection section (run on synthetic data).

## Kuramoto on a graph: Julia (NetworkDynamics.jl)

```julia
using NetworkDynamics, OrdinaryDiffEq, Graphs, Statistics, Random
Random.seed!(0)   # explicit seed: graph rewiring and natural frequencies use the global RNG

function kuramoto_vertex!(dv, v, edges, p, t)
    omega = p[1]
    dv[1] = omega
    for e in edges
        dv[1] += e[1]  # sum coupling from edges
    end
end

function kuramoto_edge!(e, v_s, v_d, p, t)
    K = p[1]
    e[1] = K * sin(v_d[1] - v_s[1])
end

vert = ODEVertex(; f=kuramoto_vertex!, dim=1)
edge = StaticEdge(; f=kuramoto_edge!, dim=1, coupling=:antisymmetric)

g = watts_strogatz(100, 6, 0.3)
nd = network_dynamics(vert, edge, g)

# Natural frequencies from Lorentzian
omega = tan.(pi .* (rand(nv(g)) .- 0.5))
p_v = [(w,) for w in omega]
p_e = [(0.5,) for _ in edges(g)]

theta0 = 2pi .* rand(nv(g))
prob = ODEProblem(nd, theta0, (0.0, 50.0), (p_v, p_e))
sol = solve(prob, Tsit5(); saveat=0.1)

# Order parameter
R(theta) = abs(mean(exp.(im .* theta)))
R_t = [R(sol[:, i]) for i in 1:size(sol, 2)]
```

## Kuramoto on a graph: JAX (large-scale GPU)

```python
import jax
import jax.numpy as jnp
from functools import partial

@jax.jit
def kuramoto_rhs(theta, t, L_data, L_indices, K, omega):
    """Kuramoto RHS using sparse Laplacian coupling."""
    n = theta.shape[0]  # static under jit; a traced argument cannot set an array shape
    src, dst = L_indices[:, 0], L_indices[:, 1]
    coupling = jnp.zeros(n).at[src].add(
        K * jnp.sin(theta[dst] - theta[src]) * (-L_data[: len(src)])
    )
    return omega + coupling

def order_parameter(theta):
    """Global synchronization order parameter R(t)."""
    return jnp.abs(jnp.mean(jnp.exp(1j * theta)))

@partial(jax.jit, static_argnums=(4,))
def simulate_kuramoto(theta0, K, omega, L_sparse, n_steps, dt=0.01):
    """Integrate Kuramoto with lax.scan for GPU efficiency."""
    def step(theta, _):
        dtheta = kuramoto_rhs(theta, 0.0, L_sparse.data,
                              L_sparse.indices, K, omega)
        theta_new = theta + dt * dtheta
        R = order_parameter(theta_new)
        return theta_new, R
    final_theta, R_trace = jax.lax.scan(step, theta0, jnp.arange(n_steps))
    return final_theta, R_trace

# Sweep over coupling strengths with vmap
K_values = jnp.linspace(0.0, 5.0, 200)
sweep_fn = jax.vmap(lambda K: simulate_kuramoto(
    theta0, K, omega, L_sparse, 5000
)[1][-1])
R_final = sweep_fn(K_values)  # R vs K phase diagram
```

## Chimera detection and visualization (Julia)

```julia
using CairoMakie

function local_order_param(theta_matrix, delta)
    N, T = size(theta_matrix)
    R_local = zeros(N, T)
    for t in 1:T, j in 1:N
        neighbors = mod1.(j-delta:j+delta, N)
        R_local[j, t] = abs(mean(exp.(im .* theta_matrix[neighbors, t])))
    end
    return R_local
end

# Space-time heatmap of local order parameter
R_loc = local_order_param(theta_history, 5)
fig = Figure(size=(800, 400))
ax = Axis(fig[1,1]; xlabel="Time", ylabel="Oscillator index")
heatmap!(ax, R_loc; colormap=:viridis, colorrange=(0, 1))
Colorbar(fig[1,2]; colormap=:viridis, label="R_local")
save("chimera_spacetime.png", fig)
```

## Bimodal local-order-parameter detection (Python)

```python
import numpy as np
from scipy.signal import find_peaks

def detect_chimera(R_local_snapshot, prominence=0.3, bins=30):
    """Detect chimera by checking bimodality of local R distribution.

    The histogram range is fixed to [0, 1] (R_local is bounded); with the data
    range instead, a narrow unimodal sample is stretched over all bins and noise
    peaks appear. Peak counting is sample-size dependent: on synthetic data
    (600 oscillators, 200 seeds) a two-lobe sample was flagged 200/200, a narrow
    unimodal one 0/200 and a wide unimodal one (mean 0.6, sd 0.15) 16/200.
    """
    hist, _ = np.histogram(R_local_snapshot, bins=bins, range=(0.0, 1.0))
    peaks, _ = find_peaks(hist, prominence=prominence * hist.max())
    return len(peaks) >= 2  # bimodal => chimera candidate only; check persistence and spatial domains
```

## SIR with NetworkDynamics.jl

```julia
# Quenched mean-field SIR: node i is driven by the sum over neighbours j of A_ij * I_j, so the linearised
# growth rate is beta*lambda_max(A) - gamma and the threshold is beta/gamma > 1/lambda_max(A).
# Neither the configuration-model threshold T(<k^2> - <k>)/<k> > 1 nor the heterogeneous mean-field R_0
# in SKILL.md describes what this code reproduces.
function sir_vertex!(dv, v, edges, p, t)
    beta, gamma = p
    S, I, R = v[1], v[2], v[3]
    infection_pressure = sum(e[1] for e in edges; init=0.0)
    dv[1] = -beta * S * infection_pressure   # dS/dt
    dv[2] =  beta * S * infection_pressure - gamma * I  # dI/dt
    dv[3] =  gamma * I                       # dR/dt
end

function sir_edge!(e, v_s, v_d, p, t)
    e[1] = v_s[2]  # pass infected fraction of source
end

sir_v = ODEVertex(; f=sir_vertex!, dim=3)
sir_e = StaticEdge(; f=sir_edge!, dim=1, coupling=:directed)
```

## Weighted Laplacian: JAX (sparse BCOO)

```python
import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCOO

def build_sparse_laplacian(edge_list, weights, n_nodes):
    """Construct graph Laplacian as BCOO sparse matrix from edge list."""
    src, dst = edge_list[:, 0], edge_list[:, 1]
    # Off-diagonal: -w_{ij}
    indices = jnp.concatenate([
        jnp.stack([src, dst], axis=1),
        jnp.stack([dst, src], axis=1),
    ])
    off_diag = jnp.concatenate([-weights, -weights])
    # Diagonal: sum of incident weights
    deg = jnp.zeros(n_nodes).at[src].add(weights).at[dst].add(weights)
    diag_indices = jnp.stack([jnp.arange(n_nodes)] * 2, axis=1)
    all_indices = jnp.concatenate([indices, diag_indices])
    all_data = jnp.concatenate([off_diag, deg])
    return BCOO((all_data, all_indices), shape=(n_nodes, n_nodes))
```
