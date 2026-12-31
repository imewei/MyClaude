# Kuramoto, Chimera and Epidemic Code

Reference for **network-coupled-dynamics**: implementation code moved out of `SKILL.md` to keep the skill lean. Equations, the master stability function, definitions and pitfalls stay in `SKILL.md`.

> **[verify]** The Julia graph blocks (Kuramoto, SIR) use the `VertexModel` / `EdgeModel` / `Network` interface; the older `ODEVertex` / `network_dynamics` one is gone. Their right-hand sides were checked against dense adjacency-matrix formulas. The other blocks are illustrative and were not run here, except the numpy snippet in the bimodal-detection section (run on synthetic data).

## Kuramoto on a graph: Julia (NetworkDynamics.jl)

```julia
using NetworkDynamics, OrdinaryDiffEq, Graphs, Statistics, Random
rng = Xoshiro(0)   # explicit seed: graph rewiring, natural frequencies, initial phases

# The edge output is the flow into the destination; AntiSymmetric hands the source its negative
function kuramoto_edge!(e_dst, θ_src, θ_dst, (K,), t)
    e_dst[1] = K * sin(θ_src[1] - θ_dst[1])
end

function kuramoto_vertex!(dθ, θ, esum, (ω,), t)   # esum: sum of the incident edge outputs
    dθ[1] = ω + esum[1]
end

vertex = VertexModel(; f = kuramoto_vertex!, g = StateMask(1:1), sym = [:θ], psym = [:ω])
edge = EdgeModel(; g = AntiSymmetric(kuramoto_edge!), outsym = [:flow], psym = [:K])

g = watts_strogatz(100, 6, 0.3; rng)
nw = Network(g, vertex, edge)

s0 = NWState(nw)
s0.v[:, :θ] = 2π .* rand(rng, nv(g))
s0.p.v[:, :ω] = tan.(π .* (rand(rng, nv(g)) .- 0.5))   # Lorentzian natural frequencies
s0.p.e[:, :K] .= 0.5

prob = ODEProblem(nw, uflat(s0), (0.0, 50.0), pflat(s0.p))
sol = solve(prob, Tsit5(); saveat = 0.1)

theta_history = Array(sol)                                  # N × T: one state per vertex
R_t = [abs(mean(cis, θ)) for θ in eachcol(theta_history)]   # order parameter
```

## Kuramoto on a graph: JAX (large-scale GPU)

```python
import jax
import jax.numpy as jnp
from functools import partial

jax.config.update("jax_enable_x64", True)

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
heatmap!(ax, permutedims(R_loc); colormap=:viridis, colorrange=(0, 1))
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
    (600 oscillators, 200 seeds) a two-lobe sample was flagged 200/200, also with
    the coherent lobe at R = 1, a synchronous or narrow unimodal one 0/200 and a
    wide unimodal one (mean 0.6, sd 0.15) 7/200.
    """
    hist, _ = np.histogram(R_local_snapshot, bins=bins, range=(0.0, 1.0))
    hist = np.pad(np.sqrt(hist), 1)  # pad: find_peaks ignores edge bins (R = 1); sqrt: keeps the broad lobe visible
    peaks, _ = find_peaks(hist, prominence=prominence * hist.max())
    return len(peaks) >= 2  # bimodal => chimera candidate only; check persistence and spatial domains
```

## SIR with NetworkDynamics.jl

```julia
# Quenched mean-field SIR: node i is driven by the sum over neighbours j of A_ij * I_j, so the linearised
# growth rate is beta*lambda_max(A) - gamma and the threshold is beta/gamma > 1/lambda_max(A).
# Neither the configuration-model threshold T(<k^2> - <k>)/<k> > 1 nor the heterogeneous mean-field R_0
# in SKILL.md describes what this code reproduces.
using NetworkDynamics, OrdinaryDiffEq, Graphs, Random

function sir_vertex!(dv, v, esum, (β, γ), t)
    S, I, R = v
    pressure = esum[1]                  # Σ_j A_ij I_j
    dv[1] = -β * S * pressure           # dS/dt
    dv[2] =  β * S * pressure - γ * I   # dI/dt
    dv[3] =  γ * I                      # dR/dt
end

function sir_edge!(e_dst, v_src, v_dst, p, t)
    e_dst[1] = v_src[1]                 # infected fraction of the source (the vertex output)
end

sir_v = VertexModel(; f = sir_vertex!, g = StateMask(2:2), sym = [:S, :I, :R], psym = [:β, :γ])
sir_e = EdgeModel(; g = Directed(sir_edge!), outsym = [:I_src])

# Directed edges carry one way only: an undirected contact graph needs one edge in each direction
contacts = SimpleDiGraph(watts_strogatz(100, 6, 0.3; rng = Xoshiro(0)))
nw = Network(contacts, sir_v, sir_e)

s0 = NWState(nw)
s0.v[:, :S] .= 1.0
s0.v[:, :I] .= 0.0
s0.v[:, :R] .= 0.0
s0.v[1, :S] = 0.99
s0.v[1, :I] = 0.01
s0.p.v[:, :β] .= 0.3
s0.p.v[:, :γ] .= 0.5

prob = ODEProblem(nw, uflat(s0), (0.0, 50.0), pflat(s0.p))
sol = solve(prob, Tsit5())
I_t = reduce(hcat, sol[vidxs(nw, :, :I)])   # N × T infected fractions
```

## Weighted Laplacian: JAX (sparse BCOO)

```python
import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCOO

jax.config.update("jax_enable_x64", True)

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
