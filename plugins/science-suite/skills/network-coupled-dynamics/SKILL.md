---
name: network-coupled-dynamics
disable-model-invocation: true
description: Coupled dynamics on networks with NetworkDynamics.jl (Julia) and JAX sparse graph operations. Covers Kuramoto synchronization, master stability function, chimera states, epidemic models (SIR/SIS), graph Laplacian dynamics, synchronization order parameters, and adaptive networks (edge weights or bond strengths as slow variables, adaptation versus relaxation timescales, basins as stored memories, bifurcation view of memory capacity). Julia for small networks (<1K nodes), JAX for large-scale GPU simulation (>1K nodes). Use when modeling coupled oscillators on graphs, synchronization transitions, epidemic spreading, or a network model of an adaptive material. Learning rules go to physical-learning-systems; bond-exchange rheology to transient-networks-and-can.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Network-Coupled Dynamics

Coupled dynamics on networks: synchronization, epidemic spreading, and stability analysis.

## Expert Agents

For network-coupled dynamics tasks, delegate to the appropriate expert agent:

- **`nonlinear-dynamics-expert`**: Synchronization theory, bifurcation analysis, master stability function.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/nonlinear-dynamics-expert.md`
- **`julia-pro`**: NetworkDynamics.jl, Graphs.jl, DifferentialEquations.jl for small-to-medium networks.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`
- **`jax-pro`**: JAX sparse graph operations, GPU-accelerated large-scale network simulation.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/jax-pro.md`

## Graph Laplacian Construction

For the underlying spectral graph theory (Laplacian eigenvalues, algebraic connectivity, Fiedler vector), see `science-suite:graph-theory`.

### Julia (Graphs.jl)

```julia
using Graphs, LinearAlgebra, SparseArrays, Random
Random.seed!(0)                       # explicit seed for the random generators below (illustrative, not run)

# Standard topologies
g_er = erdos_renyi(N, p)              # random graph
g_ba = barabasi_albert(N, k)          # scale-free
g_ws = watts_strogatz(N, k, beta)     # small-world

# Adjacency and Laplacian matrices
A = adjacency_matrix(g_er)            # sparse adjacency
L = laplacian_matrix(g_er)            # L = D - A

# Weighted Laplacian from edge weights
function weighted_laplacian(g, weights::AbstractVector{<:Real})
    T = promote_type(Float64, eltype(weights))  # widens Float32, keeps AD duals and BigFloat
    n = nv(g)
    W = spzeros(T, n, n)
    for (i, e) in enumerate(edges(g))
        W[src(e), dst(e)] = weights[i]
        W[dst(e), src(e)] = weights[i]
    end
    D = spdiagm(vec(sum(W, dims=2)))
    return D - W
end
```

### JAX (Sparse BCOO)

Sparse-BCOO weighted Laplacian from an edge list (large networks): `references/kuramoto-chimera-epidemic-code.md`.

## Kuramoto Model

### Theory

Coupled phase oscillators on a network:

$$\dot{\theta}_i = \omega_i + \frac{K}{N} \sum_{j=1}^{N} A_{ij} \sin(\theta_j - \theta_i)$$

**Order parameter** measuring global synchronization:

$$R(t) = \left| \frac{1}{N} \sum_{j=1}^{N} e^{i\theta_j(t)} \right|$$

- R = 0: incoherent (phases uniformly distributed)
- R = 1: fully synchronized

**Critical coupling** for mean-field (all-to-all, Lorentzian g(w)):

$$K_c = \frac{2}{\pi \, g(0)}$$

where g(0) is the natural frequency distribution evaluated at the mean.

### Implementations

NetworkDynamics.jl (small networks) and JAX sparse-BCOO `lax.scan` (large networks, `vmap` over `K` for an `R(K)` sweep) code is in `references/kuramoto-chimera-epidemic-code.md`.

## Master Stability Function (MSF)

Determines stability of the synchronized state of identical, diffusively coupled units from the Laplacian spectrum together with the oscillator and coupling Jacobians.

1. **Laplacian eigenvalues**: Compute spectrum {lambda_k} of L, with lambda_1 = 0.
2. **Variational equation**: Linearize around the synchronized state:
   $$\dot{\xi}_k = [DF - \lambda_k \, \sigma \, DH] \, \xi_k$$
   where DF is the uncoupled Jacobian, DH the coupling function Jacobian, sigma the coupling strength. The minus sign follows from diffusive coupling with L = D - A (e.g. sigma * sum_j A_ij sin(theta_j - theta_i)).
3. **MSF**: The maximum Lyapunov exponent Lambda_max(alpha) as a function of alpha = sigma * lambda_k.
4. **Stability criterion**: Synchronization is stable iff Lambda_max(sigma * lambda_k) < 0 for all k >= 2.

```julia
using LinearAlgebra

function check_msf_stability(L, sigma, msf_func)
    issymmetric(L) || throw(ArgumentError("undirected networks only: a directed Laplacian needs the MSF at complex alpha"))
    eigvals_L = eigvals(Symmetric(Matrix(L)))  # real, ascending
    # Skip lambda_1 = 0; check k >= 2
    for k in 2:length(eigvals_L)
        alpha = sigma * eigvals_L[k]
        if msf_func(alpha) >= 0.0
            return false, k, alpha
        end
    end
    return true, -1, 0.0
end
```

## Chimera States

Coexistence of synchronized and desynchronized domains in identical oscillators.

### Local Order Parameter

$$R_j = \left| \frac{1}{2\delta+1} \sum_{|k-j| \le \delta} e^{i\theta_k} \right|$$

A bimodal distribution of R_j (one cluster near R ~ 1, another near R << 1) marks a chimera **candidate**. Confirm it by persistence over long integration and by spatially contiguous coherent and incoherent domains.

### Detection

Space-time heatmaps of `R_j` and bimodality detection code: `references/kuramoto-chimera-epidemic-code.md`.

## Epidemic Models on Networks

SIR vertex/edge code for NetworkDynamics.jl: `references/kuramoto-chimera-epidemic-code.md`.

### Basic Reproduction Number on Networks

SIR on a configuration-model (uncorrelated) graph has a sharp threshold in the per-edge transmissibility `T = beta/(beta + gamma)` (per-edge infection rate `beta`, exponential recovery at rate `gamma`):

$$T\,\frac{\langle k^2 \rangle - \langle k \rangle}{\langle k \rangle} > 1$$

where <k> and <k^2> are the first and second moments of the degree distribution (Newman 2002). The heterogeneous mean-field SIR form is `R_0 = (beta/gamma)(<k^2> - <k>)/<k>`. The SIS mean-field form `(beta/gamma) <k^2>/<k>` has no `- <k>` and is the wrong threshold for SIR. Scale-free graphs have diverging <k^2>, so the threshold vanishes. The quenched mean-field SIR code in the reference file has threshold `beta/gamma > 1/lambda_max(A)`, which none of these formulas reproduces.

## Adaptive Networks and Memory

Model an adaptive material as fast node dynamics `x_dot = F(x; w)` on slowly changing edge weights `w_dot_e = epsilon * Phi_e(w_e, x_i, x_j)`, a local rule; the bond-kinetics form is `w_dot_e = k_a (w_max - w_e) - k_d(f_e) w_e` with a load-dependent breakage rate. The ratio of `tau_x` (fast relaxation at frozen weights; `1/(sigma * lambda_2)` for diffusive coupling) to `tau_w = 1/epsilon` decides what the model means:

| Ratio | Verdict |
|---|---|
| `tau_w >> tau_x` | Memory lives in `w`; frozen-weight tools (MSF, basin counts) are valid |
| `tau_w ~ tau_x` | Analyse `(x, w)` jointly; frozen-weight results do not apply |
| `tau_w << tau_x` | Edges track the fast state; no memory beyond it |

- A stored memory is an attractor (basin) of the frozen-weight dynamics: write by changing `w`, read by relaxing from a probe that does not change `w`.
- Folds (saddle-nodes) bound memories: retention under noise grows as `exp(Delta V / D)`; relaxation slows as `(mu - mu_c)^(-1/2)` near a fold.
- Hopfield capacity (`P/N` about 0.138 for random patterns) is an analogy, not a material property. Hebbian rules need decay or bounds; physical bonds are symmetric.

Equations, the write/read/erase recipe and a runnable Hopfield example: `references/adaptive-networks-memory.md`. Learning rules (coupled and contrastive learning): `physical-learning-systems`.

## Ecosystem Selection

| Network Size | Recommended Stack | Rationale |
|-------------|-------------------|-----------|
| < 100 nodes | Julia (Graphs.jl + NetworkDynamics.jl) | Full symbolic access, interactive exploration |
| 100 -- 1K nodes | Julia (NetworkDynamics.jl + OrdinaryDiffEq) | Dense linear algebra still feasible, MSF analysis |
| 1K -- 100K nodes | JAX (BCOO sparse + lax.scan) | GPU parallelism, vmap parameter sweeps |
| > 100K nodes | JAX (multi-GPU pmap + sharded BCOO) | Distributed memory, batch coupling sweeps |

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---------|---------|-----|
| Non-connected graph | Isolated clusters never synchronize globally | Check `is_connected(g)` before simulation; use largest connected component |
| Wrong Laplacian sign convention | Dynamics diverge or damp incorrectly | Ensure L = D - A (positive semi-definite); verify lambda_1 = 0 |
| All-to-all coupling assumption | Mean-field K_c formula fails on sparse networks | Use network-specific MSF or numerical sweep for K_c |
| Finite-size effects | Order parameter R never reaches 0 (scales as 1/sqrt(N)) | Report R with finite-size correction; compare against R_null = 1/sqrt(N) |
| Chimera vs transient | Apparent chimera dissolves after long integration | Integrate for t > 1000/K; verify persistence with time-windowed R_local |
| MSF with fast edge adaptation | Wrong stability verdict | Use the frozen-weight MSF only for tau_w >> tau_x |

## Checklist

- [ ] Verify graph connectivity with `is_connected(g)` before running dynamics
- [ ] Confirm Laplacian sign convention: L = D - A (positive semi-definite, lambda_1 = 0)
- [ ] Check order parameter R against finite-size null R_null = 1/sqrt(N)
- [ ] Validate Kuramoto critical coupling K_c against mean-field prediction for the frequency distribution
- [ ] Ensure master stability function is evaluated for all Laplacian eigenvalues k >= 2
- [ ] Test chimera persistence by integrating for t > 1000/K with time-windowed local order parameter
- [ ] Verify bimodal distribution detection uses appropriate prominence threshold
- [ ] Use the SIR threshold `T (<k^2> - <k>)/<k> > 1`, `T = beta/(beta + gamma)`, for degree-heterogeneous graphs (not the SIS form)
- [ ] Use JAX sparse BCOO for networks >1K nodes to avoid dense memory overhead
- [ ] For adaptive networks, measure `tau_x` and `tau_w` before using frozen-weight analysis; check that the rule has decay or bounds

## Further reading in this skill

- `references/adaptive-networks-memory.md`: two-layer formulation, timescale ratio, basins and folds as memory, write/read/erase recipe. Open it for any network model of a material that adapts.
- `references/kuramoto-chimera-epidemic-code.md`: NetworkDynamics.jl and JAX implementations of Kuramoto, chimera detection and SIR (moved out of this file).
