---
name: bifurcation-analysis
disable-model-invocation: true
description: Numerical continuation and bifurcation analysis. Covers codimension-1 (saddle-node, Hopf, pitchfork, period-doubling) and codimension-2 (Bogdanov-Takens, cusp, Bautin) bifurcations, normal forms, branch switching, and periodic orbit continuation. BifurcationKit.jl (Julia) is the primary continuation engine and AUTO-07p (Fortran) the alternative, with JAX vmap for parameter sweeps around critical points. Use when computing bifurcation diagrams, tracking steady-state branches, or identifying critical transitions in dynamical systems.
---

# Bifurcation Analysis

Numerical continuation and bifurcation detection with **BifurcationKit.jl**, with AUTO-07p (Fortran) as the alternative and JAX `vmap` for parameter sweeps around identified critical points.

---

## Expert Agents

For complex bifurcation problems requiring deep domain expertise, delegate to:

- **`nonlinear-dynamics-expert`**: Dynamical systems, bifurcation theory, normal forms, and codimension-2 unfoldings.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/nonlinear-dynamics-expert.md`
- **`julia-pro`**: Julia performance, type stability, and SciML ecosystem integration.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`

---

## BifurcationKit.jl Quick Start

The Julia blocks below run in order (checked with Julia 1.13.5 and BifurcationKit 0.9.1, 2026-12-23). Both test systems have closed-form answers, given in the comments: compare against them before trusting your own model.

```julia
using BifurcationKit, LinearAlgebra, Plots

# Define the vector field F(u, p) and its Jacobian
F(u, p) = [p.mu - u[1]^2 + p.alpha * u[2];
            u[1] - u[2]]

J(u, p) = [-2u[1] p.alpha; 1.0 -1.0]

# Initial guess and parameters
u0 = [0.0, 0.0]
params = (mu = 0.0, alpha = 0.5)   # u0 must satisfy F(u0, params) = 0; here u = (0, 0) at mu = 0
# This system has a fold at mu = -alpha^2/4 and no Hopf point; the Hopf examples use the Brusselator below.

# Build the bifurcation problem with parameter lens
prob = BifurcationProblem(F, u0, params, (@optic _.mu); J = J,
    record_from_solution = (x, p; k...) -> (u1 = x[1],))

# Continuation options
opts = ContinuationPar(
    p_min = -2.0, p_max = 2.0,
    ds = 0.01, dsmax = 0.05,
    max_steps = 1000,
    newton_options = NewtonPar(tol = 1e-10, max_iterations = 20),
    detect_bifurcation = 3,  # 0=off, 1=eigenvalues only, 2=detect, 3=locate by bisection
)

# Run continuation with pseudo-arclength (PALC); bothside takes a Val
br = continuation(prob, PALC(), opts; bothside = Val(true))

# Plot the bifurcation diagram
plot(br; plotfold = true, markersize = 4, legend = :topleft)
```

---

## Codimension-1 Bifurcations

| Type | Normal Form | Eigenvalue Signature |
|------|-------------|---------------------|
| **Saddle-Node (Fold)** | `du/dt = mu - u^2` | Real eigenvalue crosses 0 |
| **Transcritical** | `du/dt = mu*u - u^2` | Real eigenvalue crosses 0 (exchange of stability) |
| **Pitchfork** | `du/dt = mu*u - u^3` (Z2 symmetry) | Real eigenvalue crosses 0 (symmetric) |
| **Hopf** | `dz/dt = (mu + i*omega)*z - l1*|z|^2*z` | Complex conjugate pair crosses imaginary axis |
| **Period-Doubling** | Floquet multiplier = -1 | Floquet multiplier crosses -1 on unit circle |

Set `detect_bifurcation = 3` to have points located by bisection; period-doubling appears on periodic-orbit branches.

---

## Detecting Bifurcation Points

After continuation, iterate over detected special points:

```julia
for sp in br.specialpoint
    println("Type: $(sp.type), Parameter: $(sp.param), State: $(sp.x)")
    println("  Eigenvalues: ", br.eig[sp.idx].eigenvals)
end

# Index of the fold, used below (reported as :bp or :fold)
fold_index = findfirst(sp -> sp.type in (:bp, :fold), br.specialpoint)
```

---

## Normal Form Computation

Extract normal form coefficients for analytical classification:

```julia
nf_fold = get_normal_form(br, fold_index)
println("Quadratic coefficient b20 = ", nf_fold.nf.b20)   # nonzero: non-degenerate fold

# Brusselator: Hopf point at b = 1 + a^2, supercritical
B(u, p) = [p.a - (p.b + 1) * u[1] + u[1]^2 * u[2];
           p.b * u[1] - u[1]^2 * u[2]]
prob_b = BifurcationProblem(B, [1.0, 1.5], (a = 1.0, b = 1.5), (@optic _.b);
    record_from_solution = (x, p; k...) -> (u1 = x[1],))
opts_b = ContinuationPar(p_min = 0.5, p_max = 3.0, ds = 0.01, dsmax = 0.05,
    max_steps = 500, detect_bifurcation = 3, n_inversion = 8)
br_b = continuation(prob_b, PALC(), opts_b)
hopf_index = findfirst(sp -> sp.type == :hopf, br_b.specialpoint)

nf_hopf = get_normal_form(br_b, hopf_index)
println(nf_hopf.type)          # SuperCritical
println(real(nf_hopf.nf.b))    # < 0: supercritical (stable limit cycle)
```

---

## Codimension-2 Bifurcations

| Type | Unfolding | Local Codim-1 Curves |
|------|-----------|---------------------|
| **Bogdanov-Takens** | `du/dt = u2, du2/dt = mu1 + mu2*u - u^2 - u*u2` | Fold + Hopf + Homoclinic |
| **Cusp** | `du/dt = mu1 + mu2*u - u^3` | Two fold curves meeting tangentially |
| **Bautin** | `dz/dt = (mu1 + i*omega)*z + mu2*|z|^2*z - |z|^4*z` | Hopf + fold of limit cycles (l1 = 0) |
| **Zero-Hopf** | Three-dimensional center manifold (eigenvalues 0, +/- i*omega) | Fold + Hopf + Neimark-Sacker (torus) |

---

## Two-Parameter Continuation

Track codimension-1 bifurcation curves in two-parameter space. `p_min`/`p_max` then bound the second parameter:

```julia
# Hopf curve in (a, b); exact: b = 1 + a^2
br_hopf = continuation(br_b, hopf_index, (@optic _.a), opts_b;
    detect_codim2_bifurcation = 2,  # detect codim-2 on the curve
    update_minaug_every_step = 1,
    bdlinsolver = MatrixBLS(),
)
plot(br_hopf; vars = (:a, :b), label = "Hopf")

# Fold curve in (mu, alpha); exact: mu = -alpha^2/4
br_fold = continuation(br, fold_index, (@optic _.alpha), opts;
    detect_codim2_bifurcation = 2,
    bdlinsolver = MatrixBLS(),
)
plot(br_fold; vars = (:mu, :alpha), label = "Fold")
```

---

## Periodic Orbits from a Hopf Point

Pass a discretization (`Collocation` or `Trapeze(M = 50)`) to switch from the Hopf point to the periodic-orbit branch:

```julia
# The trivial Floquet exponent is zero only to discretization error. Adapt the mesh and keep
# tol_stability above that error, or a stable orbit is reported as unstable.
br_po = continuation(br_b, hopf_index,
    ContinuationPar(opts_b; max_steps = 40, tol_stability = 1e-6),
    Collocation(40, 4; meshadapt = true))   # 40 mesh intervals, degree 4

# Near the Hopf point the period is 2pi/a
plot(br_po; vars = (:param, :period), ylabel = "Period")
plot(br_po; vars = (:param, :max), ylabel = "Amplitude")
```

---

## Deflation for Multiple Equilibria

Find further equilibria at the same parameter value:

```julia
# u = (0, 0) is a known root at mu = 0; deflate it and start somewhere else
deflation_op = DeflationOperator(2, dot, 1.0, [[0.0, 0.0]])

sol = BifurcationKit.solve(re_make(prob; u0 = [1.0, 1.0]), deflation_op,
    NewtonPar(tol = 1e-10, max_iterations = 50))

if sol.converged
    push!(deflation_op, sol.u)  # here (0.5, 0.5); repeat to find more
end
```

---

## JAX Integration: Parameter Sweeps Around Critical Points

Once bifurcation points are identified in Julia, use JAX vmap for GPU-accelerated parameter sweeps:

```python
import jax
import jax.numpy as jnp
from functools import partial

jax.config.update("jax_enable_x64", True)

# System from Julia analysis (vectorized for JAX)
def F(u, mu, alpha=0.5):
    return jnp.array([mu - u[0]**2 + alpha * u[1],
                       u[0] - u[1]])

def jacobian_eigs(u1, alpha=0.5):
    """Eigenvalues at the equilibrium u = (u1, u1); F = 0 gives mu = u1**2 - alpha*u1."""
    mu = u1**2 - alpha * u1
    J = jax.jacobian(lambda u: F(u, mu, alpha))(jnp.array([u1, u1]))
    return jnp.linalg.eigvals(J)

# Sweep the equilibrium curve (both branches); the fold sits at u1 = alpha/2, mu = -alpha**2/4
u1_sweep = jnp.linspace(-0.5, 1.0, 1000)
eigs_sweep = jax.vmap(jacobian_eigs)(u1_sweep)

# Sign changes of the largest real part mark stability changes (here: the fold)
max_re = jnp.real(eigs_sweep).max(axis=1)
crossings = jnp.where(jnp.diff(jnp.sign(max_re)) != 0)[0]
```

---

## Python escape hatch

No production-grade pure-Python continuation package exists for PDE/codim-2 work. Options:

| Tool | Status | Notes |
|------|--------|-------|
| **BifurcationKit.jl** | **Recommended**, Julia | From Python through `pip install juliacall` (not run here) |
| **AUTO-07p** | Alternative, Fortran | Build from source; macOS/Linux only |
| **PyDSTool** | Unmaintained (~2019) | Broken on modern NumPy |

For parameter sweeps *around* known critical points (not continuation), use JAX `vmap` + eigenvalue analysis (see JAX Integration above).

### AUTO-07p minimal usage sketch

- Source: <https://github.com/auto-07p/auto-07p> — clone and run `./configure && make` (Fortran + Python toolchain required).
- Define the vector field in a Fortran file (`<name>.f90`) implementing `FUNC(NDIM, U, ICP, PAR, IJAC, F, DFDU, DFDP)`, plus a constants file `c.<name>` setting continuation parameters (`NDIM`, `IPS`, `ICP`, `NMX`, `DS`, ...).
- Drive it from AUTO's own Python shell (started via the `auto` command it installs): `run(name)` to run continuation, `plot(name)` to inspect the resulting branch diagram. (`auto(...)` is the shell's command-script runner, not a continuation call.)
- This is a sketch, not a full worked example — see the [AUTO-07p manual](https://github.com/auto-07p/auto-07p/tree/master/doc) for the FUNC signature and constants-file reference before porting a real model.

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---------|---------|-----|
| `bothside = true` | `MethodError` from `continuation` | Pass `bothside = Val(true)` |
| `bothside` omitted | Only half the branch computed | Pass `bothside = Val(true)` |
| `ds` too large | Missed bifurcation points, branch jumping | Start with `ds = 0.01`, reduce `dsmax` near critical points |
| `detect_bifurcation < 3` | Points not flagged, or not located precisely | Set `detect_bifurcation = 3` |
| Default `tol_stability` on periodic orbits | Stable orbit reported unstable | `meshadapt = true` and a larger `tol_stability` |
| Singular Jacobian at fold | Newton diverges near fold | Use PALC (pseudo-arclength) not natural parameter continuation |
| Incorrect lens for codim-2 | Wrong parameter varied in two-parameter continuation | Double-check `(@optic _.param_name)` matches the second parameter |

## Checklist

- [ ] Analytical Jacobian supplied, or omitted so that forward-mode AD is used
- [ ] `detect_bifurcation = 3`
- [ ] `bothside = Val(true)` for full branch
- [ ] `ds`/`dsmax` small enough near critical points
- [ ] Normal form validated (`nf.type` for Hopf criticality)
- [ ] `(@optic _.param)` lens targets correct parameter
- [ ] All `br.specialpoint` entries inspected
- [ ] Cross-validated with JAX vmap eigenvalue sweeps
