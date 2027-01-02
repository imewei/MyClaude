---
name: sciml-modern-stack
disable-model-invocation: true
description: Modern Julia SciML stack with Lux.jl neural networks, SciMLSensitivity.jl adjoint/forward sensitivity, Universal Differential Equations (UDEs), UncertaintyQuantification.jl, and DeepEquilibriumNetworks.jl. Use when building neural ODEs, performing sensitivity analysis, quantifying uncertainty, or combining physics with ML in Julia SciML workflows.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Modern SciML Stack

> **⚠️ FROZEN (2026-04-02):** This skill is at 78% context budget. Do not add new content — create separate skills for new SciML topics instead.

Build scientific machine learning workflows with Lux.jl explicit-parameter neural networks and SciMLSensitivity.jl automatic differentiation through differential equation solvers. This stack replaces Flux-based SciML patterns with composable, AD-friendly components.

---

## Expert Agent

Delegate to **julia-pro** for implementation, debugging, and architecture decisions involving this stack.

---

## Lux.jl vs Flux.jl

| Feature | Lux.jl | Flux.jl |
|---------|--------|---------|
| Parameterization | Explicit `(ps, st)` tuple | Implicit (params in model struct) |
| SciML compatibility | First-class (designed for it) | Legacy support only |
| Gradient support | Zygote, Enzyme, ForwardDiff | Zygote only |
| State management | Explicit stateful layers `(y, st_new) = model(x, ps, st)` | Implicit mutable state |
| Composability | Functional — pure functions | Object-oriented |

> **Rule:** Always use Lux.jl for new SciML work. Flux.jl is legacy in the SciML ecosystem.

---

## Lux.jl Fundamentals

### Model Definition

```julia
using Lux, Random

model = Chain(
    Dense(2 => 32, tanh),
    Dense(32 => 32, tanh),
    Dense(32 => 2)
)

rng = Random.default_rng()
Random.seed!(rng, 42)
ps, st = Lux.setup(rng, model)
ps, st = f64(ps), f64(st)    # Lux initializes in Float32; widen
```

### Forward Pass

```julia
x = rand(Float64, 2, 64)  # (features, batch)
y, st_new = model(x, ps, st)
```

### Training Loop

```julia
using Optimisers, Zygote

opt_state = Optimisers.setup(Adam(1e-3), ps)

for epoch in 1:1000
    global ps, st, opt_state          # needed when run as a script, not in the REPL
    (loss, st), pb = Zygote.pullback(ps) do p
        y_pred, st_ = model(x_train, p, st)
        return sum(abs2, y_pred .- y_target), st_
    end
    gs = pb((one(loss), nothing))[1]
    opt_state, ps = Optimisers.update(opt_state, ps, gs)
end
```

---

## Universal Differential Equations (UDEs)

UDEs combine known physics (conservation laws, established mechanistic terms) with neural networks that learn unknown or poorly understood terms directly from data. The general form:

```text
du/dt = f_known(u, p, t) + NN(u, p_nn)
```

The neural network acts as a universal function approximator for the missing physics, while the known terms supply structure. An unconstrained correction does not preserve conservation laws or dimensional consistency by itself: enforce them in the network's form (e.g. skew-symmetric or projected output) or verify them on the complete right-hand side.

### Basic UDE Example: Lotka-Volterra with Unknown Interaction

Replace the unknown predator-prey interaction with a neural network:

```julia
using Lux, DifferentialEquations, SciMLSensitivity, Random, ComponentArrays

# Neural network for unknown interaction term
nn = Chain(Dense(2 => 32, tanh), Dense(32 => 32, tanh), Dense(32 => 2))
rng = Random.default_rng()
Random.seed!(rng, 42)
ps_nn, st_nn = Lux.setup(rng, nn)
ps_nn, st_nn = f64(ps_nn), f64(st_nn)    # Lux initializes in Float32; widen
p_nn = ComponentArray(ps_nn)

# UDE: known structure + neural network unknown
function ude!(du, u, p, t)
    x, y = u
    # Known: population growth and decay
    du[1] = 1.5 * x    # known growth rate
    du[2] = -3.0 * y   # known decay rate
    # Unknown interaction: learned by NN
    nn_out, _ = nn([x, y], p, st_nn)
    du[1] += nn_out[1]
    du[2] += nn_out[2]
end

u0 = [1.0, 1.0]
tspan = (0.0, 5.0)    # keep it short: before training, x grows like exp(1.5t)
prob = ODEProblem(ude!, u0, tspan, p_nn)
```

### UDE Training Pattern: Two-Phase Optimization

Use ADAM for rough convergence, then switch to BFGS/L-BFGS for fine convergence:

```julia
using Optimization, OptimizationOptimisers, OptimizationOptimJL

# Training data (replace with your observations): the true interactions are -x*y and +x*y
truth!(du, u, p, t) = (du[1] = 1.5u[1] - u[1]*u[2]; du[2] = -3.0u[2] + u[1]*u[2])
t_data = 0.0:0.1:5.0
u_data = Array(solve(ODEProblem(truth!, u0, tspan), Tsit5(); saveat=t_data, reltol=1e-10, abstol=1e-10))

function loss(p, _)
    sol = solve(
        remake(prob, p=p), Tsit5(),
        saveat=t_data, reltol=1e-7, abstol=1e-7,
        sensealg=InterpolatingAdjoint(autojacvec=ZygoteVJP())
    )
    # Failed trial step: infinite loss with a zero gradient. A bare `return Inf` gives Zygote no gradient at all
    SciMLBase.successful_retcode(sol) || return Inf + zero(eltype(p)) * sum(p)
    return sum(abs2, Array(sol) .- u_data)
end

# Phase 1: ADAM (rough convergence). The two phases take several minutes on a CPU
opt_func = OptimizationFunction(loss, AutoZygote())
opt_prob = OptimizationProblem(opt_func, p_nn)
result1 = solve(opt_prob, OptimizationOptimisers.Adam(1e-2); maxiters=2000)

# Phase 2: BFGS (fine convergence). A small first step keeps the line search inside the solvable region
opt_prob2 = OptimizationProblem(opt_func, result1.u)
result2 = solve(opt_prob2, OptimizationOptimJL.BFGS(initial_stepnorm=0.01); maxiters=1000)

p_trained = result2.u
result2.retcode   # report it: `MaxIters` means the fit had not converged
```

### UDE for Discovery: UDE + SINDy Pipeline

After training a UDE, extract symbolic equations from the trained neural network using Sparse Identification of Nonlinear Dynamics (SINDy):

```julia
using DataDrivenDiffEq, DataDrivenSparse

# Step 1: NN predictions at state-space points covering the trained region
u_grid = Array(solve(remake(prob, p=p_trained), Tsit5(); saveat=0.02, reltol=1e-8, abstol=1e-8))
nn_predictions = [nn([u...], p_trained, st_nn)[1] for u in eachcol(u_grid)]

# Step 2: Build SINDy problem
@variables x y
basis = Basis(polynomial_basis([x, y], 3), [x, y])  # polynomial library up to degree 3

# Step 3: Sparse regression to find symbolic form
problem = DirectDataDrivenProblem(u_grid, hcat(nn_predictions...))
result = solve(problem, basis, STLSQ(1e-2))  # Sequentially Thresholded Least Squares

# Step 4: Extract discovered equations
b = get_basis(result)
println(equations(b))              # p₁*x*y and p₂*x*y on the data above
println(get_parameter_values(b))   # ≈ [-1.0, 1.0]
```

This pipeline: (1) train UDE on data, (2) evaluate trained NN on state-space grid, (3) apply SINDy to find symbolic expression that the NN learned.

### UDE Design Patterns

| Pattern | When to Use | Example |
|---------|------------|---------|
| Additive correction | Known dynamics + unknown perturbation | `du/dt = f(u) + NN(u)` |
| Multiplicative correction | Unknown scaling of known physics | `du/dt = NN(u) * f(u)` |
| Missing physics | Known structure, unknown functional form | `du/dt = -k*u + NN(u,v)` |
| Hybrid closure | Coarse-grained model with learned closure | `du/dt = f(u) + NN(u; subgrid)` |

### UDE Pitfalls

| Pitfall | Fix |
|---------|-----|
| NN too large (plateau, poor generalization) | 2 layers, 32 neurons + L2 reg |
| `NaN` gradients / OOM | `InterpolatingAdjoint(autojacvec=ZygoteVJP())` |
| Overfits noise | `1e-4 * sum(abs2, p)` weight decay |
| Single trajectory memorization | Train on 5-10 ICs |
| Conservation law violation | Encode in architecture (skew-symmetric J) |
| Solver failures (`Inf` loss) | `retcode` check, with `Inf` written as a function of `p` (a constant gives no gradient); shorter `tspan`; implicit solver for stiff |

**Tips**: Start 2-3 layers/32-64 neurons. Use `Float64` for training and validation (`f64(ps)`; Lux initializes in `Float32`). Stiff UDEs: `Rodas5P`, or `TRBDF2` (`OrdinaryDiffEqSDIRK`) + `InterpolatingAdjoint`.

---

## SciMLSensitivity.jl

Compute gradients through differential equation solvers for parameter estimation, neural ODEs, and UDE training.

### Algorithm Selection

| Algorithm | Parameters | Time | Memory | Use Case |
|-----------|-----------|------|--------|----------|
| `ForwardDiffSensitivity()` | < 100 | O(p * T) | Low | Few parameters, need full Jacobian |
| `InterpolatingAdjoint()` | Any | O(T) | O(T) (checkpoints) | Default for neural ODEs / UDEs |
| `BacksolveAdjoint()` | Any | O(T) | O(1) | Non-stiff, memory-constrained |
| `QuadratureAdjoint()` | Any | O(T) | O(T) | High-accuracy gradient required |
| `ForwardSensitivity()` | < 50 | O(p * T) | Low | Forward-mode, small parameter count |

### Usage

```julia
# Default for UDEs:
sol = solve(prob, Tsit5(), sensealg=InterpolatingAdjoint(autojacvec=ZygoteVJP()), saveat=0.1)
# Few params: sensealg=ForwardDiffSensitivity()
# Memory-constrained (non-stiff): sensealg=BacksolveAdjoint(autojacvec=ZygoteVJP())
```

---

## UncertaintyQuantification.jl

Quantify parametric uncertainty via polynomial chaos expansions and global sensitivity analysis.

### Polynomial Chaos Expansion

```julia
using UncertaintyQuantification
using UncertaintyQuantification: mean, var

# Define uncertain parameters
inputs = [RandomVariable(Uniform(0.8, 1.2), :k1), RandomVariable(Normal(1.0, 0.1), :k2)]

# Separate two-parameter ODE (the UDE above expects the network parameter object in p, not a 2-vector)
function lv!(du, u, p, t)
    du[1] = p[1] * u[1] - u[1] * u[2]
    du[2] = -p[2] * u[2] + u[1] * u[2]
end
prob_lv = ODEProblem(lv!, [1.0, 1.5], (0.0, 5.0), [1.0, 1.0])

function response_vec(p)
    sol = solve(remake(prob_lv; p), Tsit5(); reltol=1e-8, abstol=1e-8)
    SciMLBase.successful_retcode(sol) || error("ODE solve stopped early: $(sol.retcode)")  # no draw from a truncated solve
    return sol.u[end][1]
end

# Model: receives a DataFrame of samples and returns one output per row
model = Model(:x_end) do df
    [response_vec([row.k1, row.k2]) for row in eachrow(df)]
end

# Polynomial chaos expansion: Legendre for uniform inputs, Hermite for normal ones, total degree 4
basis = PolynomialChaosBasis([LegendreBasis(), HermiteBasis()], 4)
pce, samples = polynomialchaos(inputs, model, basis, :x_end, GaussQuadrature())

# Extract statistics
mean_val = mean(pce)
std_val = sqrt(var(pce))
```

### Sobol Sensitivity Indices

```julia
using GlobalSensitivity
# `response_vec` from above; one [low, high] range per parameter. `gsa` samples both uniformly, so k2 differs from
# the normal input of the expansion: do not read the two results as one analysis
sobol = gsa(response_vec, Sobol(), [[0.8, 1.2], [0.8, 1.2]]; samples = 10_000)

println("S1: ", sobol.S1)   # first-order indices (main effects)
println("ST: ", sobol.ST)   # total-order indices (includes interactions)
```

---

## DeepEquilibriumNetworks.jl

Implicit layers that solve for fixed points instead of stacking explicit layers. Memory-efficient (O(1) in depth) via implicit differentiation.

```julia
using DeepEquilibriumNetworks, Lux, NonlinearSolve, Random

# Define the implicit layer: it solves z = f(z, x), so the inner model takes both z and the input x
model = Chain(
    Dense(2 => 32),
    DeepEquilibriumNetwork(
        Parallel(+, Dense(32 => 32, tanh; use_bias=false), Dense(32 => 32)),
        NewtonRaphson();           # or Broyden() for Jacobian-free
        maxiters=50,
        abstol=1e-6
    ),
    Dense(32 => 2)
)

rng = Random.default_rng()
ps, st = Lux.setup(rng, model)
ps, st = f64(ps), f64(st)    # Lux initializes in Float32; widen

x = rand(Float64, 2, 16)
y, st_new = model(x, ps, st)
```

**Solver choice:** Use `NewtonRaphson()` for small layers (exact Jacobian), `Broyden()` for large layers (Jacobian-free, lower memory).

---

## NeuralPDE.jl v5+

For physics-informed neural networks (PINNs) with ModelingToolkit, see the dedicated `neural-pde` skill: [`../neural-pde/SKILL.md`](../neural-pde/SKILL.md).

---

## Routing Decision Tree

```text
Need neural network inside ODE/SDE?
  → UDE (this skill: science-suite:sciml-modern-stack)

Need gradients through a solver?
  → SciMLSensitivity.jl (algorithm selection table above)

Need parameter uncertainty quantification?
  → UncertaintyQuantification.jl (PCE), GlobalSensitivity.jl (Sobol)

Need implicit/fixed-point layer?
  → DeepEquilibriumNetworks.jl (DEQ)

Need to solve PDE with neural network?
  → science-suite:neural-pde (PINN with ModelingToolkit)

Have known physics + unknown terms?
  → UDE with additive/multiplicative correction pattern

Want to discover equations from trained NN?
  → UDE + SINDy pipeline (science-suite:equation-discovery via DataDrivenDiffEq.jl)
```

## Checklist

- [ ] Lux.jl (not Flux) for all new SciML work
- [ ] Explicit `(ps, st)` parameterization in every model call
- [ ] UDE NN small (2-3 layers, 32-64 neurons) + L2 regularization
- [ ] Sensitivity algorithm matches problem (`InterpolatingAdjoint` for UDEs)
- [ ] Multiple-IC training + solver `retcode` check
- [ ] Two-phase optimization: ADAM then BFGS
- [ ] SINDy extraction produces interpretable equations
