---
name: optimization-patterns
disable-model-invocation: true
description: Use Optimization.jl for parameter estimation in differential equations. Use when fitting models to data or solving inverse problems. For LP/QP/MIP, use JuMP.jl instead. Also use when choosing between BFGS, Adam, NelderMead, or PSO algorithms, calibrating ODE/SDE model parameters against experimental data, or setting up gradient-based optimization for SciML workflows. Use proactively when the user mentions curve fitting, inverse modeling, or parameter calibration in Julia.
---

# Optimization.jl Patterns

## Expert Agent

For parameter estimation and inverse problems with Optimization.jl, delegate to:

- **`julia-pro`**: Julia SciML ecosystem and optimization workflows.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`

Parameter estimation for SciML workflows.

---

## Parameter Estimation Pattern

```julia
using Optimization, OptimizationOptimJL, OrdinaryDiffEq, SciMLBase, ForwardDiff

# prob: an ODEProblem defined elsewhere; t_obs / measured_data: measurement times and values
function loss(p, (t_obs, data))
    sol = solve(remake(prob, p=p), Tsit5(), saveat=t_obs)
    (SciMLBase.successful_retcode(sol) && sol.t == eltype(sol.t).(t_obs)) || return eltype(p)(Inf)  # failed, or a callback ended/altered the saved times
    return sum(abs2, sol[1, :] .- data)
end

# BFGS needs gradients: supply an AD backend through OptimizationFunction
optf = OptimizationFunction(loss, Optimization.AutoForwardDiff())
opt_prob = OptimizationProblem(optf, p_init, (t_obs, measured_data))
result = solve(opt_prob, BFGS())
```

---

## Optimization.jl vs JuMP.jl

| Use | Package |
|-----|---------|
| SciML parameter estimation | Optimization.jl |
| Model fitting to data | Optimization.jl |
| LP, QP, MIP, MILP | JuMP.jl |
| Mathematical programming | JuMP.jl |

---

## Algorithms

| Algorithm | Use Case |
|-----------|----------|
| BFGS | Smooth, gradient-based |
| Adam | Neural network training |
| NelderMead | Derivative-free |
| PSO | Global optimization |

---

## Checklist

- [ ] Loss function defined
- [ ] Initial parameters set
- [ ] Appropriate algorithm selected
- [ ] Result validated against data

---

**Version**: 1.0.5
