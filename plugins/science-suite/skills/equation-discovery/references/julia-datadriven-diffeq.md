# DataDrivenDiffEq.jl — Full Julia API Reference

`--mode deep` content for **equation-discovery**. Covers basis construction, thresholding algorithms, implicit SINDy, and the discover-simulate-validate loop.

## Basic Usage

```julia
using DataDrivenDiffEq, DataDrivenSparse, ModelingToolkit

# Define symbolic variables
@variables x y

# Build candidate library (polynomial basis up to degree 3)
basis = Basis(polynomial_basis([x, y], 3), [x, y])

# Create problem from data
prob = DataDrivenProblem(X, DX=DX)  # X: state data, DX: derivative data

# Solve with STLSQ sparse regression (threshold is positional)
result = solve(prob, basis, STLSQ(0.1))

# Extract discovered equations
system = get_basis(result)                   # Symbolic equations
coefficients = get_parameter_values(system)  # Fitted coefficients, ordered as parameters(system)
```

## Custom Library Functions

Extend the basis beyond polynomials for domain-specific dynamics:

```julia
@variables x y

# Trigonometric terms
trig_terms = [sin(x), cos(x), sin(y), cos(y)]

# Exponential terms
exp_terms = [exp(-x), exp(-y)]

# Cross terms
cross_terms = [x * sin(y), y * cos(x), x * exp(-y)]

# Combined custom basis
custom_basis = Basis(
    vcat(polynomial_basis([x, y], 2), trig_terms, exp_terms, cross_terms),
    [x, y]
)
```

> **Rule:** Start with a polynomial basis. Add domain-specific terms only when polynomial SINDy fails or physics suggests oscillatory/exponential behavior.

## Thresholding Algorithms

```julia
# STLSQ(threshold) — default for clean data
result_stlsq = solve(prob, basis, STLSQ(0.1))

# SR3(threshold, relaxation) — noisy data
result_sr3 = solve(prob, basis, SR3(0.05, 1.0))

# ADMM(threshold, rho) — constrained
result_admm = solve(prob, basis, ADMM(0.1, 1.0))
```

See the SKILL.md thresholding table for when to pick each algorithm.

## Implicit SINDy

For dynamics that cannot be written as explicit `dX/dt = f(X)` (e.g., implicit ODEs, DAEs):

```julia
# Implicit formulation: F(X, dX/dt) = 0
# Augment library with derivative terms; `implicits` marks them as the measured targets
@variables x dx

h = polynomial_basis([x], 3)
implicit_basis = Basis(vcat(h, h .* dx), [x], implicits = [dx])

# Solve with an implicit optimizer
prob_implicit = DataDrivenProblem(X, DX=DX)
result = solve(prob_implicit, implicit_basis, ImplicitOptimizer(STLSQ(0.1)))
```

## DifferentialEquations.jl Integration

Discover-simulate-validate loop:

```julia
using DifferentialEquations, DataDrivenDiffEq, DataDrivenSparse, ModelingToolkit, LinearAlgebra

# 1. Discover equations from data
result = solve(prob, basis, STLSQ(0.1))

# 2. The solution's Basis is a callable right-hand side with fitted parameters
discovered = get_basis(result)

# 3. Simulate discovered model
ode_prob = ODEProblem(discovered, u0, tspan, get_parameter_values(discovered))
sol = solve(ode_prob, Tsit5())

# 4. Validate: compare simulation vs held-out data
error = norm(Array(sol(t_test)) .- X_test) / norm(X_test)
```

> **Rule:** Always validate on held-out data not used in the SINDy fit. In-sample error is misleading for sparse models.

## Threshold Sweep for Validation

```julia
# Pareto front sweep over thresholds
thresholds = [0.01, 0.05, 0.1, 0.2, 0.5]
for thresh in thresholds
    res = solve(prob_train, basis, STLSQ(thresh))
    err = validate_on_test(res, X_test, t_test)
    n_terms = count(!iszero, get_parameter_values(get_basis(res)))
    println("Threshold=$thresh, Terms=$n_terms, Error=$err")
end
```
