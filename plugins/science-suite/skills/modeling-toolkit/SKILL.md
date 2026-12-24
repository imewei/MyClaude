---
name: modeling-toolkit
disable-model-invocation: true
description: Define symbolic differential equations with ModelingToolkit.jl for automatic simplification and code generation. Use when building complex mathematical models declaratively. Also use when composing multi-physics systems from reusable components, performing symbolic index reduction for DAEs, generating optimized ODE/SDE code from symbolic expressions, or connecting ModelingToolkit models to DifferentialEquations.jl solvers. Use proactively when the user mentions symbolic modeling, acausal modeling, or component-based differential equation systems in Julia.
---

# ModelingToolkit.jl

## Expert Agent

For symbolic differential equation modeling with ModelingToolkit.jl, delegate to:

- **`julia-pro`**: Julia SciML ecosystem and symbolic modeling workflows.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`

Symbolic modeling with automatic equation simplification.

> **Version**: see [Julia environments](../julia-language/references/julia-environments.md) for where ModelingToolkit is installed. Code below uses the v11 API: `System` and `mtkcompile` replace `ODESystem` and `structural_simplify`.

---

## Basic Pattern

```julia
using ModelingToolkit, DifferentialEquations

@independent_variables t
@variables x(t) y(t)
@parameters α β
D = Differential(t)

eqs = [D(x) ~ α * x, D(y) ~ -β * y]
@named sys = System(eqs, t)
sys_simple = mtkcompile(sys)

# Initial conditions and parameter values go in one map
prob = ODEProblem(sys_simple, [x => 1.0, y => 1.0, α => 0.5, β => 0.3],
                  (0.0, 10.0))
sol = solve(prob, Tsit5())
```

---

## Key Features

| Feature | Benefit |
|---------|---------|
| Symbolic variables | @independent_variables, @variables, @parameters |
| Automatic simplification | mtkcompile() |
| Code generation | Efficient numerical code |
| Component-based | Reusable model parts |

---

## Variable and Parameter Declaration

```julia
using ModelingToolkit

@independent_variables t
@variables x(t) y(t) z(t)           # State variables (time-dependent)
@parameters α β γ δ                  # Constants (estimated or fixed)
D = Differential(t)                   # First derivative operator
D2 = Differential(t)^2               # Second derivative operator
```

## DAE Systems (Differential-Algebraic)

```julia
@independent_variables t
@variables x(t) y(t) T(t)
@parameters k γ
D = Differential(t)

eqs = [
    D(x) ~ -k * x * y,              # ODE: reaction kinetics
    D(y) ~ k * x * y - γ * y,       # ODE: product formation
    0 ~ x + y + T - 1.0,            # Algebraic constraint (x, y, T: nondimensional fractions summing to 1)
]

@named dae_sys = System(eqs, t)
dae_simple = mtkcompile(dae_sys)  # Eliminates T; reduces DAE index when needed
```

## Component-Based Modeling

```julia
using ModelingToolkit

@independent_variables t

function Resistor(; name, R = 1.0)
    @variables v(t) i(t)
    @parameters R = R
    eqs = [v ~ R * i]
    System(eqs, t, [v, i], [R]; name)
end

function Capacitor(; name, C = 1.0)
    @variables v(t) i(t)
    @parameters C = C
    D = Differential(t)
    eqs = [D(v) ~ i / C]
    System(eqs, t, [v, i], [C]; name)
end

# Compose into a circuit
@named resistor = Resistor(R = 100.0)
@named capacitor = Capacitor(C = 1e-6)
connections = [resistor.v ~ capacitor.v, resistor.i ~ -capacitor.i]
@named circuit = System(connections, t, systems = [resistor, capacitor])
circuit_simple = mtkcompile(circuit)
```

## Structural Simplification

| Transformation | Effect |
|----------------|--------|
| `mtkcompile` | Eliminate algebraic variables, reduce DAE index |
| `alias_elimination` | Remove trivially equal variables |
| `tearing` | Solve for algebraic variables analytically |
| `dae_index_lowering` | Convert high-index DAE to index-1 form |

## Code Generation

```julia
using OrdinaryDiffEqSDIRK   # TRBDF2 lives in this sub-package
# Uses sys_simple from "Basic Pattern" (the x, y, α, β system), not the DAE or circuit systems
u0 = [x => 1.0, y => 0.5]
tspan = (0.0, 100.0)
p = [α => 0.1, β => 0.05]
prob = ODEProblem(sys_simple, [u0; p], tspan)

# ModelingToolkit auto-generates sparse Jacobian
prob_sparse = ODEProblem(sys_simple, [u0; p], tspan; jac = true, sparse = true)
sol = solve(prob_sparse, TRBDF2())  # Exploit sparsity for stiff systems
```

## Checklist

- [ ] Variables declared as functions of independent variable (`x(t)`)
- [ ] Parameters separated from state variables
- [ ] `mtkcompile` applied before problem construction
- [ ] Sparse Jacobian enabled for systems with >10 equations
- [ ] Component models tested independently before composition
- [ ] Conservation laws verified in algebraic constraints
- [ ] Units consistent across all equations (use Unitful.jl if needed)

---

**Version**: 1.0.5
