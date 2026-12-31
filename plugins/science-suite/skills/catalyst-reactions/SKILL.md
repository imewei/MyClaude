---
name: catalyst-reactions
disable-model-invocation: true
description: Model chemical reaction networks with Catalyst.jl for deterministic and stochastic simulations. Use when modeling biochemical pathways, chemical kinetics, gene regulatory networks, enzyme kinetics, or metabolic networks. Also use when defining reaction stoichiometry with @reaction_network, converting between ODE/SDE/Jump systems, running Gillespie stochastic simulations, or building systems biology models in Julia, even if the user doesn't mention Catalyst.jl by name.
---

# Catalyst.jl Reaction Networks

## Expert Agent

For reaction network modeling with Catalyst.jl, delegate to:

- **`julia-pro`**: Julia SciML ecosystem, differential equations, and symbolic modeling.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`

Chemical and biochemical reaction network modeling.

---

## Reaction Network Pattern

```julia
using Catalyst, DifferentialEquations

rn = @reaction_network begin
    k1, A + B --> C
    k2, C --> A + B
end

odesys = ode_model(rn)   # symbolic ModelingToolkit System, for inspection
prob = ODEProblem(rn, [:A => 10.0, :B => 10.0, :C => 0.0],
                  (0.0, 10.0), [:k1 => 0.1, :k2 => 0.05])
sol = solve(prob, Tsit5())
```

---

## Simulation Types

| Type | Build With | Use Case |
|------|------------|----------|
| Deterministic | `ODEProblem(rn, ...)` (`ode_model`) | Large populations |
| Stochastic | `JumpProblem(rn, ...)` (`jump_model`) | Small populations |
| SDE | `SDEProblem(rn, ...)` (`sde_model`) | Chemical noise (Gaussian approximation) |
| Jump-diffusion | `JumpProblem(sde_prob, ...)` | Continuous noise + rare discrete jumps |
| PDMP | `PDMPProblem(F!, R!, DX, ...)` | Deterministic flow between stochastic events — see Jump processes section |

---

## Applications

- Systems biology
- Metabolic networks
- Gene regulation
- Enzyme kinetics
- Chemical engineering

---

## Python Counterpart (SBML ecosystem)

JAX / NumPy has **no direct equivalent** to Catalyst.jl's symbolic reaction-network compilation. The closest Python stack is SBML-based:

| Role | Python package | Notes |
|------|----------------|-------|
| Antimony DSL → SBML simulation | **tellurium** | `te.loada()` → libRoadRunner LLVM-JIT ODE solver; round-trips Antimony ↔ SBML ↔ CellML; SED-ML support |
| Low-level SBML I/O | **python-libsbml** | `SBMLReader`/`SBMLWriter`; programmatic network construction; L3 package support (comp, fbc, qual) |
| Gillespie SSA | **gillespy2** | Exact SSA (Direct), tau-leaping, hybrid ODE+jump; compiled C++ solvers. Check current release cadence before relying for production use |

```python
import tellurium as te

model = te.loada("""
    A + B -> C; k1*A*B
    C -> A + B; k2*C
    k1 = 0.1; k2 = 0.05
    A = 10; B = 10; C = 0
""")
result = model.simulate(0, 10, 100)
# model.exportToSBML('network.xml')  # round-trip to SBML
```

> **Bridge pattern**: for symbolic features unique to Catalyst.jl (DSL-driven index reduction, symbolic Jacobians, unified ODE/SDE/Jump conversion), call Julia from Python via `juliacall`. Tellurium covers the simulation path but not the symbolic modeling depth of Catalyst + ModelingToolkit.

---

## Jump processes beyond pure SSA

Pure Gillespie/SSA is only one point in the jump-process design space. When the dynamics mix discrete jumps with continuous evolution — continuous populations with rare switching events, piecewise-deterministic trajectories, stiff reaction networks with slow/fast timescale separation — reach for the richer toolkit:

| Regime | Julia package | Pattern |
|--------|---------------|---------|
| **Exact SSA, tau-leaping, RSSA, coupled constant-rate** | `JumpProcesses.jl` (part of `DifferentialEquations.jl`) | `JumpProblem(prob, Direct(), jumps...)`; composes with any `ODEProblem` / `SDEProblem` |
| **Piecewise-deterministic Markov processes (PDMP)** — continuous ODE flow punctuated by rate-dependent jumps | `PiecewiseDeterministicMarkovProcesses.jl` | `PDMPProblem(F!, R!, DX, xc0, xd0, ...)` — specify the continuous flow `F!`, rate function `R!`, and discrete state update `DX` |
| **Jump-diffusion** — SDE with additional discrete jump events | `DifferentialEquations.jl` `JumpProblem(sde_prob, Direct(), jumps...)` | Wrap an `SDEProblem` instead of `ODEProblem` — the Catalyst compile path can emit either |
| **Hybrid ODE + jump** | `JumpProcesses.jl` `ConstantRateJump` (rate constant between jumps) or `VariableRateJump` (rate varies with the ODE state between jumps) on an `ODEProblem`; state is an `ExtendedJumpArray` | `Tsit5` for the continuous portion, `SSAStepper` for pure jump. `RSSA` / `DirectCR` are exact SSA aggregators for large or multiscale-rate networks, not regime-switching algorithms |

```julia
using Catalyst, JumpProcesses, DifferentialEquations

rn = @reaction_network begin
    k_on,  S + E --> SE        # fast
    k_off, SE --> S + E        # fast
    k_cat, SE --> P + E        # slow
end

u0 = [:S => 100, :E => 10, :SE => 0, :P => 0]
tspan = (0.0, 50.0)
p = [:k_on => 0.01, :k_off => 0.1, :k_cat => 0.05]

jprob = JumpProblem(rn, u0, tspan, p; aggregator = Direct())   # exact SSA
sol   = solve(jprob, SSAStepper(); seed = 1)
```

For PDMP, define the continuous flow and rate separately:

```julia
using PiecewiseDeterministicMarkovProcesses, OrdinaryDiffEq, Statistics
# Continuous flow between jumps
F!(ẋ, xc, xd, p, t) = (ẋ[1] = -p.k * xc[1]; nothing)
# Fill the rate of each jump channel, or return (total rate, upper bound). CHV does not use the bound.
function R!(rate, xc, xd, p, t, sum_rate)
    r = p.r0 + p.c * xc[1]                      # keep it above zero: CHV integrates in units of 1 / rate
    sum_rate && return (r, 0.0)
    rate[1] = r
    return (0.0, 0.0)
end
ν = [1;;]                                      # one row per channel: change of the discrete state

p = (k = 0.1, c = 0.5, r0 = 0.1)
problem = PDMPProblem(F!, R!, ν, [1.0], [0], p, (0.0, 10.0))
sol = solve(problem, CHV(Tsit5()); n_jumps = 100)

# The rate is deterministic here, so the count is Poisson with mean r0 * T + c/k * (1 - exp(-k * T))
counts = [solve(PDMPProblem(F!, R!, ν, [1.0], [0], p, (0.0, 10.0)), CHV(Tsit5()); n_jumps = 100).xd[1, end] for _ in 1:2000]
@assert isapprox(mean(counts), 1 + 5 * (1 - exp(-1)); rtol = 0.05)
```

> **When to use PDMP vs SDE vs pure SSA**: pure SSA when every reaction fires discretely and the population is small; SDE (`SDEProblem`) when chemical noise is approximately Gaussian and the population is large; **PDMP** when between jumps the dynamics are *deterministic* (e.g. receptor occupancy driven by an ODE, with stochastic binding/unbinding events) — PDMP is much cheaper than SSA and avoids the Gaussian approximation of chemical Langevin.

### Python counterparts

| Role | Python package | Notes |
|------|----------------|-------|
| Gillespie + tau-leaping + hybrid | `gillespy2` | See above — closest Python counterpart to JumpProcesses.jl's exact SSA / tau-leap branch |
| General jump-diffusion simulation | `sdeint` | NumPy implementations of Euler-Maruyama, Milstein, Strong-Taylor; no symbolic compilation |
| PDMP | *no maintained reference* | Fall back to `juliacall` + `PiecewiseDeterministicMarkovProcesses.jl` — the Python ecosystem has no direct equivalent |

---

## Checklist

- [ ] Reactions defined with @reaction_network
- [ ] Rates and species specified
- [ ] Converted to appropriate system type
- [ ] Initial conditions set
