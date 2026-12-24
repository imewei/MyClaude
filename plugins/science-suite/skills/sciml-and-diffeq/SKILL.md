---
name: sciml-and-diffeq
description: Meta-orchestrator for Scientific Machine Learning and differential equations in Julia. Routes to SciML ecosystem, DiffEq solvers, ModelingToolkit, optimization, neural PDE, nonlinear and linear solvers, reaction networks, JuMP, SINDy equation discovery, bifurcation analysis, and Bayesian UDE skills. Use when solving ODEs or PDEs in Julia, choosing an SDE/DAE/DDE package, using ModelingToolkit, training universal or neural ODEs with adjoint sensitivities, fitting models with Optimization.jl, building neural PDEs, modeling chemical reactions, discovering equations from data, computing bifurcation diagrams, or fitting Bayesian neural ODEs.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# SciML and Differential Equations

Orchestrator for Scientific Machine Learning (SciML) and differential equations in Julia. Routes problems to the appropriate specialized skill.

## Expert Agent

- **`julia-pro`**: Specialist for SciML ecosystem, DifferentialEquations.jl, and ModelingToolkit.jl.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`
  - *Capabilities*: ODE/SDE/PDE solvers, symbolic-numeric workflows, neural ODEs, parameter estimation.

## Core Skills

### [SciML Ecosystem](../sciml-ecosystem/SKILL.md)
Overview of the SciML organization: packages, interoperability, and when to use each.

### [SciML Modern Stack](../sciml-modern-stack/SKILL.md)
Lux.jl explicit-parameter neural networks, SciMLSensitivity.jl adjoint/forward sensitivity, Universal Differential Equations (UDEs), UncertaintyQuantification.jl, DeepEquilibriumNetworks.jl. Use for neural-physics hybrids and AD-through-solvers. (Frozen at 83% budget — do not add new content; create a sibling skill instead.)

### [Differential Equations](../differential-equations/SKILL.md)
ODE solvers: solver selection, stiffness detection, and error control (SDE/DAE/DDE: package map in SciML Ecosystem).

### [Modeling Toolkit](../modeling-toolkit/SKILL.md)
ModelingToolkit.jl: symbolic-numeric modeling, structural simplification, and code generation.

### [Optimization Patterns](../optimization-patterns/SKILL.md)
Optimization.jl: unified interface for local/global optimizers and parameter estimation.

### [Neural PDE](../neural-pde/SKILL.md)
NeuralPDE.jl: physics-informed neural networks (PINNs) for PDEs (deterministic). Neural operators: julia-neural-operators, via julia-ml-and-dl.

### [Nonlinear and Linear Solvers](../julia-nonlinear-linear-solvers/SKILL.md)
NonlinearSolve.jl, LinearSolve.jl, Krylov methods and boundary-value problems.

### [Bayesian PINN](../bayesian-pinn/SKILL.md)
NeuralPDE.jl's BNNODE / BayesianPINN discretizers — credible intervals on PINN solutions via internal AdvancedHMC.

### [Catalyst Reactions](../catalyst-reactions/SKILL.md)
Catalyst.jl: reaction network modeling, mass action kinetics, and stochastic simulations.

### [JuMP Optimization](../jump-optimization/SKILL.md)
JuMP.jl: mathematical programming, LP/QP/MIP, and solver interfaces.

### [Equation Discovery (SINDy)](../equation-discovery/SKILL.md)
DataDrivenDiffEq.jl: sparse identification of nonlinear dynamics from time-series data.

### [Bifurcation Analysis](../bifurcation-analysis/SKILL.md)
Numerical continuation, branch tracking, and bifurcation diagrams for ODE/PDE systems.

### [Bayesian UDE Workflow](../bayesian-ude-workflow/SKILL.md)
End-to-end Bayesian Universal Differential Equations: hybrid physics + neural correction with posterior uncertainty.

## Routing Decision Tree

```
What is the SciML / DiffEq task?
|
+-- Which SciML package to use, or SDE / DAE / DDE solving (package map only, no solver table)?
|   --> science-suite:sciml-ecosystem
|
+-- Solve an ODE?
|   --> science-suite:differential-equations (solver selection, stiffness, error control)
|
+-- UDE / neural ODE / Lux.jl / SciMLSensitivity adjoint / AD-through-solver / UQ on trained models?
|   --> science-suite:sciml-modern-stack (Lux + SciMLSensitivity + UncertaintyQuantification specifics)
|   (for the end-to-end Bayesian UDE workflow with posterior sampling, use science-suite:bayesian-ude-workflow instead)
|
+-- Solve F(u)=0 or Ax=b, use Krylov methods, or solve a boundary-value problem?
|   --> science-suite:julia-nonlinear-linear-solvers
|
+-- Symbolic modeling / structural analysis?
|   --> science-suite:modeling-toolkit
|
+-- Bayesian PINN (credible intervals via BNNODE / BayesianPINN)?
|   --> science-suite:bayesian-pinn
|
+-- Complex end-to-end NeuralPDE.jl project requiring deep domain expertise?
|   --> [delegate to pinn-engineer agent]
|
+-- PDE on a regular grid (MethodOfLines) or deterministic PINN / NeuralPDE.jl / physics-constrained loss?
|   --> science-suite:neural-pde
|
+-- Parameter estimation / inverse problems (non-PINN)?
|   --> science-suite:optimization-patterns
|
+-- Chemical reaction networks?
|   --> science-suite:catalyst-reactions
|
+-- Linear/integer programming?
|   --> science-suite:jump-optimization
|
+-- Discover symbolic equations from time-series data (SINDy)?
|   --> science-suite:equation-discovery
|
+-- Bifurcation diagrams / numerical continuation?
|   --> science-suite:bifurcation-analysis
|
+-- Universal DE / neural ODE with posterior uncertainty?
|   --> science-suite:bayesian-ude-workflow
|
+-- None of the above / concern is ambiguous?
    --> Delegate to julia-pro for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Checklist

- [ ] Use routing tree to select solver type before writing code
- [ ] Check stiffness: use `AutoTsit5` or `Rodas5` for stiff systems
- [ ] Verify ModelingToolkit structural simplification before numerical solve
- [ ] Use `Optimization.jl` interface for solver-agnostic parameter estimation
- [ ] Validate PINN training loss includes the physics residual and boundary/initial-condition terms (hard-constrained conditions need no penalty), plus a data term only for inverse or data-assimilation problems
- [ ] Confirm Catalyst.jl reaction networks are balanced before simulation
- [ ] Test JuMP models with a known feasible solution before scaling up
- [ ] Pin SciML package versions together (they co-evolve rapidly)
