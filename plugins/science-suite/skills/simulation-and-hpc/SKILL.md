---
name: simulation-and-hpc
description: Meta-orchestrator for simulation, HPC, and computational methods. Routes to MD setup, trajectory analysis, ML force fields, parallel computing, GPU acceleration, numerical methods, and applied math (signal processing, time series, optimization, control). Use for MD setup, trajectory analysis, ML force fields, GPU kernels, or numerical methods. To run one MD simulation now use md-sim; for multi-stage study design (nonequilibrium network protocols, S(q) and F(q,t), rare events, multiscale) use advanced-simulations; for generalized Langevin or entropy-production theory use statistical-physics-hub; for MPI or SLURM use parallel-computing; for JAX use jax-computing; for Julia SciML use sciml-and-diffeq.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Simulation and HPC

Orchestrator for simulation and high-performance computing. Routes problems to the appropriate specialized skill.

## Expert Agent

- **`simulation-expert`**: Specialist for MD simulations, HPC workflows, GPU programming, and numerical methods.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/simulation-expert.md`
  - *Capabilities*: GROMACS/LAMMPS, trajectory analysis, ML force fields, MPI/OpenMP, GPU kernels, numerical algorithms.

## Core Skills

### [MD Simulation Setup](../md-simulation-setup/SKILL.md)
Molecular dynamics setup: GROMACS/LAMMPS force fields, system preparation, equilibration protocols, and Kremer-Grest network set-up.

### [Trajectory Analysis](../trajectory-analysis/SKILL.md)
Post-processing MD trajectories: MDAnalysis, RMSD, RDF, free energy, and clustering.

### [ML Force Fields](../ml-force-fields/SKILL.md)
Machine-learned interatomic potentials: NequIP, MACE, DeePMD, and active learning workflows.

### [Parallel Computing](../parallel-computing/SKILL.md)
MPI, OpenMP, Dask, and Ray: parallel algorithm design and scalability analysis.

### [GPU Acceleration](../gpu-acceleration/SKILL.md)
CUDA, ROCm, JAX pmap, and GPU-optimized algorithms for scientific computing.

### [Numerical Methods Implementation](../numerical-methods-implementation/SKILL.md)
Numerical algorithms: finite difference/element, spectral methods, iterative solvers, and quadrature.

### [Signal Processing](../signal-processing/SKILL.md)
FFT, filtering, spectral estimation, wavelet transforms, and time-frequency analysis.

### [Time Series Analysis](../time-series-analysis/SKILL.md)
Time series: ARIMA, state space models, changepoint detection, and Fourier decomposition.

### [Advanced Optimization](../advanced-optimization/SKILL.md)
Global and combinatorial optimization: genetic algorithms, simulated annealing, and basin hopping.

### [Control Theory](../control-theory/SKILL.md)
Control systems: PID, LQR, MPC, stability analysis, and reinforcement learning for control.

## Routing Decision Tree

```
What is the simulation / HPC task?
|
+-- Run one MD simulation end to end now?
|   --> the `/md-sim` workflow listed under the commands below
|
+-- MD setup reference (input scripts, force fields, ensembles)?
|   --> science-suite:md-simulation-setup
|
+-- Nonequilibrium polymer-network runs (shear, LAOS, quench, aging, training, bond-swap networks)?
|   --> science-suite:md-simulation-setup (references/network-models.md, references/nonequilibrium-protocols.md)
|
+-- S(q), F(q,t), G(t), bond lifetimes from trajectories (SAXS / XPCS comparison)?
|   --> science-suite:trajectory-analysis
|
+-- Multi-stage study combining these with force-field validation, multiscale bridging and rare events?
|   --> the `advanced-simulations` skill (a registered hub, invoked directly)
|
+-- Statistical-mechanics theory behind a simulation (generalized Langevin / memory kernel,
|   entropy production, fluctuation theorems, aging)?
|   --> science-suite:statistical-physics-hub
|
+-- Running or scaling a Monte Carlo simulation?
|   --> Delegate to simulation-expert (sampler choice: science-suite:statistical-physics)
|
+-- Analyze MD trajectories?
|   --> science-suite:trajectory-analysis
|
+-- ML-based interatomic potentials?
|   --> science-suite:ml-force-fields
|
+-- MPI / multi-node parallelism?
|   --> science-suite:parallel-computing
|
+-- GPU kernel / device programming?
|   --> science-suite:gpu-acceleration
|
+-- FD / FE / spectral numerical algorithms?
|   --> science-suite:numerical-methods-implementation
|
+-- FFT / filtering / spectral analysis?
|   --> science-suite:signal-processing
|
+-- Time series modeling / forecasting?
|   --> science-suite:time-series-analysis
|
+-- Global / combinatorial optimization?
|   --> science-suite:advanced-optimization
|
+-- Control systems / MPC / stability?
|   --> science-suite:control-theory
|
+-- None of the above / concern is ambiguous?
    --> Delegate to simulation-expert for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Workflow Commands

For an end-to-end run rather than reference material, use the matching command:

- `/md-sim`: set up and run a molecular dynamics simulation
- `/benchmark`: profile JAX, Julia, or HPC code

## Checklist

- [ ] Select sub-skill using routing tree before implementation
- [ ] Verify MD system is properly equilibrated before production runs
- [ ] Profile parallel code for load balance before scaling to more nodes
- [ ] Validate GPU kernel results against CPU reference implementation
- [ ] Check numerical method stability (CFL condition, step size convergence)
- [ ] Apply windowing functions before FFT to reduce spectral leakage
- [ ] Use proper statistical tests when comparing time series models
- [ ] Validate ML force fields against DFT benchmarks before production MD
