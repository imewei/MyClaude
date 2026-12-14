---
name: simulation-and-hpc
description: Meta-orchestrator for simulation, HPC, and computational methods. Routes to MD setup, trajectory analysis, ML force fields, parallel computing, GPU acceleration, numerical methods, and applied math methods (signal processing, time series, optimization, control theory). Use when setting up MD simulations, analyzing trajectories, training ML force fields, writing GPU kernels, or applying numerical methods in simulation/HPC contexts. To set up and run one MD simulation now use md-sim; for multi-stage MD study design (force-field training, multiscale bridging, rare events) use advanced-simulations; for MPI, OpenMP, or SLURM use parallel-computing; for forecasting or stationarity use time-series-analysis. For JAX-specific implementation use jax-computing; for Julia DiffEq/SciML use sciml-and-diffeq; for general data analysis use ml-and-data-science.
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
Molecular dynamics setup: GROMACS/LAMMPS force fields, system preparation, and equilibration protocols.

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
