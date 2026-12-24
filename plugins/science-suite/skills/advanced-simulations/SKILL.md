---
name: advanced-simulations
description: "Use when designing or analysing a molecular simulation: MSD, self-intermediate scattering, S(q), g(r), F(q,t) or stress relaxation from a LAMMPS, GROMACS or HOOMD trajectory; setting up an MD system; choosing or training a force field, ML potentials included; nonequilibrium polymer-network runs (shear, oscillatory shear, quench, aging, fix bond/swap); coarse-graining and multiscale bridging; Green-Kubo transport. To execute one simulation from a structure file use md-sim; for measured scattering data use science-hub."
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Read the sub-skill the tree selects before looking for inputs or answering.** This hub routes; the method, and which inputs it needs, are in the sub-skill.

# Advanced Simulations

Comprehensive framework for high-performance computational physics workflows and multiscale modeling.

## Expert Agent

For complex simulation workflows, multi-scale modeling, and HPC execution, delegate to the expert agent:

- **`simulation-expert`**: Unified specialist for Molecular Dynamics, Computational Physics, and HPC.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/simulation-expert.md`
  - *Capabilities*: Large-scale MD (LAMMPS/GROMACS), differentiable physics (JAX-MD), and HPC cluster optimization.

## Core Skills

### [MD Simulation Setup](../md-simulation-setup/SKILL.md)
Configuring force fields, ensembles, and boundary conditions.

### [ML Force Fields](../ml-force-fields/SKILL.md)
Integrating machine learning potentials into physics simulations.

### [Multiscale Modeling](../multiscale-modeling/SKILL.md)
Bridging scales from atomistic MD to mesoscopic continuum models.

### [Trajectory Analysis](../trajectory-analysis/SKILL.md)
Computing structural and dynamic properties from simulation data.

### [Vitrimer Bond-Swap Simulation](../vitrimer-bond-swap-simulation/SKILL.md)
Choosing the exchange model, what bond/swap means, and checks before production runs.

## Routing Decision Tree

```
What is the simulation concern?
|
+-- Run one simulation now from a structure file ("run MD on this PDB", "equilibrate this protein")?
|   --> science-suite:md-sim
|
+-- Preparing a classical MD system / topology / ensemble?
|   --> science-suite:md-simulation-setup
|
+-- Choosing, training, or deploying ML interatomic potentials?
|   --> science-suite:ml-force-fields
|
+-- Bridging atomistic, coarse-grained, mesoscale, or continuum models?
|   --> science-suite:multiscale-modeling
|
+-- Extracting RDF/MSD/transport/mechanical observables from trajectories?
|   --> science-suite:trajectory-analysis
|
+-- Designing an equilibrium Green-Kubo transport study (viscosity, relaxation modulus G(t))?
|   --> science-suite:stochastic-dynamics (method), then md-simulation-setup (run setup)
|       and trajectory-analysis (extraction)
|
+-- Driven or history-dependent run: steady or oscillatory shear (LAOS), quench, anneal, aging,
|   training cycles, Kremer-Grest or bond-swap network?
|   --> science-suite:md-simulation-setup (references/network-models.md, references/nonequilibrium-protocols.md),
|       then trajectory-analysis for observables and non-equilibrium-theory for dissipation
|
+-- Does my bond-swap or exchangeable-bond run mean what I think (swap versus Arrhenius exchange,
|   tau_ex versus tau_stress, topology freezing, pre-production checks)?
|   --> science-suite:vitrimer-bond-swap-simulation
|
+-- Memory kernel / generalized Langevin equation from a trajectory?
|   --> science-suite:stochastic-dynamics (references/gle-memory-kernels.md)
|
+-- Entropy production, fluctuation relations, FDT violation, Green-Kubo versus NEMD in a driven run?
|   --> science-suite:non-equilibrium-theory
|
+-- S(q), F(q,t) or g2 against SAXS/XPCS; bond lifetime; stress autocorrelation and relaxation spectrum?
|   --> science-suite:trajectory-analysis (references/scattering-from-trajectories.md,
|       references/network-dynamics-observables.md)
|
+-- Rare-event sampling / weighted ensemble / path sampling / bond-exchange or dissociation rate?
|   --> science-suite:rare-events-sampling
|       (FFS, TIS/RETIS, WE/WESTPA, OPS, AMS, milestoning; see Section 4 here for Python reference stack)
|
+-- Aging and rejuvenation theory (glass-and-collective-dynamics), memory formation and physical learning
|   (physical-learning-systems), via statistical-physics; constitutive fits of network rheology
|   (transient networks, vitrimers, relaxation spectrum): science-suite:continuum-mechanics-and-rheology
|
+-- None of the above / concern is ambiguous?
    --> Delegate to simulation-expert for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Skill Selection Table

| Trigger | Skill |
|---|---|
| LAMMPS, GROMACS, OpenMM setup, topology, ensemble | `science-suite:md-simulation-setup` |
| MLIP, MLFF, MACE, NequIP, ACE, active learning, validating a potential for polymers | `science-suite:ml-force-fields` |
| coarse-graining, MARTINI, DPD, mesoscale | `science-suite:multiscale-modeling` |
| trajectory post-processing, RDF, MSD, viscosity | `science-suite:trajectory-analysis` |
| Green-Kubo transport, G(t), generalized Langevin / memory kernel | `science-suite:stochastic-dynamics` |
| Shear, LAOS, quench, aging, training cycles, Kremer-Grest or bond-swap network set-up | `science-suite:md-simulation-setup` |
| Entropy production, fluctuation theorems, dissipation per cycle | `science-suite:non-equilibrium-theory` |
| S(q), F(q,t), XPCS/SAXS comparison, bond lifetime, relaxation spectrum | `science-suite:trajectory-analysis` |
| Network CG, simulation-to-constitutive-law, unit and time mapping | `science-suite:multiscale-modeling` |
| WESTPA, weighted ensemble, TPS/TIS, rare event, bond-exchange rate | `science-suite:rare-events-sampling` |

## Workflow: nonequilibrium polymer-network study

1. Build and relax the network (Kremer-Grest bead-spring, crosslinks, bond swap): `md-simulation-setup`.
2. Get exchange rates or barriers from an atomistic model: `rare-events-sampling`, with `ml-force-fields` for the potential and its validation.
3. Run the protocol (shear, LAOS, quench, aging, training with controls) on independent replicas: `md-simulation-setup`.
4. Extract `G(t)`, spectra, bond lifetimes, two-time functions, `S(q)`, `F(q,t)`: `trajectory-analysis`.
5. Dissipation and fluctuation checks: `non-equilibrium-theory`; memory kernels: `stochastic-dynamics`.
6. Map to constitutive laws and to physical units and times: `multiscale-modeling`. S(q), F(q,t) and g2 against SAXS/XPCS come from the
   trajectories in step 4 (`trajectory-analysis`), not from this step.

## 1. Molecular Dynamics Workflows

### Force Field Integration
- **Classical**: CHARMM, AMBER, GROMOS.
- **Machine Learning**: NequIP / Allegro / MACE / SchNetPack / PaiNN / fairchem UMA (Python) and ACEpotentials.jl / PotentialLearning.jl / Molly.jl (Julia). See [ML Force Fields](../ml-force-fields/SKILL.md) for the architecture decision matrix and deployment paths.
- **Differentiable**: JAX-MD neighbor lists and energy functions (Python); Molly.jl differentiable MD (Julia).

### HPC Scaling
- **Parallelization**: Domain decomposition and MPI sharded execution.
- **Acceleration**: GPU kernels for neighbor list builds and force calculations.

## 2. Multiscale Modeling & Coarse-Graining

### Scaling Strategies
- **Coarse-Graining (CG)**: Reduce degrees of freedom (e.g., MARTINI, force matching) to reach larger length/time scales.
- **Dissipative Particle Dynamics (DPD)**: Mesoscale simulation for soft matter and fluid dynamics.
- **Scale Coupling**: Concurrent (QM/MM) or sequential (DFT $\to$ MD $\to$ CG) methods.

## 3. Trajectory Generation & Sampling

### Ensemble Control
- **NVE/NVT/NPT**: Proper thermostat and barostat selection for physical ensembles.
- **Replica Exchange**: Parallel tempering for enhanced sampling of rugged landscapes.

### Transition Paths
- **Rare Events**: Forward Flux Sampling, Metadynamics, and Umbrella Sampling workflows.

## 4. Rare-Event Samplers (Python reference stack)

Neither JAX nor Julia has mature native forward-flux / weighted-ensemble samplers. The reference Python tools remain NumPy-era but actively maintained:

| Framework | Methods | MD backends |
|-----------|---------|-------------|
| **WESTPA** (`westpa`) | Weighted Ensemble (WE), adaptive MAB binning, HaMSM/RED post-analysis, unbiased rate constants | AMBER, GROMACS, NAMD, OpenMM |
| **OpenPathSampling** (`openpathsampling`) | TPS, TIS, RETIS, MSTIS, MISTIS, committor analysis, flux calculations | OpenMM (primary) |

```bash
# WESTPA typical workflow
w_init         # create west.h5
w_run          # run WE propagation
w_assign       # assign segments to progress-coordinate bins
w_direct       # direct rate analysis
```

Both support unbiased rate constants and path-ensemble analysis. WESTPA scales to HPC via MPI/ZMQ work managers; OPS stores full path ensembles in NetCDF.

### Agent-based modeling (ABM) with cloning / branching populations

| Framework | Role |
|-----------|------|
| **`mesa`** (`projectmesa/mesa`) | Python ABM reference: `mesa.Agent` / `mesa.Model`, spaces (`MultiGrid`, `SingleGrid`, `ContinuousSpace`, `NetworkGrid`, `HexGrid`, `OrthogonalMoore`), Mesa 3.x `AgentSet` API (`shuffle_do`, `do`, `agg`), `DataCollector` → pandas, and the SolaraViz browser front-end for interactive parameter sweeps |

Use `mesa` for cloning-style rare-event sampling (agent = replica), population-level splitting, and coupled heterogeneous-agent models where WESTPA's flat weighted-ensemble formulation is the wrong shape. `mesa` is NumPy-based — pair with `numpy` / `polars` for analysis, not JAX.

> **JAX-native gap**: A weighted-ensemble sampler leveraging `jax.vmap` for replica parallelism remains an open research opportunity — no mature JAX-native rare-event framework exists.

## Checklist

- [ ] **Cell Lists**: Optimized neighbor search for $O(N)$ scaling.
- [ ] **Symplectic Integration**: For NVE, report normalized energy drift (state the normalization and run length) and check it stays bounded; validate thermostat/barostat runs with ensemble-specific diagnostics, since they exchange energy.
- [ ] **Strong/Weak Scaling**: Benchmarks for HPC efficiency.
- [ ] **Checkpointing**: Periodic state saving for long-running jobs.
