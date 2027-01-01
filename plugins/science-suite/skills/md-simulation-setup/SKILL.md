---
name: md-simulation-setup
disable-model-invocation: true
description: Set up classical MD simulations using LAMMPS, GROMACS, and HOOMD-blue for materials, biomolecular and coarse-grained polymer systems. Use when writing input scripts, selecting force fields, configuring ensembles, optimizing parallel execution, building Kremer-Grest bead-spring polymer networks (crosslinks, bond-swap or reversible bonds), or designing nonequilibrium protocols (steady and oscillatory shear, LAOS, quench and anneal, aging runs, training cycles). ML potentials go to ml-force-fields; observables go to trajectory-analysis.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# MD Simulation Setup

## Expert Agent

For setting up, running, and analyzing Molecular Dynamics simulations, delegate to the expert agent:

- **`simulation-expert`**: Unified specialist for Molecular Dynamics and HPC.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/simulation-expert.md`
  - *Capabilities*: Simulation setup (LAMMPS/GROMACS), equilibration protocols, and parallel performance optimization.

## Engine Selection

| Engine | Best For | Force Fields |
|--------|----------|--------------|
| LAMMPS | Metals, polymers, nanomaterials | EAM, Tersoff, ReaxFF, OPLS-AA |
| GROMACS | Biomolecules, solvation | AMBER, CHARMM, OPLS |
| HOOMD-blue | Soft matter, GPU-native | LJ, DPD, custom |
| OpenMM | Biomolecules + ML potentials | AMBER, CHARMM + openmm-ml bridge |
| Molly.jl | Julia-native, differentiable MD | Any `AtomsCalculators.jl` potential |

## ML Interatomic Potentials

For learned potentials (NequIP, MACE, Allegro, SchNet, PaiNN, fairchem UMA, ACE) that replace classical force fields in these engines, see [ML Force Fields](../ml-force-fields/SKILL.md). Typical deployment: `pair_style mliap unified` (NequIP/Allegro), `pair_style mace` (MACE), `pair_style pace` (ACE), OpenMM via `openmm-ml`, or Molly.jl via `AtomsCalculators.jl`.

## LAMMPS

```lammps
units metal
atom_style atomic
read_data system.data
pair_style eam/alloy
pair_coeff * * Al_zhou.eam.alloy Al
minimize 1.0e-4 1.0e-6 1000 10000
velocity all create 300.0 12345
fix 1 all nvt temp 300.0 300.0 0.1
timestep 0.001
run 10000  # Equilibration
unfix 1
fix 2 all npt temp 300.0 300.0 0.1 iso 1.0 1.0 1.0
dump 1 all custom 1000 dump.lammpstrj id type x y z
run 1000000  # Production
```

## GROMACS

```bash
# Needs your own ions.mdp, em.mdp, nvt.mdp, npt.mdp and md.mdp (ions.mdp can be a copy of em.mdp)
gmx pdb2gmx -f protein.pdb -o conf.gro -ff amber99sb-ildn -water tip3p
gmx editconf -f conf.gro -o box.gro -d 1.0 -bt cubic
gmx solvate -cp box.gro -cs spc216.gro -o solv.gro -p topol.top
gmx grompp -f ions.mdp -c solv.gro -p topol.top -o ions.tpr
echo SOL | gmx genion -s ions.tpr -o solv_ions.gro -p topol.top -pname NA -nname CL -neutral
gmx grompp -f em.mdp -c solv_ions.gro -p topol.top -o em.tpr && gmx mdrun -deffnm em
gmx grompp -f nvt.mdp -c em.gro -r em.gro -p topol.top -o nvt.tpr && gmx mdrun -deffnm nvt
gmx grompp -f npt.mdp -c nvt.gro -r nvt.gro -t nvt.cpt -p topol.top -o npt.tpr && gmx mdrun -deffnm npt
gmx grompp -f md.mdp -c npt.gro -t npt.cpt -p topol.top -o md.tpr && gmx mdrun -deffnm md -nb gpu
```

## Polymer networks and nonequilibrium protocols

Coarse-grained (Kremer-Grest) networks use `units lj`, FENE bonds (`K = 30 ε/σ²`, `R₀ = 1.5 σ`), WCA repulsion
cut at `2^(1/6) σ`, `special_bonds fene`, `k_BT = 1`, `Δt ≈ 0.005-0.012 τ`, Langevin thermostat. Reversible or exchangeable crosslinks:
`fix bond/swap` (Metropolis swap of two bonds; all four beads in the group and A1, B1 with the same molecule ID and A2, B2 with the same molecule ID, `special_bonds` 0 1 1, `newton on off`, no dihedrals, at most one swap per processor per call),
`fix bond/create` and `fix bond/break` (rule-based, no energy function), or attractive stickers. History-dependent runs:

| Protocol | Core commands (LAMMPS) | Key rule |
|----------|------------------------|----------|
| Steady shear | `fix deform 0 xy erate γ̇ units box remap v` + `fix nvt/sllod`, `compute temp/deform` | profile-unbiased thermostat; `σ_xy = −P_xy`; N = 0 for NEMD |
| LAOS | `fix deform 0 xy wiggle A Tp units box remap v` + `fix nvt/sllod ... kick no`; `γ₀ = A/L_y`, `ω = 2π/Tp` | wiggle is incompatible with `kick yes` (the default); integer cycles, discard transients |
| Quench / anneal | thermostat `Tstart Tstop` ramp, then hold | waiting time zero at end of ramp; report cooling rate |
| Aging | restart files at log-spaced `t_w` | origin fixed at `t_w`; replicas, not time-origin averages |
| Training / memory | `n_c` cycles at `γ_t`, read out on copies | aging control at `γ = 0` is mandatory |

Older LAMMPS versions lack the `kick` keyword and N = 0; use `deform 1` there. Details, scripts (unrun templates; syntax checked against the LAMMPS manual), exchange-rate calibration and pitfalls:

- `references/network-models.md`: KG parameters, network construction, reversible and bond-swap setups, rate calibration.
- `references/nonequilibrium-protocols.md`: shear, LAOS, quench, Kovacs, aging, training and read-out, controls.

## Equilibration

| Stage | Purpose | Duration |
|-------|---------|----------|
| Minimization | Remove clashes | Fmax < 10 kJ/mol/nm |
| NVT | Heat to T | 100-500 ps |
| NPT | Equilibrate density | 1-5 ns |
| Production | Data collection | 10-100+ ns |

## Parameters

| Parameter | Value |
|-----------|-------|
| Timestep (all-atom) | 2 fs with SHAKE/LINCS |
| Timestep (no constraints) | 0.5-1 fs |
| Thermostat | Nosé-Hoover (τ = 0.1-1.0 ps) |
| Barostat | Parrinello-Rahman (τ = 1-2 ps) |
| VDW cutoff | 1.0-1.4 nm |
| Electrostatics | PME, cutoff 1.0-1.2 nm |

## Parallelization Settings

| Engine | Strategy | Command/Flag |
|--------|----------|--------------|
| **LAMMPS** | MPI + OpenMP | `mpirun -np 4 lmp_mpi -sf omp -pk omp 2` |
| **GROMACS** | GPU Offload | `gmx mdrun -nb gpu -pme gpu -bonded gpu` |
| **HOOMD** | Multi-GPU | `mpirun -np 4 python run.py` with `hoomd.device.GPU()` on every rank (one GPU per rank) |
| **OpenMM** | CUDA | `Platform.getPlatformByName('CUDA')` |

## Parallel

| Engine | MPI | GPU |
|--------|-----|-----|
| LAMMPS | `mpirun -np 16 lmp -in script` | `-sf gpu -pk gpu 4` |
| GROMACS | `-ntmpi 4 -ntomp 8` | `-nb gpu -pme gpu` |
| HOOMD | `mpirun -np 4 python run.py` | `hoomd.device.GPU()` (picks the GPU from the local MPI rank) |

## Troubleshooting

| Problem | Solution |
|---------|----------|
| System explodes | Minimize first, reduce timestep |
| T/P oscillations | Longer coupling time |
| Slow performance | Optimize neighbor list |
| Density drift | Longer equilibration |

**Outcome**: Properly configured MD simulation with appropriate force field, equilibration, and parallelization

## Routing Decision Tree

```text
Set up classical MD (worked setup: LAMMPS / GROMACS; HOOMD-blue and OpenMM appear only in the selection and parallelization tables above)?
  → This skill (science-suite:md-simulation-setup)

Replace classical force field with ML potential (NequIP, MACE, ACE)?
  → science-suite:ml-force-fields (../ml-force-fields/SKILL.md)

Analyze trajectory after the simulation?
  → science-suite:trajectory-analysis (../trajectory-analysis/SKILL.md)

Bridge atomistic → mesoscale / coarse-grained model?
  → science-suite:multiscale-modeling (../multiscale-modeling/SKILL.md)

Choose or verify the exchange model of a bond-swap network?
  → science-suite:vitrimer-bond-swap-simulation (../vitrimer-bond-swap-simulation/SKILL.md)

Bond-exchange rate or barrier from an atomistic model?
  → science-suite:rare-events-sampling (../rare-events-sampling/SKILL.md)

Polymer network, shear/LAOS, quench, aging or training run?
  → This skill, references/network-models.md and references/nonequilibrium-protocols.md
```

## Checklist

- [ ] Verify force field selection is appropriate for the system (EAM for metals, AMBER/CHARMM for biomolecules)
- [ ] Confirm energy minimization converges (Fmax < 10 kJ/mol/nm) before dynamics
- [ ] Check that timestep respects constraints: 2 fs with SHAKE/LINCS, 0.5-1 fs without
- [ ] Validate NVT equilibration reaches target temperature with stable fluctuations
- [ ] Ensure NPT equilibration produces stable density before production run
- [ ] Verify thermostat and barostat coupling constants match system relaxation timescales
- [ ] Confirm electrostatics use PME with appropriate cutoff (1.0-1.2 nm)
- [ ] Check parallel decomposition efficiency: MPI ranks match domain decomposition
- [ ] Validate trajectory output frequency balances storage cost with analysis resolution
