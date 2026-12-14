---
name: md-simulation-setup
disable-model-invocation: true
description: Set up classical MD simulations using LAMMPS, GROMACS, and HOOMD-blue for materials and biomolecular systems. Use when writing input scripts, selecting force fields, configuring ensembles, or optimizing parallel execution.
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
| **HOOMD** | Multi-GPU | `hoomd.communicator.Communicator(ranks=[...])` |
| **OpenMM** | CUDA | `Platform.getPlatformByName('CUDA')` |

## Parallel

| Engine | MPI | GPU |
|--------|-----|-----|
| LAMMPS | `mpirun -np 16 lmp -in script` | `-sf gpu -pk gpu 4` |
| GROMACS | `-ntmpi 4 -ntomp 8` | `-nb gpu -pme gpu` |
| HOOMD | N/A | `--mode=gpu --gpu=0,1` |

## Troubleshooting

| Problem | Solution |
|---------|----------|
| System explodes | Minimize first, reduce timestep |
| T/P oscillations | Longer coupling time |
| Slow performance | Optimize neighbor list |
| Density drift | Longer equilibration |

**Outcome**: Properly configured MD simulation with appropriate force field, equilibration, and parallelization

## Routing Decision Tree

```
Set up classical MD (worked setup: LAMMPS / GROMACS; HOOMD-blue and OpenMM appear only in the selection and parallelization tables above)?
  → This skill (science-suite:md-simulation-setup)

Replace classical force field with ML potential (NequIP, MACE, ACE)?
  → science-suite:ml-force-fields (../ml-force-fields/SKILL.md)

Analyze trajectory after the simulation?
  → science-suite:trajectory-analysis (../trajectory-analysis/SKILL.md)

Bridge atomistic → mesoscale / coarse-grained model?
  → science-suite:multiscale-modeling (../multiscale-modeling/SKILL.md)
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
