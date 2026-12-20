---
name: md-sim
description: Set up and run one molecular dynamics simulation end to end, covering topology prep, force field selection, equilibration protocol and trajectory analysis. Use when the user wants a simulation actually executed from a structure file, e.g. "run MD on this PDB" or "equilibrate this protein". For reference guidance on force fields, multiscale methods or rare events use advanced-simulations; designing polymer-network or nonequilibrium runs (shear, LAOS, quench, aging, bond-swap) is also advanced-simulations, not this command.
argument-hint: "[--engine gromacs|openmm|jax-md] [--system path/to/pdb] [--steps N]"
allowed-tools: ["Read", "Write", "Bash", "Edit", "Glob"]
---

# /md-sim — Molecular Dynamics Simulation

Routes to `simulation-expert` via `science-suite:simulation-and-hpc` → `md-simulation-setup`.
That sub-skill is slash-only, so the Skill tool will not load it: for `gromacs` and `openmm` read
`${CLAUDE_PLUGIN_ROOT}/skills/md-simulation-setup/SKILL.md`; for `jax-md` see Reference below.

**Arguments:** $ARGUMENTS

## Usage

```bash
/md-sim --engine gromacs --system protein.pdb --steps 50000
/md-sim --engine jax-md --system lj_fluid.pdb --steps 100000
/md-sim --engine openmm --system membrane.pdb --steps 200000
```

## What This Does

1. Reads the `--system` PDB file and validates topology
2. Selects force field appropriate for the molecular system
3. Generates equilibration protocol (energy minimization → NVT → NPT, or another ensemble the system's constraints require, e.g. a semi-isotropic barostat for membranes; fixed-volume systems such as the `jax-md` route stop at NVE/NVT)
4. Runs production MD for `--steps` steps
5. Outputs trajectory file and basic analysis (RMSD, energy)

## Engine Routing

| `--engine` | Routes To | Notes |
|---|---|---|
| `gromacs` | simulation-expert | GROMACS `.mdp` file generation |
| `openmm` | simulation-expert | Python OpenMM system builder |
| `jax-md` | simulation-expert → jax-pro | JAX-MD + NVE/NVT ensemble |

## Reference

For `gromacs`, force-field choice and the equilibration protocol are in the `md-simulation-setup`
sub-skill named above; it names the `.mdp` settings but ships no template files. For `openmm` that sub-skill gives only force-field and platform selection tables, no worked setup. For `jax-md`, read
`${CLAUDE_PLUGIN_ROOT}/skills/jax-physics-applications/SKILL.md` instead. JAX-MD has no PDB or topology reader: positions and box
must be loaded into arrays (e.g. with MDAnalysis), and the energy function, parameters, and units are defined explicitly in code,
so `jax-md` suits simple systems such as Lennard-Jones fluids, not biomolecular force fields.

## Not covered by this command

Polymer-network builds and history-dependent protocols (steady or oscillatory shear, quench and aging, bond-swap networks,
training cycles) have no `--engine` option here. Design them through `science-suite:advanced-simulations`, which points to the
`md-simulation-setup` references for the LAMMPS commands.
