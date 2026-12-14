---
name: trajectory-analysis
disable-model-invocation: true
description: Analyze MD trajectories to extract structural, thermodynamic, mechanical, and transport properties. Use when calculating RDF, MSD, viscosity, or validating simulations against experimental data. Also use when computing diffusion coefficients, density profiles, stress-strain curves, pair correlation functions, or Green-Kubo transport coefficients from simulation output. Use proactively when the user has MD trajectory files and needs post-processing analysis, property extraction, or comparison with experiments.
---

# MD Trajectory Analysis

## Expert Agent

For MD trajectory analysis, property extraction, and simulation validation, delegate to:

- **`simulation-expert`**: Molecular dynamics, trajectory analysis, and HPC simulations.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/simulation-expert.md`

Extract properties from LAMMPS/GROMACS trajectories and validate against experiments.

---

## Analysis Tools

| Tool | Use Case |
|------|----------|
| MDAnalysis | General-purpose Python |
| MDTraj | Fast trajectory processing |
| OVITO | Visualization + analysis |
| GROMACS tools | gmx rdf, msd, energy |

---

## Property Calculations

### Structural (RDF)

```python
import MDAnalysis as mda
from MDAnalysis.analysis import rdf

u = mda.Universe('topology.pdb', 'trajectory.xtc')
oxy = u.select_atoms('name O')
rdf_calc = rdf.InterRDF(oxy, oxy, exclusion_block=(1, 1))  # (1, 1) drops self-pairs for a same-group RDF
rdf_calc.run()
```

### Transport (Diffusion)

```python
import numpy as np
from MDAnalysis.analysis import msd

# EinsteinMSD needs UNWRAPPED, time-continuous coordinates (no jumps across periodic boundaries); making molecules whole in each frame is not enough
msd_calc = msd.EinsteinMSD(u, select='all')
msd_calc.run()
lagtimes = np.arange(msd_calc.n_frames) * u.trajectory.dt  # ps
# Fit only a lag window verified as diffusive (log-log slope of MSD vs lag ~ 1), not the last point
start, stop = 10, 100  # example frame indices; choose the window from the MSD plot
slope = np.polyfit(lagtimes[start:stop], msd_calc.results.timeseries[start:stop], 1)[0]
D = slope / (2 * msd_calc.dim_fac)  # Einstein relation; A^2/ps (1 A^2/ps = 1e-8 m^2/s)
```

---

## Property Types

| Category | Properties |
|----------|------------|
| Structural | RDF g(r), structure factor S(q) |
| Thermodynamic | Density, heat capacity, phase |
| Mechanical | Elastic constants, stress-strain |
| Transport | Diffusion (MSD), viscosity (Green-Kubo) |

---

## GROMACS Analysis

```bash
gmx rdf -f traj.xtc -s topol.tpr -o rdf.xvg
gmx msd -f traj.xtc -s topol.tpr -o msd.xvg
gmx energy -f ener.edr -o energy.xvg
gmx hbond -f traj.xtc -s topol.tpr
```

---

## Experimental Validation

| Simulation | Experiment |
|------------|------------|
| S(q) | SAXS/SANS scattering |
| Viscosity | Rheology |
| Elastic moduli | Mechanical testing |
| Diffusion | NMR/PFG |

## Parallelization

| Task | Strategy | Tooling |
|------|----------|---------|
| **Frame Processing** | Map function over frames | `multiprocessing`, `dask` |
| **Spatial Analysis** | Decomposition by region | MPI (via `mpi4py`) |
| **GPU Acceleration** | RDF/Distance matrices | `numba.cuda`, `cupy` |
| **Vectorization** | NumPy broadcasting | `numpy`, `jax.vmap` |

---

## Checklist

- [ ] Trajectory files loaded correctly
- [ ] Analysis method appropriate for property
- [ ] Sufficient sampling for convergence
- [ ] Statistical errors estimated
- [ ] Compared to experimental data

---

**Version**: 1.0.5
