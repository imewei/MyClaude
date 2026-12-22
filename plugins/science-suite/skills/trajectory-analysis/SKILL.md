---
name: trajectory-analysis
disable-model-invocation: true
description: Analyze MD trajectories to extract structural, thermodynamic, mechanical, and transport properties. Use when calculating RDF, MSD, viscosity, diffusion coefficients, density profiles, stress-strain curves, or Green-Kubo coefficients, or validating simulations against experimental data. Also for polymer-network observables, namely S(q) and the intermediate scattering function F(q,t) to compare with SAXS, XPCS and DLS g2, relaxation modulus G(t) from the connected stress autocorrelation and relaxation spectra, bond lifetime and partner exchange, two-time aging correlations, LAOS harmonics. Use proactively on trajectory files; reducing or fitting experimental g2 data goes to correlation-experimental-data.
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
| Structural | RDF g(r), structure factor S(q), network connectivity graph |
| Thermodynamic | Density, heat capacity, phase |
| Mechanical | Elastic constants, stress-strain |
| Transport | Diffusion (MSD), viscosity and relaxation modulus G(t) (Green-Kubo) |
| Dynamic | F(q,t), F_s(q,t), two-time functions, bond lifetimes, LAOS harmonics |

---

## Network and nonequilibrium observables

| Observable | Definition | Main trap |
|------------|------------|-----------|
| S(q) | ⟨\|ρ_q\|²⟩/(N b²) for a common weight b (/N when b_j = 1), ρ_q = Σ_j b_j e^(−iq·r_j), q = 2πn/L | bead form factor and contrast; do not transform a truncated g(r) |
| F(q,t) | ⟨ρ_q(t)ρ_q*(0)⟩/(N b²) (same divisor as S), F(q,0) = S(q); F_s uses single-particle phases | XPCS/DLS see the collective F, not F_s |
| g₂ | ⟨I(t)I(t+τ)⟩/⟨I⟩²; g₂ − 1 = β\|F/S\|² only for a fully dynamic, Gaussian-field sample | frozen structure adds a static term, g₂ − 1 = β\|X + (1−X)f_d\|² (plateau βX²); aging needs a two-time function averaged over q, not time origins |
| G(t) | liquid: (V/kT)⟨σ_xy(t)σ_xy(0)⟩; solid or permanent network: G = G_eq + C(t), connected C = (V/kT)⟨δσ(t)δσ(0)⟩ → 0; G*(ω) = iω∫(G − G_eq)e^(−iωt)dt + G_eq | raw autocorrelation plateaus at the quenched-stress variance, not at G_eq; ∫G diverges; see `non-equilibrium-theory` `references/dissipation-and-fluctuation-relations.md` |
| Bond lifetime | continuous C_C(t) (first passage) vs intermittent C_I(t) (rebinding counts) | censoring; τ_C ≠ τ_ex ≠ τ_s |
| Cooperative rearrangement | χ₄(t) = N Var[Q(t)], Q the particle overlap; D²_min(i) = min_J Σ_j \|r_ij(t) − J r_ij(0)\|² over neighbours j | χ₄ depends on ensemble and overlap window; under shear remove the affine part before Q; see [glass-and-collective-dynamics](../glass-and-collective-dynamics/SKILL.md) |
| LAOS | σ = γ₀Σ_odd[G'ₙ sin nωt + G''ₙ cos nωt]; ∮σ dγ = πγ₀²G''₁ | integer cycles, transients |

Aging: fix the origin at the waiting time t_w and average over replicas, never over time origins. Spectra and KWW fits:
bootstrap over independent replicas and state the fit window.

- `references/scattering-from-trajectories.md`: exact S(q), F(q,t), F_s, g₂ (Siegert and heterodyne) definitions, XPCS-style
  two-time functions from the q-shell, shear and units caveats, run-checked numpy code. Open before comparing with SAXS or XPCS.
- `references/network-dynamics-observables.md`: bond-lifetime correlations, G(t) to G*(ω) and relaxation spectrum (NNLS), KWW
  bootstrap, aging exponent, LAOS harmonic projection, run-checked code. Open for any network or aging analysis.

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
| S(q), F(q,t) | SAXS/SANS; XPCS/DLS g₂ (see the reference) |
| Viscosity, G(t), G*(ω) | Rheology (linear regime only) |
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
- [ ] Time origin appropriate (fixed `t_w` for aging systems, averaged only if stationary)

---

**Version**: 1.0.5
