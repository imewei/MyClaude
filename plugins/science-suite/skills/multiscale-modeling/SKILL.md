---
name: multiscale-modeling
disable-model-invocation: true
description: Bridge atomistic MD to mesoscale using coarse-graining and DPD. Use when developing CG models, implementing DPD simulations, or coupling scales. Also use when building MARTINI models, performing force matching, designing sequential or concurrent multiscale workflows, or simulating soft matter and polymers at mesoscale. Use proactively when the user needs to connect molecular-level detail to larger-scale behavior, even if they only mention "coarse-graining" or "mesoscale."
---

# Multiscale Modeling

## Expert Agent

For coarse-graining, DPD, and multiscale simulation methods, delegate to:

- **`simulation-expert`**: Molecular dynamics, HPC, and multiscale simulation techniques.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/simulation-expert.md`

Coarse-graining and mesoscale methods bridging atomistic to continuum.

---

## Methods Overview

| Method | Scale | Application |
|--------|-------|-------------|
| Coarse-Graining | nm → 10nm | Polymers, proteins |
| DPD | 1-100 nm | Soft matter, surfactants |
| Nanoscale DEM | < 25 nm | Nanoparticle aggregation (overview only; no workflow in this skill) |
| QM/MM | Å → nm | Reactions at interfaces (overview only; no workflow in this skill) |

---

## Coarse-Graining

**Methods**: Force matching, relative entropy, MARTINI

**Workflow**:
1. All-atom MD reference
2. Define mapping (e.g., 4 atoms → 1 bead)
3. Parameterize CG potential
4. Validate structure/thermodynamics
5. Backmapping for atomistic detail

---

## DPD (Dissipative Particle Dynamics)

```python
# HOOMD-blue v3+ DPD (the random seed is set on hoomd.Simulation, not on the pair force)
import hoomd
nl = hoomd.md.nlist.Cell(buffer=0.4)
dpd = hoomd.md.pair.DPD(nlist=nl, kT=1.0, default_r_cut=1.0)
dpd.params[('A', 'A')] = dict(A=25.0, gamma=4.5)
```

**Forces**: F = F_C + F_D + F_R
**Parameterization**: χ-parameter → a_ij repulsion

---

## Scale Coupling

| Coupling | Strategy |
|----------|----------|
| Sequential | DFT → MD → CG → Continuum |
| Concurrent | QM/MM boundary |
| Adaptive | Resolution switching |

## Parallelization Strategy

| Method | Implementation |
|--------|----------------|
| **Domain Decomposition** | Spatial splitting (MPI) for massive systems |
| **Replica Exchange** | Parallel simulations at different temperatures |
| **Force Decomposition** | Distribute force calculation loops (OpenMP) |
| **GPU Acceleration** | Offload non-bonded interactions (CUDA) |

---

## Checklist

- [ ] Mapping scheme defined
- [ ] CG potential validated
- [ ] Thermodynamic properties preserved
- [ ] Backmapping tested if needed

---

**Version**: 1.0.5
