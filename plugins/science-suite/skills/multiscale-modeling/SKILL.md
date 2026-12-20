---
name: multiscale-modeling
disable-model-invocation: true
description: Bridge atomistic MD to mesoscale using coarse-graining and DPD. Use when developing CG models (force matching, relative entropy, iterative Boltzmann inversion, MARTINI), implementing DPD simulations, or coupling scales. Also for bead-spring polymer-network models, mapping simulation units and time to physical units, passing simulation results to constitutive laws (relaxation spectrum, generalized Maxwell, transient networks), and connecting CG structure and dynamics to SAXS and XPCS. Use proactively when the user needs to connect molecular-level detail to larger-scale behavior, even if they only mention "coarse-graining" or "mesoscale."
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

**Definitions** (details in `references/polymer-network-bridging.md`):
- Iterative Boltzmann inversion: `U_{i+1} = U_i + k_BT ln[g_i(r)/g_target(r)]`; one state point, pair structure only.
- Force matching: minimise `⟨Σ_I |F_I^ref − F_I^CG(M(r))|²⟩`; the minimiser is the conditional mean force (many-body PMF).
- Relative entropy: gradient `β(⟨∂U_CG/∂λ⟩_AA − ⟨∂U_CG/∂λ⟩_CG)`.
- The CG potential is a free energy (state-point dependent). Dynamics are not preserved: eliminated degrees of freedom
  become friction and memory (see `stochastic-dynamics`), so CG time runs fast by an observable-dependent factor. A single
  time rescaling is a heuristic; check a second observable.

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

## Polymer networks: simulation to constitutive law and scattering

| Target | Route | Where |
|--------|-------|-------|
| Linear viscoelastic law | `G(t)` from step strain, oscillatory runs, or the stress autocorrelation (liquid: `G = (V/kT)⟨σσ⟩`; solid: `G = G_eq + C(t)`, connected `C`, `G_eq = μ_A − μ_F`); fit `G_eq + Σ g_i e^(−t/τ_i)`; Boltzmann superposition `σ = ∫G(t−s)γ̇(s)ds` | reference; `non-equilibrium-theory`, `trajectory-analysis` |
| Transient-network parameters | `ν`, `G₀ = νk_BT` (affine), `k_off` from continuous bond lifetime, `η₀ = Σ g_iτ_i` | reference; `transient-networks-and-can` |
| Nonlinear law | LAOS and steady-shear data plus stress-dependent exchange rate | `md-simulation-setup`, `rare-events-sampling` |
| SAXS / XPCS | `S(q)`, `F(q,t)` with bead form factor; compare shape and scaling, not absolute time | `trajectory-analysis` |
| Units | choose `σ`, `ε = k_BT`; stress unit `ε/σ³` (≈ 4 MPa for 1 nm, 298 K) | reference |

Unit and time mapping are modelling choices: report them. Errors in `G(t)` are correlated across lags, so use a replica
bootstrap rather than a diagonal likelihood.

- `references/polymer-network-bridging.md`: CG method definitions and limits, the simulation-to-constitutive-law steps, an
  illustrative NumPyro generalized-Maxwell fit, and the scattering-comparison rules. Open before mapping a network simulation
  to a continuum model or to experiment.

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
- [ ] Unit and time mapping recorded; a second dynamic observable checked under the same rescaling

---

**Version**: 1.0.5
