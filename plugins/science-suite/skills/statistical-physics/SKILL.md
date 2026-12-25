---
name: statistical-physics
description: "Use when a problem needs statistical mechanics or soft-matter theory: partition functions, phase transitions, Monte Carlo sampling, Langevin or Fokker-Planck dynamics, entropy production, active matter, glasses, aging, extreme-value (GEV/GPD) tail fits, memory formation, training and physical learning in materials, or rare-event rates. Also ensembles, critical exponents and finite-size scaling, replica exchange, lattice models and error analysis for correlated samples, equilibration, fluctuation-dissipation and linear-response checks, memory kernels, non-equilibrium fluctuation theorems, bond-exchange rates, or autonomous soft materials (mechanophores, liquid crystal elastomers, self-oscillating gels). For reduction or correlation analysis of measured XPCS, DLS or SAXS data use science-hub; to plan an MD study use advanced-simulations, to run one simulation use md-sim; for rheology or constitutive fits use continuum-mechanics-and-rheology."
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Read the sub-skill the tree selects before looking for inputs or answering.** This hub routes; the method, and which inputs it needs, are in the sub-skill.

# Statistical Physics and Soft Matter

Routes statistical-mechanics and soft-matter theory problems to the sub-skill that covers them.

## Expert Agent

- **`statistical-physicist`**: Specialist for statistical mechanics, field theory, and soft matter.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`
  - *Capabilities*: Equilibrium and non-equilibrium theory, phase transitions, stochastic calculus, active matter, correlation function analysis, and multiscale modeling.

## Core Skills

### [Equilibrium Statistical Mechanics](../equilibrium-statistical-mechanics/SKILL.md)
Equilibrium statistical mechanics: partition functions, phase transitions, critical phenomena, renormalization group, and Monte Carlo samplers (Metropolis / heat-bath / cluster / Wang-Landau / replica exchange) with Julia idiomatic patterns and the Python production handoff.

### [Stochastic Dynamics](../stochastic-dynamics/SKILL.md)
Langevin equations, Fokker-Planck, Brownian motion, stochastic differential equations, the generalized Langevin equation (memory kernels, Markovian embedding), and the stress-relaxation modulus G(t).

### [Non-Equilibrium Theory](../non-equilibrium-theory/SKILL.md)
Driven systems, fluctuation theorems, entropy production and dissipation per cycle, FDT violation and effective temperature, linear response, Green-Kubo versus nonequilibrium measurement.

### [Active Matter](../active-matter/SKILL.md)
Self-propelled particles, collective motion, motility-induced phase separation, and biological active systems.

### Multiscale Modeling
Coarse-graining and bridging micro to macro scales: read `../multiscale-modeling/SKILL.md`.

### [Advanced Simulations](../advanced-simulations/SKILL.md)
MD workflow hub: MD setup, nonequilibrium protocols for polymer networks (shear, LAOS, quench, aging, bond-swap), ML force fields, multiscale bridging, trajectory analysis (S(q), F(q,t), bond lifetimes), Green-Kubo transport. Not for rare-event rates (FFS, TIS, TPS, WE): those go to Rare Events Sampling below.

### [Rare Events Sampling](../rare-events-sampling/SKILL.md)
FFS, TIS / RETIS, TPS, AMS, WE, OPS / WESTPA / pyretis, milestoning, and cloning algorithms for thermally-activated barriers, bond-exchange and dissociation rates, large-deviation statistics, avalanche exponents, self-organized criticality, sandpile models, and crackling noise.

### [Extreme Value Statistics](../extreme-value-statistics/SKILL.md)
GEV (block-maxima) and GPD (peaks-over-threshold) fits, tail-index estimators (Hill / Pickands / moment), return-level plots, non-stationary EVT, and the boundary between power-law SOC and heavy-tail EVT analyses.

### [Glass & Collective Dynamics](../glass-and-collective-dynamics/SKILL.md)
Glass transition, jamming, aging and rejuvenation, waiting-time dependence, dynamical heterogeneity, and percolation theory.

### [Physical Learning Systems](../physical-learning-systems/SKILL.md)
Memory formation and physical learning: return-point and Kovacs memory, training/annealing/shear protocols that write and read memory, coupled learning, contrastive Hebbian learning in physical networks, and plasticity in disordered materials.

### [Interacting Hysteron Simulation](../interacting-hysteron-simulation/SKILL.md)
Interacting two-state hysteron ensembles: quasi-static avalanche update, return-point-memory tests, state-transition graph, limit cycles and multi-period response.

### [Stimuli-Responsive & Autonomous Materials](../stimuli-responsive-autonomous-materials/SKILL.md)
Mechanophores, liquid crystal elastomers, self-oscillating gels, light- and fuel-driven autonomy, and material feedback design.

## Routing Decision Tree

```
What is the statistical physics task?
|
+-- Equilibrium thermodynamics / phase transitions / Monte Carlo sampling
|   (Metropolis / heat-bath / cluster / Wang-Landau / parallel tempering)?
|   Ensembles, partition functions, critical exponents, finite-size scaling, error analysis for correlated
|   samples, and the equilibrium reference for FDT, linear-response and aging tests? Writing a lattice Monte
|   Carlo sampler (Ising, XY), deriving fluctuation-dissipation relations, or checking that a reversible-bond
|   network is equilibrated? (Percolation, its exponents included: the glass and percolation branch below.)
|   --> science-suite:equilibrium-statistical-mechanics
|
+-- Stochastic processes / Langevin / FP equations / generalized Langevin equation / memory kernel
|   / noise-driven or non-Markovian dynamics / stress autocorrelation G(t) (from a trajectory: MD branch)?
|   --> science-suite:stochastic-dynamics
|
+-- Driven / non-equilibrium systems / entropy production / fluctuation theorems / FDT violation /
|   dissipation per cycle / Green-Kubo versus NEMD?
|   --> science-suite:non-equilibrium-theory
|
+-- Self-propelled particles, MIPS, or collective active-matter behavior / biological active systems?
|   --> science-suite:active-matter
|
+-- Coarse-graining / bridging scales?
|   --> science-suite:multiscale-modeling
|
+-- Rare events / barrier crossings / bond-exchange or dissociation rate / FFS / TIS / TPS / WE /
|   large-deviation / avalanche statistics / SOC / crackling noise?
|   --> science-suite:rare-events-sampling
|
+-- Umbrella sampling / free-energy biasing and reweighting (WHAM / MBAR)?
|   --> science-suite:rare-events-sampling (method selection and tool pointers only: no window-setup, overlap-check, or reweighting walkthrough)
|   (replica exchange / parallel tempering: science-suite:equilibrium-statistical-mechanics, equilibrium branch above)
|
+-- Extreme-value distributions on magnitudes (GEV, GPD, tail index, return level)?
|   --> science-suite:extreme-value-statistics
|
+-- Glass transition / jamming / aging and rejuvenation / waiting-time dependence / dynamical
|   heterogeneity / percolation?
|   --> science-suite:glass-and-collective-dynamics
|
+-- Memory formation / history-dependent response / return-point or Kovacs memory / training protocols /
|   physical/energy-based learning / coupled learning / contrastive Hebbian learning in physical networks?
|   --> science-suite:physical-learning-systems
|
+-- Simulate interacting hysterons (return-point violation, state-transition graph, multi-period cycles)?
|   --> science-suite:interacting-hysteron-simulation (protocols that write memory: physical-learning-systems)
|
+-- Mechanophore / liquid crystal elastomer / self-oscillating gel / autonomous or fuel-driven soft material?
|   --> science-suite:stimuli-responsive-autonomous-materials
|
+-- MD workflow design / shear, LAOS, quench or aging protocols / bond-swap networks / ML force fields /
|   trajectory observables (S(q), F(q,t), bond lifetime, relaxation spectrum)?
|   --> science-suite:advanced-simulations
|
+-- Experimental XPCS / DLS / SAXS correlation analysis (g2, two-time function)?
|   Correlation function analysis (FFT correlators, structure factors)?
|   Mathematical foundations of two-point or higher-order correlation functions?
|   S(q), g(r), or χ₄(t) across physical states?
|   O(N log N) algorithms or multi-tau correlator implementation?
|   In situ SAXS/WAXS run: detector images to I(q), anisotropy?
|   Extracting parameters from DLS, SAXS, or microscopy data? Scattering: SAXS/SANS/DLS interpretation.
|   --> read `../correlation-analysis/SKILL.md` (its sub-skills; simulation side: advanced-simulations)
|
+-- Network rheology constitutive models (vitrimers, sticky Rouse, transient networks, DMA)?
|   --> science-suite:science-hub (it routes to the continuum-mechanics hub; this hub does not
|       link there, so the two hubs cannot hand a request back and forth)
|
+-- None of the above / concern is ambiguous?
    --> Delegate to statistical-physicist for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Skill Selection Table

| Task | Skill |
|------|-------|
| Partition functions, RG, criticality, Metropolis / cluster / Wang-Landau / parallel tempering MC, equilibrium FDT and linear response, equilibration checks | `science-suite:equilibrium-statistical-mechanics` |
| Langevin, Fokker-Planck, SDEs, generalized Langevin / memory kernel, G(t) | `science-suite:stochastic-dynamics` |
| Fluctuation theorems, entropy production, dissipation in driven networks, FDT violation | `science-suite:non-equilibrium-theory` |
| Active particles, MIPS, flocking | `science-suite:active-matter` |
| Coarse-graining, EFT | `science-suite:multiscale-modeling` |
| Umbrella sampling, free-energy biasing and reweighting: method selection and tool pointers only (replica exchange: `equilibrium-statistical-mechanics`) | `science-suite:rare-events-sampling` |
| FFS / TIS / WE / cloning / rare events / bond-exchange rate / SOC / avalanche | `science-suite:rare-events-sampling` |
| GEV / GPD / Hill / POT / tail-index / return level | `science-suite:extreme-value-statistics` |
| Glass transition, jamming, aging and rejuvenation, waiting-time dependence, percolation | `science-suite:glass-and-collective-dynamics` |
| Memory formation, return-point / Kovacs memory, coupled learning, physical/energy-based learning, plasticity in disordered materials | `science-suite:physical-learning-systems` |
| Mechanophores, LCEs, self-oscillating or autonomous soft materials | `science-suite:stimuli-responsive-autonomous-materials` |
| Interacting-hysteron simulation, return-point violation, state-transition graph, multi-period cycles | `science-suite:interacting-hysteron-simulation` |
| MD workflow design, nonequilibrium network protocols, ML force fields, trajectory observables | `science-suite:advanced-simulations` |
| Vitrimer, sticky Rouse, transient-network rheology (continuum-mechanics hub) | `science-suite:science-hub` |

### Worked routing: a polymer network under oscillatory shear

| Question | Skill |
|----------|-------|
| Build the Kremer-Grest network, apply LAOS, quench, aging and training cycles | `advanced-simulations` → `md-simulation-setup` |
| Is the stress-strain loop dissipation consistent with the thermostat heat? Is the aging run stationary? | `non-equilibrium-theory`, `equilibrium-statistical-mechanics` |
| Does the monomer or crosslink dynamics need a memory kernel? | `stochastic-dynamics` |
| Bond-exchange rate or barrier, stress-dependent lifetime | `rare-events-sampling` |
| Waiting-time scaling and rejuvenation (theory) / memory write and read-out | `glass-and-collective-dynamics` / `physical-learning-systems` |
| `S(q)`, `F(q,t)` against XPCS, `G(t)` spectrum, bond lifetimes | `advanced-simulations` → `trajectory-analysis` |
| Map to a constitutive law | `multiscale-modeling`; the continuum-mechanics hub through `science-suite:science-hub` |

## Checklist

- [ ] Identify equilibrium vs non-equilibrium before routing
- [ ] Verify thermodynamic limit assumptions are valid for the system size
- [ ] Check detailed balance / broken detailed balance for dynamics classification
- [ ] Confirm simulation ensemble matches physical conditions (NVT, NPT, etc.)
- [ ] Validate coarse-grained models reproduce fine-grained observables
- [ ] Use fluctuation theorems to cross-check non-equilibrium simulation results
- [ ] Document all simulation parameters and random seeds for reproducibility
- [ ] Confirm entropy production calculation is non-negative for irreversible processes
- [ ] Check that Langevin/Fokker-Planck parameters match the physical noise source
- [ ] Validate correlation function analysis against known sum rules and asymptotic behaviors
