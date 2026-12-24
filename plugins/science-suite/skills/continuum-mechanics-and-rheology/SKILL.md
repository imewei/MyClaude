---
name: continuum-mechanics-and-rheology
description: Meta-orchestrator for continuum mechanics, FEM/FEA, constitutive modeling, rheology/DMA, transient networks, nanocomposites, polymer network synthesis and dielectric spectroscopy. Use when designing a dynamic network, reading dielectric spectra, formulating finite element models, fitting viscoelastic, hyperelastic or history-dependent laws (relaxation spectrum, Kohlrausch, thixotropy, Mullins), reading LAOS or DMA data, judging whether time-temperature superposition holds, relating bond lifetime to relaxation time and modulus in vitrimers, associative networks or gels, or predicting nanocomposite properties. Aging, memory formation and physical learning go to statistical-physics-hub; XPCS and scattering correlation analysis to science-hub.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Continuum Mechanics & Rheology Hub

Orchestrator for continuum-scale materials engineering. Routes problems to the appropriate specialized skill.

## Expert Agent

- **`continuum-mechanics-engineer`**: Specialist for FEM, constitutive modeling, DMA/rheology, transient networks, and nanocomposites.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/continuum-mechanics-engineer.md`
  - *Capabilities*: Weak-form PDE discretization, hyperelastic/viscoelastic constitutive fitting, transient-network rheology, effective-medium composite modeling.

## Core Skills

### [FEM/FEA](../fem-fea/SKILL.md)
Weak-form formulation, mesh convergence, element selection, nonlinear solvers. For mesh-connectivity graph representations, see [Graph Theory](../graph-theory/SKILL.md).

### [Constitutive Equations](../constitutive-equations/SKILL.md)
Linear/nonlinear viscoelasticity, hyperelastic models (Neo-Hookean, Mooney-Rivlin), Prony series fitting, relaxation/retardation-spectrum inversion and why it is non-unique, Kohlrausch, Havriliak-Negami and fractional forms, honest uncertainty on relaxation times (Optimistix, NumPyro), history-dependent models (thixotropy structure kinetics, Mullins-type softening, structure-variable networks), bond lifetime to relaxation time to modulus.

### [DMA & Rheology](../dma-rheology/SKILL.md)
Storage/loss modulus interpretation, oscillatory shear from SAOS to MAOS and LAOS (Lissajous curves, Fourier-transform rheology, intra-cycle elastic and viscous measures), amplitude sweeps and history, shear and extensional flow curves.

### [Harmonic Response & Superposition](../harmonic-response-superposition/SKILL.md)
Complex modulus under harmonic loading, WLF and Arrhenius time-temperature superposition, master curves with shift-factor uncertainty, and where superposition fails (thermorheological complexity, exchange vs segmental activation energies, aging).

### [Transient Networks & CAN](../transient-networks-and-can/SKILL.md)
Physical gels, covalent adaptable networks (vitrimers), bond-exchange kinetics, sticky Rouse and Green-Tobolsky models.

### [Nanocomposites & Adaptive Materials](../nanocomposites-and-adaptive-materials/SKILL.md)
Effective-medium theory (Halpin-Tsai, Mori-Tanaka), percolation-aware property prediction, self-healing composites.

### [Polymer Network Synthesis](../polymer-network-synthesis/SKILL.md)
Exchange-chemistry choice, stoichiometry and gel point, synthesis routes, grafted particles, characterization.

### [Dielectric Spectroscopy](../dielectric-spectroscopy/SKILL.md)
Segmental, secondary, interfacial and conductivity processes; Havriliak-Negami analysis; comparison with mechanical spectra.

### Neighbouring skills outside this hub
[Glass & Collective Dynamics](../glass-and-collective-dynamics/SKILL.md) (aging, rejuvenation, jamming) and [Physical Learning Systems](../physical-learning-systems/SKILL.md) (memory formation, coupled learning), both entered through `statistical-physics-hub`; [Correlation: Experimental Data](../correlation-experimental-data/SKILL.md) (XPCS, DLS, SAXS), entered through `science-hub`. This hub supplies the stress law and rheology for them; it does not re-derive their physics.

## Routing Decision Tree

```
What is the continuum-mechanics task?
|
+-- Mesh-connectivity graph representation / spectral graph theory?
|   --> science-suite:graph-theory
|
+-- Weak-form discretization / mesh / convergence?
|   --> science-suite:fem-fea
|
+-- Are the fitted parameters determined by the data (huge covariance, correlated tau and beta,
|   profile likelihood, Fisher information)?
|   --> science-suite:parameter-identifiability
|
+-- Stress-strain law selection / fitting (elastic, hyperelastic, viscoelastic)?
|   --> science-suite:constitutive-equations
|
+-- Relaxation/retardation spectrum, Prony non-uniqueness, Kohlrausch/Havriliak-Negami/fractional
|   form, uncertainty on relaxation times (Optimistix, NumPyro)?
|   --> science-suite:constitutive-equations
|
+-- History-dependent response: thixotropy, structure variable, Mullins-type softening,
|   bond lifetime -> relaxation time -> modulus?
|   --> science-suite:constitutive-equations (kinetics of the bonds themselves:
|       science-suite:transient-networks-and-can)
|
+-- DMA data (storage/loss modulus, tan delta) / rheology (shear, extensional)?
|   --> science-suite:dma-rheology
|
+-- Nonlinear oscillatory rheology: MAOS/LAOS, Lissajous curves, FT rheology, higher harmonics,
|   intra-cycle stiffening/thickening, amplitude-sweep hysteresis?
|   --> science-suite:dma-rheology
|
+-- Harmonic/complex modulus / time-temperature superposition / master curves?
|   --> science-suite:harmonic-response-superposition
|
+-- Does TTS hold? Thermorheological complexity, vitrimer or sticker activation energy vs
|   segmental WLF, vertical shifts, Boltzmann superposition under aging?
|   --> science-suite:harmonic-response-superposition
|
+-- Designing or synthesizing a network: which dynamic bond, gel point, graft density, characterization?
|   --> science-suite:polymer-network-synthesis
|
+-- Dielectric spectroscopy, permittivity, loss peak, Maxwell-Wagner-Sillars, conductivity?
|   --> science-suite:dielectric-spectroscopy
|
+-- Physical gel / vitrimer / covalent adaptable network / bond-exchange kinetics?
|   --> science-suite:transient-networks-and-can
|
+-- Filler-matrix composite / effective modulus / percolation threshold for properties?
|   --> science-suite:nanocomposites-and-adaptive-materials
|
+-- Glassy aging, rejuvenation, jamming, Kovacs or return-point memory?
|   --> science-suite:statistical-physics-hub (glass-and-collective-dynamics)
|
+-- Memory formation by training protocol / coupled or physical learning?
|   --> science-suite:statistical-physics-hub (physical-learning-systems)
|
+-- XPCS two-time correlation, in situ SAXS/DLS correlation functions?
|   --> science-suite:science-hub (correlation-analysis, correlation-experimental-data)
|
+-- None of the above / concern is ambiguous?
    --> Delegate to continuum-mechanics-engineer for open-ended triage.
```

Typical chain for an associative network or vitrimer: amplitude sweep and LAOS (`dma-rheology`) -> frequency sweeps at several temperatures and a superposition test (`harmonic-response-superposition`) -> spectrum or empirical form with intervals (`constitutive-equations`) -> bond lifetime and strand density from the spectrum (`constitutive-equations`, `transient-networks-and-can`) -> history-dependent model if the response depends on protocol (`constitutive-equations`).

## Skill Selection Table

| Task | Skill |
|------|-------|
| Weak form, mesh, FEniCS/Gridap.jl | `science-suite:fem-fea` |
| Neo-Hookean, Mooney-Rivlin, Prony series | `science-suite:constitutive-equations` |
| Relaxation spectrum, Kohlrausch, Havriliak-Negami, fractional, uncertainty on relaxation times | `science-suite:constitutive-equations` |
| Thixotropy, structure kinetics, Mullins softening, bond lifetime to modulus | `science-suite:constitutive-equations` |
| Parameter identifiability, profile likelihood, Fisher information, huge covariance | `science-suite:parameter-identifiability` |
| Storage/loss modulus, oscillatory rheology | `science-suite:dma-rheology` |
| SAOS/MAOS/LAOS, Lissajous, FT rheology, higher harmonics | `science-suite:dma-rheology` |
| WLF equation, master curves, shift-factor uncertainty | `science-suite:harmonic-response-superposition` |
| TTS breakdown, thermorheological complexity, Boltzmann superposition limits | `science-suite:harmonic-response-superposition` |
| Vitrimer, bond exchange, sticky Rouse | `science-suite:transient-networks-and-can` |
| Network design, exchange chemistry, gel point, graft density | `science-suite:polymer-network-synthesis` |
| Broadband dielectric spectroscopy | `science-suite:dielectric-spectroscopy` |
| Halpin-Tsai, Mori-Tanaka, percolation | `science-suite:nanocomposites-and-adaptive-materials` |
| Mesh-connectivity graph representations, spectral graph theory | `science-suite:graph-theory` |
| Aging, rejuvenation, jamming, Kovacs | `science-suite:statistical-physics-hub` -> `glass-and-collective-dynamics` |
| Memory formation, physical or coupled learning | `science-suite:statistical-physics-hub` -> `physical-learning-systems` |
| XPCS two-time correlation, DLS/SAXS correlation analysis | `science-suite:science-hub` -> `correlation-experimental-data` |

## Checklist

- [ ] Identify discretization vs. constitutive-modeling vs. experimental-interpretation before routing
- [ ] Confirm whether the material is elastic, viscoelastic, or exhibits bond-exchange dynamics before selecting a constitutive model
- [ ] Before linear fits (spectrum, Prony, master curve), confirm the data are inside the linear regime and the sample is not aging; otherwise route to the history-dependent route above
- [ ] Report relaxation-time information as functionals with intervals (viscosity, mean time, loss-peak position), not as single mode times from a free Prony fit
- [ ] Cross-check percolation/composite claims with `statistical-physics-hub` rather than re-deriving percolation theory here
- [ ] Verify mesh convergence for any FEM result before reporting it as final
