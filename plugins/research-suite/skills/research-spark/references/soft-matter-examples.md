# Worked domain notes: adaptive soft matter

Use for projects on memory formation, history-dependent response, physical learning, aging and rejuvenation, polymer networks and nanocomposites, rheology, or in situ SAXS, WAXS, GISAXS and XPCS. Nothing here changes a stage name, an artifact filename or the state file. Each row says where the domain detail lives, so it is stated once.

## What changes at each stage

| Stage | Domain note | Detail |
|---|---|---|
| 1 to 3 | Ask for what soft-matter notes omit: specimen preparation and thermal or mechanical history, age at measurement, run order, replicate count, instrument settings. Their absence is an empty category or an Unknown, not something to fill. | `../../spark-articulator/references/soft-matter-examples.md` |
| 4 | Memory, aging, learning and "shape memory" share words with unrelated fields. Search by term family, then check each hit against regime (experiment or simulation), system class, protocol and measured quantity before calling it SOLVED. | `../../landscape-scanner/references/soft-matter-vocabulary.md` |
| 5 | In the feasibility score count specimens × conditions × reads × (exposure + readout + reload) against the hours available. Cut conditions before replicate specimens. | none |
| 6, 7 | A memory or learning claim names its read-out, controls, nulls and how the memory fades; "the network learned" has explicit falsifiers. | `../../falsifiable-claim/references/memory-and-learning-claims.md` |
| 7 (Fermi screen) | Rows that usually decide feasibility: expected effect against specimen-to-specimen spread (from a lab pilot, not from scan noise); counts per pixel per frame and speckle contrast against the shortest delay time the claim needs (XPCS trades coherence against flux, and flux raises dose); cumulative dose against a damage threshold from a repeated-exposure test; hours needed against hours allocated. | none |
| 8 | Cheapest pilot first: a laboratory rheometer, a laboratory-source scattering run or a simulation, before beamtime. | `../../experiment-designer/references/history-dependent-design.md`, `../../experiment-designer/references/in-situ-run-plan.md` |
| 9 | Beamtime-limited failure clusters: dose, protocol order, specimen variability, analysis forking, stationarity, fallback and data management. | `../../premortem-critique/references/beamtime-premortem.md` |
| Theory track | Which equations and limits to state first for a relaxation, aging or learning claim. | `../../theory-scaffold/references/soft-matter-examples.md` |
| Prototype track | JAX first: Diffrax for the state evolution, optax for the conventional-optimisation reference, Optimistix for relaxation fits, NumPyro with ArviZ diagnostics for uncertainty, explicit PRNG keys. Julia alternative: SciML and Turing. Pin the environment. | `../../numerical-prototype/SKILL.md` |

## Weakest-assumption examples

- The read-out differs enough from the training protocol that a change in the read-out is not the training repeated.
- The untrained control ages like the trained specimens, so the age-matched comparison is fair.
- Specimen-to-specimen spread is smaller than the expected effect.
- Beam dose and heating are below the level that changes the sample on the timescale of the measurement.

Each has a cheap test (a pilot with replicate specimens, a repeated-exposure control, an interleaved reference). Run it before polishing the next stage.

## Technical handoff

These suites hold the detail; reach a sibling suite through its hub, not by path.

| Topic | Hub, then sub-skill |
|---|---|
| Relaxation spectra, stretched-exponential fits, uncertainty on relaxation times, Mullins softening, bond-lifetime to modulus | `science-suite:continuum-mechanics-and-rheology`, then constitutive-equations |
| SAOS, LAOS, DMA, time-temperature superposition | `science-suite:continuum-mechanics-and-rheology`, then dma-rheology |
| Vitrimers, associative networks, bond exchange, sticky Rouse | `science-suite:continuum-mechanics-and-rheology`, then transient-networks-and-can |
| Aging, rejuvenation (Kovacs memory: physical-learning-systems) | `science-suite:statistical-physics`, then glass-and-collective-dynamics |
| Memory formation, coupled learning | `science-suite:statistical-physics`, then physical-learning-systems |
| XPCS two-time correlation, in situ scattering analysis | `science-suite:science-hub`, then correlation-analysis (which routes to correlation-computational-methods to compute the maps, correlation-experimental-data to fit them) |
| NumPyro models, ArviZ and MCMC diagnostics | `science-suite:bayesian-inference` |
