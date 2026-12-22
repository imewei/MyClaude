# Search vocabulary: adaptive soft matter

Use for Stage 4 Pass A (the terminology map) and Pass B (search strings) when candidates concern memory, history dependence, physical learning, aging, polymer networks, nanocomposites, rheology or in situ scattering. These are term families, not citations: no source here is verified, and every source still needs a locator or the word `unverified`. Search one system term with one phenomenon term at a time (see `search_strategy.md`), then widen with the adjacent-field words.

## 1. Term families

| Family | Terms to try |
|---|---|
| Memory and history dependence | memory formation, mechanical memory, history-dependent response, training, annealing, reading and writing memory, return-point memory, multiple transient memories, Kovacs effect, Mullins effect, Kaiser effect, hysteron, Preisach model, shear training, cyclic shear |
| Aging and rejuvenation | physical aging, structural recovery, fictive temperature, rejuvenation, overaging, waiting-time dependence, simple aging, sub-aging, age-dependent relaxation time, two-time correlation, soft glassy rheology, trap model, cooperatively rearranging region, dynamic facilitation, four-point susceptibility, shear transformation zone, avalanche |
| Physical learning | physical learning, learning in physical systems, learning without neurons, coupled learning, contrastive learning, equilibrium propagation, directed aging, allostery in networks, tuning by pruning, mechanical neural network, materials that learn, adaptive materials, local learning rule, decentralised or distributed learning, in-materio computing, physical reservoir computing, autonomous materials |
| Dynamic and adaptive networks | covalent adaptable network, dynamic covalent chemistry, vitrimer, associative and dissociative exchange, bond exchange, transient network, associative polymer, telechelic, supramolecular network, sticky Rouse, sticky reptation, bond lifetime, topology freezing, self-healing, reprocessable, gel point, exchange catalyst, neighbouring-group participation, internal catalysis |
| Nanocomposites and fillers | polymer nanocomposite, filler network, bound rubber, interfacial layer, polymer-grafted nanoparticle, Payne effect, stress softening, nanoparticle dynamics in polymer melts |
| Scattering and dynamics probes | X-ray photon correlation spectroscopy, XPCS, speckle, two-time correlation, dynamic heterogeneity, time-resolved correlation, compressed exponential, rheo-XPCS, rheo-SAXS, in situ SAXS, WAXS, GISAXS, time-resolved scattering, dynamic light scattering, diffusing wave spectroscopy, in situ X-ray absorption spectroscopy, XANES, rheo-FTIR |
| Rheology | LAOS, Lissajous curves, Fourier-transform rheology, creep and recovery, stress relaxation, relaxation spectrum, time-temperature superposition, thixotropy, yielding, stress overshoot |

## 2. Words that mislead

- shape memory: programmed shape recovery of polymers and alloys. A different phenomenon from memory formation; adjacent at most.
- memory kernel, memory function: non-Markovian dynamics in a generalised Langevin equation. It describes how a fluctuating force is correlated in time, not a stored history.
- hysteresis: rate-dependent hysteresis (viscoelastic lag, a Lissajous loop) vanishes when the drive stops and is not memory. Rate-independent hysteresis (plastic or Preisach-type, return-point memory) leaves a persistent state and can carry memory; test it with the read-out after a hold.
- aging: physical aging (reversible structural relaxation) against chemical aging (oxidation, scission, crosslinking). The second belongs with fatigue and damage.
- relaxation: mechanical relaxation against NMR relaxation.
- learning, memory (computing): machine-learning and device-memory papers dominate results; add "physical", "material" or a system term.
- dynamic: dynamic light scattering, dynamic bonds and dynamic mechanical analysis are three different things.

## 3. Adjacent-field vocabulary (layer 3)

| Abstract phenomenon | Fields and words that study it |
|---|---|
| A state that stores the amplitude or order of past driving | magnetic return-point memory, shape-memory alloys, granular compaction, charge-density waves, crumpled sheets, cyclically sheared suspensions and amorphous solids, reversible–irreversible transition, absorbing-state transitions |
| Slow evolution with waiting time | spin glasses (memory and rejuvenation), structural and metallic glasses, granular matter, colloidal gels, foams, emulsions, clays |
| A system whose parameters adapt to a task without a processor | neuromorphic hardware, reservoir computing, memristive networks, synaptic plasticity and Hebbian rules, protein allostery, adaptive flow networks (slime mould, vascular remodelling) |
| Exchange of bonds with fixed bond number | dynamic covalent chemistry, transesterification, associative exchange |

## 4. Pass B regime check

A keyword hit is SOLVED only if it matches on every axis the candidate fixes. List these in the Closest work table:

- experiment, simulation or theory (a spring-network simulation is at most PARTIAL for a polymer-network experiment);
- system class (covalent adaptable network, associative polymer, colloidal gel, elastic network, granular, glass);
- protocol (shear cycling, annealing, aging, training) and whether the read-out differs from the training;
- observable (rheology, scattering, imaging) and time or length scale;
- whether an untrained or age-matched control was reported.

## 5. Baselines for the Pass A table

For memory, aging or physical-learning candidates, list these as rows of "Standard evaluation methods and baselines", each with what it is judged on: untrained specimen; idle or age-matched specimen; scrambled-order or scrambled-target protocol; conventional-optimisation reference; a positive-control material known to remember. Stage 8 may only use controls that appear in that table or declare a `Replaced baseline:` line (`../../experiment-designer/references/history-dependent-design.md`, section 7).

## 6. Query pairs to start from

Vitrimer with stress relaxation; associative polymer with memory; polymer network with physical learning; cyclic shear with memory; XPCS with aging; XPCS with polymer network; Kovacs with polymer network; filled elastomer with stress softening. If a pair returns nothing, retry with the adjacent-field word before concluding the gap is open. On arXiv, the usual categories are cond-mat.soft, cond-mat.stat-mech, cond-mat.dis-nn and cond-mat.mtrl-sci.

## 7. Foundational layer

Where to look for older work, as kinds of literature and not as papers: structural-recovery and physical-aging studies of polymer glasses; spin-glass memory and rejuvenation experiments; transient-network and sticky-polymer theory; soft glassy rheology; filled-rubber softening studies; XPCS reviews. Ask the user for the two or three papers their group cites without looking.
