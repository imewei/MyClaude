---
name: rare-events-sampling
disable-model-invocation: true
description: Sample rare events and compute their rates with Forward Flux Sampling (FFS), Transition Path/Interface Sampling (TPS, TIS, RETIS), Adaptive Multilevel Splitting, Weighted Ensemble (WESTPA), milestoning, metadynamics, umbrella sampling, OpenPathSampling/pyretis and large-deviation cloning (SCGF). Also self-organized criticality, sandpile avalanche exponents, crackling noise. Use when direct simulation never reaches the basin, for barrier-crossing rates, committors, bond-exchange or sticker-dissociation lifetimes, rearrangement events in networks, or force-dependent (Bell) rates. Jarzynski/Crooks free energies go to non-equilibrium-theory, GEV/GPD tail fits to extreme-value-statistics.
---

# Rare-Events Sampling

Consolidated entry point for the rare-event family — the set of methods that make vanishingly-probable trajectories statistically accessible without waiting for them to happen on their own.

## Expert Agents

For rare-event sampling, path-sampling ensembles, and large-deviation machinery, delegate to:

- **`simulation-expert`**: Production-grade path sampling, WESTPA / OPS / pyretis workflows, HPC scaling.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/simulation-expert.md`
- **`statistical-physicist`** (secondary): Large-deviation theory, SCGF / rate functions, Jarzynski / Crooks theory, avalanche statistics.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`

---

## When to reach for rare-event sampling

Symptom-driven decision table:

| Symptom | Right tool family |
|---|---|
| Direct Langevin / MD never crosses the barrier in any feasible wall-clock time | FFS, TPS / TIS / RETIS, WE |
| You need a free-energy difference, not just a rate | **Umbrella sampling** windows: unbias with WHAM or MBAR (`pymbar`); **metadynamics**: its bias is time-dependent, so use a time-dependent-bias reweighting scheme (e.g. Tiwary-Parrinello) or a justified static-bias estimate. BAR / Crooks / Jarzynski (see `non-equilibrium-theory`) need work values from driven (steered / switching) protocols, not from biased equilibrium output |
| Reaction pathway / transition-state structure is unknown | **TPS** (shooting moves) or **string method** |
| The committor function matters | **milestoning** on a committor-aligned partition |
| You want the SCGF `λ(k)` / rate function `I(a)` for a large-deviation observable | **cloning** / **Giardinà-Kurchan-Lecomte-Tailleur** |
| Event data is a bursty sequence (avalanches, aftershocks) rather than a single barrier crossing | power-law exponent fits + point-process rate function (see `point-processes` and `non-equilibrium-theory`) |

---

## Method selection

| Method | Core idea | Best for |
|---|---|---|
| **Forward Flux Sampling (FFS)** | Sequential interfaces `λ_0 < λ_1 < … < λ_n`; cross one at a time | Cheap in driven non-equilibrium; no committor needed upfront |
| **Transition Path Sampling (TPS)** | Metropolis MC in trajectory space (shooting moves); target is the reactive-path ensemble | Pathway / transition-state discovery when the endpoints are known |
| **Transition Interface Sampling (TIS/RETIS)** | Interface-wise path ensembles + replica exchange | Rate + path ensemble + committor in one shot |
| **Adaptive Multilevel Splitting (AMS)** | Genetic resampling at adaptive level sets | Simple, unbiased, easy to automate |
| **Weighted Ensemble (WE)** | Parallel walkers with replication + pruning under a fixed bin structure | Large-scale MD; embarrassingly parallel; what WESTPA provides |
| **Metadynamics / Umbrella Sampling** | Bias-potential methods that flatten the free-energy landscape in CV space | Free-energy surfaces when good CVs exist |
| **Milestoning** | Short trajectories between Voronoi cells in committor space | Rate via first-hitting matrix; no bias applied |
| **Cloning / GKLT** | Population Monte Carlo with replica branching | SCGF (large-deviation function) of time-integrated observables |

---

## Python ecosystem

| Role | Package | Key API |
|---|---|---|
| Path sampling (TPS / TIS / RETIS) | **`openpathsampling` (OPS)** | `Engine`, `Volume`, `CollectiveVariable`, `MoveScheme`, `PathHistogram`, `Storage` (HDF5) |
| Weighted ensemble | **`westpa`** | `w_init`, `w_run`, `w_assign`, `w_pdist`; HDF5 iteration files; supports OpenMM, GROMACS, LAMMPS engines |
| FFS / TIS / RETIS (lightweight) | **`pyretis`** | `RETIS`, `FFS`, `Path`, ensemble-crossing analysis, plug-in engines |
| Generic walker framework | **`wepy`** | `RandomWalkProcess`, resamplers, walker checkpointing, custom boundary conditions |
| Bias-potential MD (metadynamics, umbrella) | **`PLUMED`** (C++ library with Python bindings + plugins for LAMMPS / GROMACS / OpenMM / NAMD) | `plumed.Plumed().cmd(...)`, `hills` files, COLVAR analysis |
| Bias-potential analysis | **`pymbar`** / **`alchemlyb`** | `MBAR`, `BAR`, `TI`, subsampling, PMF extraction |
| Large-deviation cloning | hand-rolled on `jax.vmap` replicas | population + branching + SCGF estimation |
| Avalanche exponent fits | **`powerlaw`** (Alstott et al.) | MLE power-law, KS statistic, distribution comparison |

---

## Julia ecosystem

Julia has no direct equivalent to OPS / WESTPA — instead, rare-event workflows **compose from SciML primitives**:

| Role | Package | Pattern |
|---|---|---|
| Event-driven SDE / jump simulation | `StochasticDiffEq`, `JumpProcesses` | solve with `CallbackSet` on interface-crossing events |
| Interface-crossing callbacks | `DiffEqCallbacks` | `ContinuousCallback` on `λ_k(u) - λ_k^*` sign changes |
| Walker population for AMS / WE | hand-rolled ensemble + resampling | `EnsembleProblem` + `EnsembleThreads` + custom resampler |
| Tipping / escape indicators | **`CriticalTransitions.jl`** | escape rates, tipping proximity, mean-first-passage times |
| Agent-based cloning populations | **`Agents.jl`** | particle branching for SCGF / population MC |

---

## Minimal patterns

Two unrun templates, an OpenPathSampling two-state TPS run (`TPSNetwork`, `OneWayShootingMoveScheme`,
`PathSampling`) and a JAX multinomial-cloning step for the SCGF `λ(s) = (1/T) log⟨exp(s·A_T)⟩`, are in
`references/minimal-patterns.md`.

---

## Bond exchange, dissociation and network rearrangements

Target quantities: first-passage bond lifetime (continuous, not intermittent), exchange rate `k_ex(T, stress)`, barrier,
committor, pathway. Choose the method by what is known:

| Known | Method |
|---|---|
| Endpoints only | TPS / TIS-RETIS, committor from shooting points |
| Good CV (e.g. `s = d_AB − d_AC`) | `F(s)` by umbrella sampling or metadynamics, then `k = κ·k_TST` (Bennett-Chandler) |
| Driven or loaded network | FFS or WE, no equilibrium measure needed |
| Events observable in the run | survival analysis, right-censored at run end: `k̂ = n_events / Σ t_at_risk`, SE `k̂/√n_events` (exponential case) |

Overdamped Kramers (high barrier): `k = √(U''(a)|U''(b)|)/(2πγ) · e^(−βΔU)`; force dependence (Bell, single barrier):
`k(f) = k₀ exp(f x‡/k_BT)`. A barrier error δE changes a rate by `e^(δE/k_BT)` (factor ≈ 5.4 per kcal/mol at 300 K).
Validate any sampler on a 1-D double well whose exact first-passage rate is computable (`U(x) = ΔU (x² − 1)²`, ΔU = 5 k_BT, overdamped, γ = k_BT = 1: exact first-passage
rate k ≈ 0.027 from the left to the right well; Kramers gives 0.030). Rates need a barrier ≳ 3-5 k_BT and state definitions with hysteresis.
Details, committor test, infrequent metadynamics, pitfalls, and run-checked code:
`references/bond-exchange-and-rearrangement-events.md`.

---

## Diagnostics

| Check | What to measure |
|---|---|
| **Efficiency ratio** | `τ_direct / τ_rare-event` — should be orders of magnitude in your favour |
| **Variance reduction** | Observed estimator variance vs naive MC at the same wall-clock cost |
| **Rate self-consistency** | Forward and reverse FFS / TIS rates should satisfy detailed balance at equilibrium |
| **Committor test** | Short trajectories launched from the transition state should commit to product ~50% of the time |
| **Replica mixing** (RETIS / parallel tempering) | Replicas should round-trip through the full interface ladder |
| **Avalanche exponent stability** | MLE exponents stable under sub-sampling and choice of cutoff (`xmin`) |

---

## Further reading in this skill

- `references/bond-exchange-and-rearrangement-events.md`: events, rate theory, method choice, force-dependent rates, censored survival analysis, 1-D validation case.
- `references/minimal-patterns.md`: OPS TPS and JAX cloning templates.

---

## Composition with neighboring skills

- **Non-equilibrium theory** — Crooks / Jarzynski / BAR free-energy estimation driven by rare-event samplers; SCGF / rate-function theory. See `non-equilibrium-theory`.
- **Stochastic dynamics** — the underlying Langevin / SDE / master-equation dynamics that rare-event samplers wrap. See `stochastic-dynamics`.
- **Advanced simulations** — production MD engines (OpenMM, LAMMPS, GROMACS) that OPS / WESTPA / pyretis drive. See `advanced-simulations`.
- **Chaos and attractors** — escape from metastable basins and tipping-point indicators complement rare-event sampling theoretically. See `chaos-attractors`.
- **Point processes** — for bursty event-time data (avalanches, aftershocks) model the rate as a Hawkes / Cox process. See `point-processes`.
- **MCMC diagnostics** — when the rare-event estimator is itself Bayesian (e.g., Bayesian inference of rate constants), validate with R-hat / ESS. See `mcmc-diagnostics`.

---

## Checklist

- [ ] Identified the symptom (no barrier crossing / need free energy / need rate / need avalanche exponents) before picking a method
- [ ] Chose a tool that matches the engine: **WESTPA** for production MD, **OPS** for pathway discovery, **pyretis** for standalone FFS/TIS, **cloning** for SCGF
- [ ] For AMS / WE / FFS: verified that the level sets / interfaces are well-separated and coverage-safe
- [ ] For TPS: checked the reactive-path ensemble is sampling both forward and reverse directions
- [ ] Ran a committor test from the estimated transition state
- [ ] Compared the rare-event rate against a short direct-simulation check at elevated temperature or lowered barrier
- [ ] For avalanche / large-deviation observables: fit exponents with MLE, not log-log least squares
- [ ] Documented the collective variable / order parameter choice — rare-event rates are CV-dependent
