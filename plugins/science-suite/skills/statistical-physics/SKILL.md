---
name: statistical-physics
description: Equilibrium statistical mechanics and Monte Carlo sampling, covering ensembles, partition functions, phase transitions, critical exponents, finite-size scaling, Metropolis/cluster/Wang-Landau/replica-exchange samplers, error analysis for correlated samples, and the equilibrium reference for FDT, linear-response and aging tests. Use when computing partition functions, analyzing phase transitions, writing a lattice Monte Carlo sampler (Ising, XY), deriving fluctuation-dissipation relations, or checking that a reversible-bond network is equilibrated. For Langevin, non-equilibrium, aging, rare-event, multiscale or extreme-value work use statistical-physics-hub.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Statistical Physics

Master the theoretical and computational tools of statistical mechanics.

## Expert Agent

For complex statistical mechanics problems, active matter simulations, and theoretical derivations, delegate to the expert agent:

- **`statistical-physicist`**: Unified specialist for Statistical Physics and Soft Matter.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`
  - *Capabilities*: Non-equilibrium thermodynamics, active matter simulations, correlation function analysis, and stochastic calculus.

## Core Skills

### [Stochastic Dynamics](../stochastic-dynamics/SKILL.md)
Langevin equations, Fokker-Planck modeling, and noise-driven systems.

### [Non-Equilibrium Theory](../non-equilibrium-theory/SKILL.md)
Fluctuation theorems, entropy production, and driven systems.

### [Active Matter](../active-matter/SKILL.md)
Self-propelled particles, MIPS, and collective behavior.

### [Correlation Analysis](../correlation-analysis/SKILL.md)
FFT-based analysis, structure factors, and dynamic heterogeneity.

### [Correlation Math Foundations](../correlation-math-foundations/SKILL.md)
Mathematical basis for two-point and higher-order correlation functions.

### [Correlation Physical Systems](../correlation-physical-systems/SKILL.md)
S(q), g(r), and χ₄(t) across different physical states.

### [Correlation Computational Methods](../correlation-computational-methods/SKILL.md)
O(N log N) algorithms and multi-tau implementation.

### [Correlation Experimental Data](../correlation-experimental-data/SKILL.md)
Extracting physical parameters from DLS, SAXS, and microscopy.

### [SAXS/WAXS Reduction](../saxs-waxs-reduction/SKILL.md)
Detector images to I(q), anisotropy under strain or shear, in situ run planning.

## Routing Decision Tree

```
What is the primary statistical physics concern?
|
+-- Langevin equations, Fokker-Planck modeling, or noise-driven dynamics?
|   --> science-suite:stochastic-dynamics
|
+-- Fluctuation theorems, entropy production, or driven non-equilibrium systems?
|   --> science-suite:non-equilibrium-theory
|
+-- Self-propelled particles, MIPS, or collective active-matter behavior?
|   --> science-suite:active-matter
|
+-- Correlation function analysis (FFT correlators, structure factors, dynamic heterogeneity)?
|   --> science-suite:correlation-analysis (science-suite hub: ../correlation-analysis/SKILL.md)
|
+-- Mathematical foundations of two-point or higher-order correlation functions?
|   --> science-suite:correlation-math-foundations
|
+-- S(q), g(r), or χ₄(t) across physical states?
|   --> science-suite:correlation-physical-systems
|
+-- O(N log N) algorithms or multi-tau correlator implementation?
|   --> science-suite:correlation-computational-methods
|
+-- In situ SAXS/WAXS run: detector images to I(q), anisotropy?
|   --> science-suite:saxs-waxs-reduction
|
+-- Extracting parameters from DLS, SAXS, or microscopy data?
|   --> science-suite:correlation-experimental-data
|
+-- None of the above / concern is ambiguous or spans multiple areas?
    --> Delegate to statistical-physicist for open-ended triage, or clarify
        the primary concern and re-enter the routing decision tree.
```

## 1. Equilibrium Statistical Mechanics

- **Ensembles**: Microcanonical (NVE), Canonical (NVT), Grand Canonical (μVT).
- **Phase Transitions**: Critical phenomena, scaling laws, and order parameters.
- **Fluctuations**: Fluctuation-Dissipation Theorem (FDT) and linear response.

### Monte Carlo samplers — ecosystem selection

| Update rule | Use for | Python production | Julia idiom |
|-------------|---------|--------------------|-------------|
| Metropolis-Hastings | Generic equilibrium sampling, Ising / XY / Heisenberg / lattice gauge, classical fluids | HOOMD-blue (HPMC), LAMMPS (`fix sgcmc`: semi-grand-canonical atom-type swaps only, not lattice models), ESPResSo | Hand-rolled with `Random` + `StaticArrays.jl`; ~20 lines |
| Heat-bath / Glauber | Ising-like lattice models | LAMMPS, custom | Hand-rolled (deterministic transition probabilities, no accept/reject) |
| Cluster (Wolff / Swendsen-Wang) | Critical-slowing-down systems near Tc — breaks critical-slowing bottleneck | HOOMD-blue cluster moves, custom | Hand-rolled union-find cluster build |
| Wang-Landau | Density of states, flat histograms across energy | LAMMPS (WL via REXMC), custom | Hand-rolled; one counter + one log-g array |
| Replica exchange (parallel tempering) | Multimodal or rough landscapes | LAMMPS `temper`, HOOMD-blue + MPI | `Distributed.jl` or `MPI.jl` + manual exchange step |
| Event-driven / kinetic MC | Dynamics on a lattice with time-scale separation | `kmcpy`, `SPPARKS` | Hand-rolled; priority queue via `DataStructures.jl` |

Python versus Julia for production and prototype MC (when to drive LAMMPS/HOOMD-blue, when to hand-roll in Julia): `references/julia-ising-metropolis.md`.

Canonical pattern (2D Ising, `Xoshiro` seeded RNG, `OnlineStats.jl` accumulators for streaming magnetization
statistics): `references/julia-ising-metropolis.md`.

Parallel tempering across β-replicas: spin up workers with `Distributed.addprocs(N)`, run independent chains with `pmap`, and exchange configurations at Metropolis-weighted swap rates. For error bars on correlated-sample means, combine `OnlineStats.jl` with log-binning analysis (an estimate: needs a visible plateau and enough effectively independent blocks) — the `BinningAnalysis.jl` package (Carsten Bauer's group) implements this; verify its current status on GitHub before depending on it for production work.

**When to reach outside Julia**: if the system is large enough that a single Julia thread can't keep up with the per-sweep cost, *or* if you need an MC update rule (e.g. geometric cluster moves, directed-loop, worm algorithm) that has an existing LAMMPS / HOOMD-blue implementation, delegate to the Python production path via `PythonCall.jl`. See `advanced-simulations` for the HOOMD-blue / LAMMPS / ESPResSo side of the ecosystem.

### Error analysis for correlated samples

MC samples are autocorrelated; naïve `std / sqrt(N)` underestimates the error. Tools:

- **Log-binning** — `BinningAnalysis.jl` (Julia, well-known, not Context7-indexed) or hand-rolled recursive binning; the plateau in the binned variance gives the integrated autocorrelation time.
- **Jackknife** — block jackknife (block length above the autocorrelation time) for derived quantities (ratios, susceptibilities); ordinary jackknife on correlated samples underestimates the error.
- **Bootstrap** — `scipy.stats.bootstrap` (Python), `Bootstrap.jl` (Julia); apply to block means or independent runs, not to raw correlated samples.
- **Auto-correlation time** — `emcee.autocorr` (Python), or Madras-Sokal adaptive estimator hand-rolled in Julia.

### Equilibrium reference for FDT, linear-response and aging tests

- Classical FDT, `H = H₀ − f(t)B`: `R_AB(t) = −β d⟨A(t)B(0)⟩/dt` (`t > 0`); `χ₀ = β[⟨AB⟩ − ⟨A⟩⟨B⟩]`. Violations measure the
  distance from equilibrium (`non-equilibrium-theory`).
- Stationarity first: no drift in energy or pressure, and `C(t_w, t_w + τ)` independent of `t_w`; otherwise the run is aging
  (`glass-and-collective-dynamics`), not equilibrium.
- Metropolis `min(1, e^(−βΔE))` samples Boltzmann only for a symmetric proposal; otherwise multiply by `q(x'→x)/q(x→x')`. A constant
  extra factor `e^(−βE_a)`, equal forward and back, keeps detailed balance and only slows kinetics. LAMMPS `fix bond/swap` tries at most
  one 4-tuple per processor per call, at the whole-system kinetic temperature; its exact detailed balance is unverified, so check
  stationarity. Bond create/break rules with fixed probabilities have no energy function; the rules define the stationary state.

## 2. Non-Equilibrium & Active Matter

- **Stochastic Dynamics**: Langevin equations, Fokker-Planck, and Master equations.
- **Active Matter**: Self-propelled particles (ABPs), motility-induced phase separation (MIPS).
- **Fluctuation Theorems**: Jarzynski equality, Crooks fluctuation theorem, and entropy production.

## 3. Correlation Analysis

- **Mathematical Foundations**: Wiener-Khinchin theorem, Fourier transforms, and Green's functions.
- **Computational Methods**: FFT-based autocorrelation, multi-tau algorithms, and block averaging.
- **Physical Systems**: Structure factors S(q), radial distribution functions g(r), and dynamic heterogeneity χ₄(t).

## 4. Experimental Connection

- **Scattering**: SAXS/SANS/DLS interpretation.
- **Rheology**: Viscoelasticity and transport coefficients.
- **Microscopy**: Particle tracking and trajectory analysis.

## Further reading in this skill

- `references/julia-ising-metropolis.md`: the Julia Metropolis chain with `OnlineStats.jl` accumulators.

## Checklist

- [ ] Verify ensemble selection matches experimental constraints (NVE, NVT, NPT, or grand canonical)
- [ ] Confirm partition function calculation accounts for all relevant microstates
- [ ] Check that order parameter correctly identifies the phase transition (e.g., magnetization, density)
- [ ] Validate fluctuation-dissipation theorem connects measured susceptibility to equilibrium fluctuations
- [ ] Ensure critical exponents satisfy known scaling relations (e.g., Rushbrooke, Widom)
- [ ] Verify finite-size scaling extrapolation to thermodynamic limit L -> infinity
- [ ] Confirm entropy production calculation is non-negative for irreversible processes
- [ ] Check that Langevin/Fokker-Planck parameters match the physical noise source
- [ ] Validate correlation function analysis against known sum rules and asymptotic behaviors
- [ ] Confirm stationarity (no drift, two-time functions independent of waiting time) before quoting equilibrium averages
