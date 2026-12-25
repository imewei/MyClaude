---
name: equilibrium-statistical-mechanics
description: Use when computing partition functions, analyzing phase transitions or finite-size scaling, writing a lattice Monte Carlo sampler (Ising, XY; Metropolis, cluster, Wang-Landau, replica exchange), estimating errors from correlated samples, or setting the equilibrium reference for fluctuation-dissipation, linear-response or aging tests.
disable-model-invocation: true
---

# Equilibrium Statistical Mechanics

## Equilibrium theory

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

## Further reading in this skill

- `references/julia-ising-metropolis.md`: the Julia Metropolis chain with `OnlineStats.jl` accumulators.

## Checklist

- [ ] Verify ensemble selection matches experimental constraints (NVE, NVT, NPT, or grand canonical)
- [ ] Confirm partition function calculation accounts for all relevant microstates
- [ ] Check that order parameter correctly identifies the phase transition (e.g., magnetization, density)
- [ ] Validate fluctuation-dissipation theorem connects measured susceptibility to equilibrium fluctuations
- [ ] Ensure critical exponents satisfy known scaling relations (e.g., Rushbrooke, Widom)
- [ ] Verify finite-size scaling extrapolation to thermodynamic limit L -> infinity
- [ ] Confirm stationarity (no drift, two-time functions independent of waiting time) before quoting equilibrium averages
