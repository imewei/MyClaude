---
name: vitrimer-bond-swap-simulation
disable-model-invocation: true
description: "Workflow for coarse-grained MD of vitrimers and other exchangeable-bond networks. Picks the bond model for the chemistry (dissociative sticker, associative exchange, template reaction), states what LAMMPS fix bond/swap, bond/create, bond/break and bond/react represent, why a Metropolis swap has no barrier or clock and when it can give an Arrhenius law, lists pre-production checks, and extracts exchange lifetime, G(t) and viscosity to compare with rheology and X-ray scattering. Use for \"simulate a vitrimer\", \"bond swap\", \"tau_ex versus tau_stress\", \"topology freezing in simulation\". Network building goes to md-simulation-setup; fitting measured lifetimes to transient-networks-and-can."
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Vitrimer Bond-Swap Simulation

Workflow layer for bead-spring simulations of networks whose connectivity exchanges: which exchange model matches the chemistry, what the simulated exchange does and does not mean, what to verify before production, and how to extract and compare lifetimes, `G(t)` and viscosity. Building the network and the LAMMPS inputs are in [network-models](../md-simulation-setup/references/network-models.md) and [nonequilibrium-protocols](../md-simulation-setup/references/nonequilibrium-protocols.md); this skill does not repeat them.

## Expert Agent

- **`simulation-expert`** — LAMMPS setup, runs, trajectory analysis.
- **`continuum-mechanics-engineer`** — transient-network reading of `G(t)` and viscosity.

## Scope Boundary

Observable definitions and spectrum inversion: [trajectory-analysis](../trajectory-analysis/SKILL.md). Fitting measured lifetimes, Arrhenius versus WLF, sticky-Rouse theory: [transient-networks-and-can](../transient-networks-and-can/SKILL.md). Rate of one exchange event from an atomistic model: [rare-events-sampling](../rare-events-sampling/SKILL.md). Memory write and read protocols: [physical-learning-systems](../physical-learning-systems/SKILL.md). Unit and time mapping: [multiscale-modeling](../multiscale-modeling/SKILL.md). Whether fitted `τ`, `β` or spectrum modes are determined by the data: [parameter-identifiability](../parameter-identifiability/SKILL.md). Exchange kinetics written as internal-variable ODEs: [memory-variable-dynamics](../memory-variable-dynamics/SKILL.md). Real chemistry, stoichiometry and gel point behind the model network: [polymer-network-synthesis](../polymer-network-synthesis/SKILL.md).

## Choose the bond model

| Chemistry | Tool | Represents | Does not represent |
|---|---|---|---|
| Physical stickers; dissociative covalent bonds | attractive pair well; or `bond/break` + `bond/create`; or `bond/react` with forward and reversed templates | bonds that open and close, crosslink number falling with `T`, rebinding | well: no bond list, so bond identity must be defined from distances. break/create: rules, not energies (break when longer than `Rmax`, create at the closest mutual partner within `Rmin`) |
| Two bonds exchange at once, crosslink number constant | `fix bond/swap` | instant four-body partner swap, bond number and valence conserved, Metropolis in `ΔE` | free reactive group, catalyst, intermediate, barrier, clock |
| `A–B + C → A–C + B` with a free group | `fix bond/react` (`prob` or `arrhenius A n E_a seed`) | free groups as atoms, per-attempt probability | detailed balance unless built; noisy site temperature |

Restrictions and the molecule-ID rule: `references/bond-model-selection.md`.

## What `fix bond/swap` is

Checked on the LAMMPS manual (release docs, git info 13Nov2026) and the develop source, 2026-12-19; nothing was run.

- A Monte Carlo move inside MD: every `Nevery` steps, for a random `fraction` of group atoms, the first eligible 4-tuple (A1-A2, B1-B2 → A1-B2, B1-A2, all four distances below `cutoff`) is tested and accepted with probability `min(1, e^{−ΔE/kT})`. `T` is the instantaneous temperature of the fix's own compute. `ΔE` covers pair, bond and angle terms. Velocities do not change, so thermostat.
- **No activation barrier and no physical clock.** Rate = attempts (`Nevery`, `fraction`, density of eligible 4-tuples, at most one per processor per invocation) × acceptance. MC attempts are not time.
- Needs the MC package, molecule IDs, `special_bonds` 0 1 1, `newton on off` (set before `read_data`), no dihedral or improper. The manual requires A1, B1 to share an ID; the develop source also requires A2, B2 to share one, so a unique ID per strand end gives zero swaps. Smoke test: `f_sw[2] > 0`.
- Detailed balance is neither claimed nor guaranteed. The manual's own aim is faster chain-melt equilibration; crosslink exchange is a use outside the manual.

## Can it give an Arrhenius exchange law?

For a fixed set of proposals, acceptance is `A(β) = ⟨min(1, e^{−βΔE})⟩` and `−d ln A/dβ` is exactly the mean of `max(ΔE, 0)` over accepted swaps.

| Distribution of `ΔE` | Rate against `T` |
|---|---|
| single value `ΔE₀ > 0` | Arrhenius with `E = ΔE₀`, the only case where the mean `ΔE` is the barrier |
| all uphill, lower edge `Δ_min` | slope falls from the mean (`T` ≫ spread) to `Δ_min` (`T → 0`) |
| any downhill fraction `f` | rate → `f` as `T → 0`: not Arrhenius |

Real proposals come from the equilibrium ensemble, so `p(ΔE)` depends on `T` as well; for symmetric proposals `p(−ΔE) = e^{−βΔE} p(ΔE)`. The fixed set is a toy. So the swap fix's `τ_ex(T)` is set by the model's geometric energy cost and the encounter density, not by a chemical barrier: do not read its slope as `E_a`. To impose a law: hold `T_sim` fixed and set `Nevery`/`fraction` per target temperature, re-measuring `τ_ex`; or use the `bond/react` `arrhenius` constraint; or a custom move with acceptance times `e^{−βE_a}`. Options and caveats: `references/bond-model-selection.md` section 5.

## Before production

Run on a small system; the full table is in `references/exchange-observables-and-checks.md` section 1.

1. Eligible 4-tuples exist; bonds, valences and strand lengths are conserved each frame.
2. Static properties (`E`, `P`, `g(r)`, `S(q)`) do not change when only the exchange rate changes. If they do, detailed balance fails.
3. `k_ex` per end is linear in `fraction/Nevery` and unchanged for half the system and for another processor count.
4. `G(t)` from Green-Kubo equals step-strain `G(t)`; the spectral peak that moves with the exchange rate is the exchange peak.
5. Runs of about 10 `τ_s` `[heuristic]`, at least 8 replicas, two box sizes.

## Observables

| Quantity | Extract with | Trap |
|---|---|---|
| `τ_ex`, `τ_C` | pair-identity persistence, censored survival fit | the fix's accepted counter counts swap-backs; the naive mean of completed lifetimes is biased low, so the naive rate is biased high |
| `G(t)`, `η` | Green-Kubo, or `±γ₀` step strain; `η = ∫G dt` | `G_eq` above zero means the run is not terminal; a nonlinear `γ₀` speeds exchange |
| Freezing | fewer than one exchange per end in the window, persistence near 1, `G_eq > 0` | simulated `T_v` depends on run length |
| Spectrum, `S(q)`, `F(q,t)` | NNLS spectrum; scattering of the species seen in the experiment | compare ratios, not seconds; a swap alone does not change `S(q)` |

## `τ_ex`, `τ_R`, `τ_s`

- Ideal associative limit (each exchange resets its strand's stress): `G = G_N e^{−t/τ_s}` with `τ_s = τ_ex/n_end`, `n_end` exchangeable ends per elastic strand. This is a bookkeeping identity; the physical assumption is the one to test.
- A swap moves a strand end by less than `cutoff`, so one exchange relaxes only part of the stress: expect `τ_s ≥ τ_ex/n_end` `[heuristic]`, and measure it.
- `τ_ex/n_end ≲ τ_R`: no plateau resolves; take `τ_ex` from persistence only. Sticky-Rouse limit (`N_s` stickers, unentangled): `τ_s ∼ τ_ex N_s²`, prefactor unreliable; test the slope in `N_s`.
- Two clocks: segmental/Rouse (MD) and exchange (the rule). Calibrate each at one point; report dimensionless ratios.

## Quick runnable check

`python3 -B scripts/exchange_bookkeeping_check.py` (numpy, seeded, about 1 s) asserts: from a Poisson exchange log, `G(t) = e^{−n k t}` within sampling error; the censored MLE and the survival-curve fit recover `k` and agree; the naive estimator equals its closed form `1/k − T e^{−kT}/(1 − e^{−kT})` and is 46% high at `kT = 2`; for a frozen set of `ΔE`, the accepted-swap slope equals the Metropolis identity above in the three cases of the table; a small-site temperature raises an Arrhenius probability. It checks bookkeeping and estimators only, not a real swap.

## Pitfalls

- Unwrapped coordinates are unreliable after a swap (image flags): rebuild them from minimum-image displacements, as in `network-models.md`.
- Assuming `τ_ex ∝ Nevery/fraction` without measuring: the rate saturates at one attempt per processor per invocation.
- An Arrhenius fit over under a decade of `τ_ex`, or one that mixes `τ_C` and `τ_ex`.
- Quoting a simulated `E_a` as chemistry.

## Delegation

LAMMPS runs, decomposition and trajectories: `simulation-expert`. Statistical-mechanics theory of the exchange move and detailed balance: `statistical-physicist`. Constitutive reading of `G(t)`: `continuum-mechanics-engineer`.

## Further reading in this skill

- `references/bond-model-selection.md` — what each fix represents, checked restrictions, the molecule-ID finding, time mapping, options for an Arrhenius law. Open before building an input or choosing a model.
- `references/exchange-observables-and-checks.md` — the 11 pre-production checks, lifetime and `G(t)` extraction, freezing signature, comparison with spectra and X-ray data, `τ` regimes. Open before production and when interpreting results.
- `scripts/exchange_bookkeeping_check.py` — the runnable check. Open to adapt the estimators to a trajectory.
