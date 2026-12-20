# Exchange observables, pre-production checks and time relations

Open this file to run the checks before a production campaign, to extract the exchange lifetime, `G(t)`, viscosity and the freezing signature from a swap or
rule-based run, to compare them with a relaxation spectrum and X-ray scattering, or to interpret `τ_s/τ_ex`. Which fix represents which chemistry, the
restrictions and the Arrhenius options: [bond-model-selection](bond-model-selection.md). Observable definitions and spectrum inversion:
[network-dynamics-observables](../../trajectory-analysis/references/network-dynamics-observables.md) and
[scattering-from-trajectories](../../trajectory-analysis/references/scattering-from-trajectories.md). Code for the estimators: `../scripts/exchange_bookkeeping_check.py`.

## 1. Pre-production checks

Run every check on a small system first. `sw` is the fix ID; log `thermo_style custom ... f_sw[1] f_sw[2]` (accepted swaps, attempts; both cumulative).

| # | Check | Procedure | Pass | A failure means |
|---|---|---|---|---|
| 1 | Eligible 4-tuples exist | short run on a toy | attempts `f_sw[2]` > 0 | molecule-ID layout (A2 and B2 need matching IDs, see bond-model-selection section 3), `cutoff` too small, wrong group |
| 2 | Conservation | every frame: bond count, valence of each crosslink, strand-end degree, strand lengths, connected components, longest bond below `R₀` | exactly constant | wrong IDs or bond types; the conservation list of `network-models.md` |
| 3 | Static invariance | same state, `Nevery` differing by 4: `⟨E⟩`, `⟨P⟩`, `g(r)`, bond-length histogram, `S(q)`, crosslink-crosslink distance histogram | equal within replica error | the stationary ensemble depends on the kinetics, so detailed balance is absent: report a driven steady state or change the move |
| 4 | Swap on versus off | same equilibrated start, one run with swaps off | swaps off: stationary throughout; swaps on: energy falls once while the topology equilibrates, then plateaus | an energy that keeps drifting with swaps on means no equilibrium yet |
| 5 | Rate scaling | `k_ex` per end (section 2) for `fraction/Nevery` ×0.5, ×2, ×4 | `k_ex` linear in `fraction/Nevery`; acceptance `Δf[1]/Δf[2]` independent of both | saturation: attempts per invocation per processor near 1; lower `fraction`, raise `Nevery`, or report the capped rate |
| 6 | Size and processors | half the system at fixed processor count; same system on a different processor count | `k_ex` per end unchanged | the one-attempt-per-processor cap, or domain-straddling 4-tuples being ineligible |
| 7 | Temperature dependence | `τ_ex` at 4 or more temperatures, local slope of `ln τ_ex` against `1/T` | report the slope as a property of the model | never assume Arrhenius (bond-model-selection section 5) |
| 8 | Dynamics | Green-Kubo `G(t)` against step-strain `G(t)` at one state point, 3 or more times across the decay | equal within error | swaps not reversible for the energy function, noise, or nonlinear strain |
| 9 | Rate-controlled peak | change only the exchange rate (×4), recompute the spectrum | one feature moves in proportion, the others stay | the feature that moves is the exchange peak; if none moves, exchange does not limit stress relaxation |
| 10 | Convergence | run length per replica of about 10 `τ_s` or more and 8 or more replicas `[heuristic]` | error bars from the replica spread | too few independent decays; `G(t)` tail is noise |
| 11 | Finite size | two box sizes (volume ×2 or more): `G_N`, `τ_s`, `η` | equal within error | box not large compared with the strand size (edge of at least about 3 `R_ee` `[heuristic]`); a strand bonded to its own periodic image |

Equilibration: with swaps on, run until `⟨E⟩`, `⟨P⟩` and the fraction of primary loops (both ends of a strand on one crosslink) are stationary, then confirm that
a two-time function does not depend on waiting time. Topology equilibrates on a few `τ_s` `[heuristic]`, so a short energy plateau alone is not enough.

## 2. Exchange lifetime from pair persistence

- Data: a per-frame list of (strand end, crosslink) pairs from the bond list (`compute property/local btype batom1 batom2` written by `dump local`; the confirmed attributes are on the compute page,
  the `dump local` column syntax is in the dump manual `[verify]`). State the frame interval, well below `τ_ex`: a swap followed by its reverse inside one interval is invisible, so `τ_ex` depends on the interval; test two intervals.
  Do not use `Δf[1]`: it counts swap-backs.
- First-passage `τ_C`: survival of the pairs present at the start of an observation window, `C_C(t)`; partner exchange `τ_ex`: probability that an end is on the same crosslink as at `t = 0`, rebinding allowed.
  Report both, with the window, the frame interval and the criterion for "bonded" (hysteresis as in `network-dynamics-observables.md`).
- Estimator: pairs intact at the end of the run are right-censored. Use a censored estimator, never the mean of the completed lifetimes: for exponential lifetimes with rate `k` in a cohort present at `t = 0` and observed over a window `T`
  the naive mean is `1/k − T e^{−kT}/(1 − e^{−kT})`, so for `kT = 2` the naive rate is 46% too high (script, part 1). The censored maximum-likelihood rate `n_events/Σ t_at_risk` and the
  weighted fit of the Kaplan-Meier survival curve agree with the true rate to the statistical error; the survival fit is the one to use for non-exponential decays (stretched exponential or a mixture), with
  pairs born inside the window only, because pairs present at `t = 0` are length-biased when the lifetime is not exponential. Details: [rare-events-sampling](../../rare-events-sampling/references/bond-exchange-and-rearrangement-events.md) section 5 and
  [bond-lifetime-extraction](../../transient-networks-and-can/references/bond-lifetime-extraction.md).

## 3. `G(t)`, viscosity and the freezing signature

- Green-Kubo for a liquid, connected autocorrelation for a network with a permanent part: definitions and the five-component average are in `network-dynamics-observables.md` section 2. It equals the step-strain
  modulus only if the full dynamics (MD plus swaps) is reversible for the energy whose virial is measured; check 8 tests that.
- Step strain, in addition to the protocols already documented:

```lammps
# illustrative, not run: affine step strain, then hold; change_box syntax checked against the manual page
change_box      all triclinic                        # once, while no fix deform and no dump is active
variable        dxy equal 1.0                        # tilt change in sigma; gamma0 = dxy / L_y, choose gamma0 of 0.02 to 0.05
change_box      all xy delta ${dxy} remap units box  # atoms move with the box
thermo_style    custom step pxy f_sw[1] f_sw[2]
run             ${nrun}
```

  Run `+γ₀` and `−γ₀` from the same start and use `G(t) = −[P_xy⁺(t) − P_xy⁻(t)]/(2γ₀)`, averaged over replicas (sign per the strain direction, as in `nonequilibrium-protocols.md` section 4); the difference removes the
  even-order response. Repeat at two `γ₀`: equal curves show the linear regime. A stretched network exchanges faster (downhill swaps), so a large `γ₀` measures a different rate.
- Viscosity: `η = ∫₀^∞ G(t) dt` for a liquid (single mode: `G_N τ_s`). Cross-check with steady-shear `η(γ̇ → 0)` at `Wi ≪ 1` (nonequilibrium-protocols section 4). `G_eq` must be zero within error before calling the network a liquid.
- Topology-freezing signature (operational): fewer than about one exchange per end in the run window; the persistence function plateaus near 1; `G(t)` keeps `G_eq > 0` over the whole window; `η` is then a lower bound set by the window.
  For the swap fix the acceptance `Δf[1]/Δf[2]` falls as `T` drops (the gapped and downhill cases of the `ΔE` table in `../SKILL.md`), and `τ_ex(T)` grows without a link to the segmental clock. The temperature at which
  `τ_s(T)` equals the run length is a window-dependent `T_v^sim`; it is not comparable with a viscosity criterion such as 10¹² Pa·s without both calibrations of bond-model-selection section 4.

## 4. Comparison with the relaxation spectrum and with X-ray scattering

- Spectrum: invert `G(t)` by non-negative least squares with a smoothness penalty and bootstrap over replicas (`network-dynamics-observables.md`). Compare dimensionless features with the experimental spectrum, not absolute times:
  the separation `log₁₀(τ_s/τ_R)`, the plateau height `G_eq/G_N` against the affine and phantom estimates, the stretching exponent of the terminal decay. Identify the exchange feature by check 9.
- Static `S(q)`: a swap does not move atoms, so `S(q)` of a state is unchanged at the instant of a swap; the exchange rule changes `S(q)` only through the stationary ensemble (check 3). Disagreement between simulated and measured
  `S(q)` at the same `q` after the length mapping is a model-structure issue, not an exchange issue.
- Dynamic scattering (XPCS, DLS): compute `F(q,t)` and two-time functions for the species that scatters in the experiment (filler beads, labelled strands, the whole melt), at `q` mapped through `σ`. Large `q` is dominated by
  segmental motion and should show little dependence on the exchange rate (test with check 9); the exchange-controlled relaxation of connectivity appears at low `q` only if the contrast follows the network `[heuristic]`. A decay time measured by `g₂` is not `τ_ex` without a model; compare
  its dependence on exchange rate in the simulation (check 9) with its dependence on temperature in the experiment.
- Rheo-X-ray orientation after a step strain can be computed from the simulated strand orientation tensor and compared with `G(t)` (stress-optic assumption).

## 5. `τ_ex`, `τ_R`, `τ_s`

Definitions (operational): `τ_ex = 1/k_end` for the partner-exchange time of one exchangeable end; `n_end` the number of exchangeable ends of an elastically active strand; `τ_R` the `1/e` time of `G(t) − G_eq` in the swap-off control; `τ_s` the terminal time of `G(t)` (state which: `1/ω_c`, `∫G/G(0)`, or a fit).

| Regime | Condition | Expectation | Test |
|---|---|---|---|
| Ideal associative, single mode | an exchange resets all stress of its strand; ends independent; new strand stress free in the current shape | `G = G_N e^{−t/τ_s}`, `τ_s = τ_ex/n_end` (script, part 1; bookkeeping only) | measure `n_end τ_s/τ_ex`; it is 1 only if one swap decorrelates the strand |
| Local hops | hop length at most `cutoff`, much smaller than the strand | a swap relaxes only part of the stress: `τ_s ≥ τ_ex/n_end`, ratio rising with strand length `[heuristic]` | measure `n_end τ_s/τ_ex` against strand length |
| Fast exchange | `τ_ex/n_end ≲ τ_R` | no resolved plateau; `G(t)` is a broadened decay; `τ_ex` and `τ_R` not separable | take `τ_ex` from pair persistence only |
| Sticky Rouse | `N_s ≫ 1` stickers per unentangled chain, `τ_ex` much longer than the Rouse time of one sticker-to-sticker segment | `τ_s ∼ τ_ex N_s²`, prefactor unreliable (see [transient-networks-and-can](../../transient-networks-and-can/SKILL.md)); a window `G' ≈ G'' ∝ ω^{1/2}` | vary `N_s` at fixed `τ_ex`: log-log slope near 2 |
| Dissociative sticker | bonds open, no partner swap | `τ_s ≳ τ_C`; rebinding lengthens `τ_s`; `G_N` falls with `T` | compare `τ_C`, `τ_ex`, `τ_s`; `G_N` falls faster than `∝ T` |

Entangled chains add a reptation time and are outside this table. Dimensionless groups to report: `τ_ex/τ_R`, `τ_s/τ_R`, `Wi = γ̇ τ_s`, `ω τ_s`.
