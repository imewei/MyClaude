# Bond models for exchangeable networks: what each LAMMPS tool represents

Open this file to pick the exchange model for a given chemistry, to check the restrictions of `fix bond/swap`, `bond/create`, `bond/break` and
`bond/react` before building an input, or to decide how to impose an Arrhenius exchange law. Network construction, the LAMMPS recipes and the
conservation checks are in [network-models](../../md-simulation-setup/references/network-models.md); protocols are in
[nonequilibrium-protocols](../../md-simulation-setup/references/nonequilibrium-protocols.md). Nothing is repeated from them here.

Versions checked on 2026-12-19: LAMMPS manual pages `fix_bond_swap`, `fix_bond_create`, `fix_bond_break`, `fix_bond_react` and `change_box` on
docs.lammps.org (default release docs; page footer git info 13Nov2026), and `src/MC/fix_bond_swap.cpp` on the **develop** branch (not a release tag). No
LAMMPS binary was available: no input below was run. Items marked `[verify]` need a test on your build.

## 1. Four models and what they represent

| Model | Tool (package) | Topology weight | What sets the rate | Restrictions (manual) |
|---|---|---|---|---|
| Physical sticker | attractive non-bonded pair potential (base LAMMPS) | Boltzmann by construction | well depth, friction, geometry | none beyond the pair style |
| Rule-based dissociative | `fix bond/break Nevery bondtype Rmax [prob fraction seed]` and `fix bond/create Nevery itype jtype Rmin bondtype [prob fraction seed ...]` (MC) | defined by the rules, no energy function | break: bond longer than `Rmax`; create: closest mutual partner within `Rmin`; both gated by `prob` | a created bond stays until a break rule removes it, and the reverse; molecule IDs are not updated; `Rmin` ≤ pair cutoff; set the `extra/bond/per/atom` and `extra/special/per/atom` keywords of `read_data` (the older 'extra bond per atom' header lines are deprecated) |
| Metropolis swap | `fix bond/swap Nevery fraction cutoff seed` (MC) | Boltzmann-like acceptance in the energy change; detailed balance not claimed | `Nevery`, `fraction`, density of eligible 4-tuples, acceptance | section 3 |
| Template reaction | `fix bond/react` with pre- and post-reaction molecule templates and a map file (REACTION) | none: distance-based probabilistic rules, optional constraints | `Nevery`, `Rmin`/`Rmax`, `prob`, the `arrhenius` constraint, `rate_limit` | needs a template for every reaction; molecule IDs are reset after each reaction by default (`reset_mol_ids`) |

Two consequences that are easy to miss:

- `fix bond/break` tests a **length**, not an energy. With the standard FENE bond (`K = 30 ε/σ²`, `R₀ = 1.5 σ`) the bond energy at `r = 1.3 σ` is
  about 47 ε in absolute terms (computed from `−(K R₀²/2) ln[1 − (r/R₀)²]`) and about 27 ε above the bond minimum once the WCA repulsion is included (reviewer calculation, 0.961 σ minimum), so a stretch criterion near `1.3 σ` is essentially never met thermally at `k_BT = 1`. Place `Rmax`
  from the bond-length histogram, and expect a first-passage rate that depends on `Rmax` through the bond potential, not on a free activation energy.
- `fix bond/create` joins the **closest mutual** pair within `Rmin` (`prob` thins them). The rate is a collision rate times `prob`; the topology it
  generates is not Boltzmann-weighted.

## 2. Chemistry versus model

| Mechanism | Rate depends on | Crosslink number | Fit |
|---|---|---|---|
| Dissociative (bond opens, free ends, bond closes) | `k_off(T)`, equilibrium constant `K(T)` | falls with `T` | sticker well, or `bond/break` + `bond/create`, or `bond/react` with forward and reversed templates. Verify the closed-bond fraction against `K(T)` |
| Associative with a free reactive group (`A–B + C → A–C + B`) | free-group concentration, catalyst | constant | `bond/react` with the free group as an atom (templates, `prob` or `arrhenius`). `fix bond/swap` has no free group, so it cannot reproduce rate ∝ concentration; its analogue is the density of eligible 4-tuples |
| Associative exchange of two bonds at once | density of close bonded pairs, barrier | constant | `fix bond/swap` (a four-body move) |
| Associative through an intermediate (extra bond forms, then an old bond breaks) | two steps | constant on average, transiently `f+1` | no single fix; a `bond/create` rule allowing valence `f+1` plus `bond/break`, or a two-step `bond/react` `[verify; untested]` |

The simulated exchange is always a coarse-grained rule. Whether a chemistry is better described by a free-group or a two-bond move is a modelling choice
to state in the methods, not a result.

## 3. `fix bond/swap`: restrictions and design rules

Manual (checked) unless marked.

- Part of the MC package; needs an atom style with molecule IDs; `special_bonds` must be 0 1 1; `newton on off` (set before `read_data`); dihedral and improper energy changes are **not**
  considered, so neither may be defined. Pair, bond and angle energy changes of the four atoms are included. For the sticker use case the angles must not
  include bonds between sticker sites. The page describes the fix as designed for idealised linear bead-spring chains, but states that LAMMPS does not check.
- Stated purpose: equilibrate chain melts faster (the page cites Sides, Grest, Stevens and Plimpton, J. Polym. Sci. B 42, 199 (2004)), and a sticker-site model where
  intra-chain sticker bonds swap into inter-chain ones. Dynamic crosslink exchange is a use of the move, not a documented one.
- Eligible 4-tuple: all four atoms in the fix group and owned by one processor; the four distances A1-A2, B1-B2, A1-B2, B1-A2 below `cutoff` (the two new
  bonds too, so a hop is local); A1 and B1 with the same molecule ID.
- **Molecule IDs, source versus manual.** The develop source (`fix_bond_swap.cpp`, not a release tag: check your release has the line) also has `if (molecule[inext] != molecule[jnext]) continue;`, i.e. A2 and B2 must share an
  ID as well. The manual lists only the A1/B1 rule, but its chain-length argument (IDs 1,2,3,4,5,6 along each chain) holds only if the second rule applies `[derived]`. With that line,
  an ID layout that gives every strand end its own ID has no eligible 4-tuple and the fix never swaps. Smoke test on a toy with two crosslinks and four strand
  ends: `thermo_style custom step f_sw[1] f_sw[2]` must show attempts above zero. A crosslink as A1 with a strand end as B1 would create
  crosslink-crosslink and end-end bonds, so the ID layout must keep the two classes apart `[derived]`; check any layout against the conservation tests.
- Proposal (source reading `[verify]`): the group atoms and the neighbours of each atom are visited in random permutations, but the loops over the bonds of A1 and B1 run in stored
  order, and the first eligible 4-tuple is tested, accepted or not, after which the processor stops. The choice among several eligible 4-tuples of one pair is
  therefore not uniform, and the manual does not claim detailed balance. New bonds take the bond types of the bonds they replace: keep one bond type for exchangeable bonds.
- Acceptance: `ΔE ≤ 0` accepted, else `exp(−ΔE/kT)`; `T` is the instantaneous temperature of the fix's own `compute temp` on group all (`fix_modify temp` replaces it). Velocities are
  unchanged, so total energy is not conserved: always thermostat.
- Counters: global vector `[1]` accepted swaps, `[2]` attempts (a 4-tuple was found), cumulative over all processors within one `run` command (the counters are zeroed when the fix initialises, so a new `run` restarts them). The accepted counter includes swap-backs, so it is **not** a count
  of partner changes: take lifetimes from pair identity.
- A swap triggers a neighbour-list rebuild; image flags can become inconsistent after a swap.
- Restarts do not carry the random-number state, and the swaps differ on a different processor count (tuples straddling domains are ineligible).

## 4. Time mapping: two clocks

The MD clock (`τ = σ√(m/ε)`, Langevin or DPD friction) governs segmental and Rouse motion. The swap fix has no clock of its own: its rate is attempts per MD step times acceptance.
Map the two separately.

1. Segmental/Rouse clock: match one measured time of the polymer (a segmental or Rouse time at one state point) to the same quantity measured in the simulation. Details: [multiscale-modeling](../../multiscale-modeling/SKILL.md).
2. Exchange clock: tune `Nevery` and `fraction` until the measured `τ_ex` (pair persistence, `exchange-observables-and-checks.md` section 2) equals the experimental exchange time expressed in
   the clock of step 1 at one temperature. Re-measure; never assume `τ_ex ∝ Nevery/fraction`.
3. Portable results are dimensionless: `τ_ex/τ_R`, `τ_s/τ_R`, `G_eq/G_N`, `ω τ_s`. An absolute `τ_s` in seconds inherits both calibrations.

## 5. Imposing an Arrhenius exchange law

Toy result (script, part 2): for a fixed set of proposals, `−d ln A/dβ` is the acceptance-weighted mean of `max(ΔE, 0)`. Real proposals depend on `T`
(for symmetric proposals from an equilibrium ensemble, `p(−ΔE) = e^{−βΔE} p(ΔE)`), so the swap fix gives a `T` dependence set by geometry and energetics of the model, not an `E_a`.

| Option | How | Cost and caveat |
|---|---|---|
| Fixed `T_sim`, imposed rate | choose `Nevery`/`fraction` at each target `T_phys` so that measured `τ_ex(T_phys) = τ_∞ e^{E_a/k_BT_phys}` | the polymer dynamics stay at `T_sim` by construction (no WLF); calibrate every point; saturation limits the fastest rate |
| `fix bond/react` with `arrhenius A n E_a seed` | per-attempt probability `A T^n e^{−E_a/k_BT}`; `T` is the instantaneous temperature averaged over the reaction-site atoms | the probability is per check, so the rate per time also depends on `Nevery`; the site temperature has relative standard deviation `√(2/3N)` (equipartition, `N` atoms; the manual says the temperature is computed as for `compute temp/chunk`, so the degrees-of-freedom convention is `[verify]`), which raises the mean probability and lowers the apparent `E_a` (script, part 3) |
| Custom move | multiply the Metropolis acceptance by a constant `e^{−βE_a}` | keeps the ratio of forward to reverse acceptance, so detailed balance holds for symmetric proposals; needs code outside the fix; effective barrier is `E_a` plus the Metropolis slope; not available in the fix |
| Hybrid kinetic Monte Carlo and MD | draw exchange events from rates with an explicit `E_a` (possibly stress dependent), relax with MD between events | most control, most code; rates for single events: [rare-events-sampling](../../rare-events-sampling/SKILL.md) |

Stress acceleration `[derived]`: load lowers `ΔE` of an exchange that relaxes a stretched bond by the elastic energy released, so the acceptance rises like `e^{−ΔE/kT}` (a Bell-like exponential) while `ΔE > 0`
and saturates at the attempt rate once `ΔE ≤ 0`. The exchange speed-up under load is therefore capped, unlike a barrier-lowering law (see the force-dependent rates in [rare-events-sampling](../../rare-events-sampling/references/bond-exchange-and-rearrangement-events.md)).
