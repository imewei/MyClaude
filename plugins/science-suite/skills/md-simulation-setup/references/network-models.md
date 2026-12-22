# Coarse-grained polymer-network models: Kremer-Grest networks, reversible and bond-swap dynamics

Open this file to build a bead-spring network, make its crosslinks reversible or exchangeable, and set the exchange
kinetics. Protocols that drive the finished network (shear, LAOS, quench, aging, training cycles) are in
`nonequilibrium-protocols.md`. Lifetimes and spectra are extracted with `trajectory-analysis`
(`references/network-dynamics-observables.md`). Lengths in `σ`, energies in `ε`, time `τ = σ√(m/ε)`, `k_B T` in `ε`.

## 1. The Kremer-Grest (KG) bead-spring model

- Non-bonded: purely repulsive Weeks-Chandler-Andersen (WCA), the LJ potential cut and shifted at `r_c = 2^(1/6) σ`:
  `U_WCA = 4ε[(σ/r)¹² − (σ/r)⁶] + ε` for `r < 2^(1/6) σ`, zero beyond.
- Bonded: FENE, `U_FENE = −(K R₀²/2) ln[1 − (r/R₀)²]` for `r < R₀`, with the standard `K = 30 ε/σ²`, `R₀ = 1.5 σ`.
  Combined with the WCA repulsion between bonded beads this gives a mean bond length of about 0.97 σ (Kremer and Grest, 1990) and
  prevents strand crossing at the usual density and temperature. Standard state point: `k_B T = 1.0 ε`, melt density `ρ = 0.85 σ⁻³`.
- Integration: velocity-Verlet with a Langevin thermostat (damping time of order `1 τ`) and `Δt` of 0.005-0.012 τ.
  A Langevin thermostat does not conserve momentum, so there are no hydrodynamics. A DPD thermostat conserves momentum and
  keeps them. In a dense melt hydrodynamic interactions are screened, so dynamics are Rouse-like below `N_e` either way.
- Entanglement length `N_e` depends on the estimator; name it when you state chain length relative to it. Primitive-path analysis gives
  about 65-85 for the flexible model; an older mean-squared-displacement crossover estimate gives about 35 (both values from
  recall, not checked against the papers [verify]).
- Stiffness: add a bending potential `k_θ(1 − cos θ)` for semiflexible strands. `fix bond/swap` ignores dihedral and improper
  energy changes, so use neither with that fix. Angle energies are included in the swap energy change for chain-melt swaps; for the
  sticker use case the manual says angles must not include bonds between sticker sites. For a crosslink network (an undocumented
  use) test an angle term on a small system before production.
- Mapping to physical units is a modelling choice, not a derivation: fix `σ` from a Kuhn length or monomer volume and `ε`
  from `k_B T`; example `ε/σ³ ≈ 4 MPa` for `ε = k_B·298 K`, `σ = 1 nm`. Time mapping: see `multiscale-modeling`.

```lammps
# illustrative, not run: syntax checked against the LAMMPS manual (bond_style fene, special_bonds, fix bond/swap)
units           lj
atom_style      bond
newton          on off                  # bonds stored on both atoms, as fix bond/swap needs for exchangeable bonds; before read_data
boundary        p p p
read_data       network.data            # beads + FENE bonds; type 2 = crosslink bead (molecule ID X shared by all crosslinks), type 3 = strand-end bead (molecule ID Y shared by all strand-end beads, Y != X)
bond_style      fene
bond_coeff      * 30.0 1.5 1.0 1.0      # K = 30 eps/sigma^2, R0 = 1.5 sigma, eps, sigma
special_bonds   fene                    # lj/coul 0 1 1: no pair force between bonded beads
pair_style      lj/cut 1.12246152962189 # WCA: cut at 2^(1/6) sigma
pair_modify     shift yes
pair_coeff      * * 1.0 1.0
neighbor        0.4 bin
timestep        0.005
fix             nve all nve
fix             th all langevin 1.0 1.0 1.0 48291   # Tstart Tstop damp seed
group           xl type 2 3                          # exchangeable beads
fix             sw xl bond/swap 50 0.5 1.3 8123      # Nevery fraction cutoff seed; cutoff < R0
```

## 2. Building the network

- End-linked (telechelic strands plus `f`-functional crosslinkers) or randomly crosslinked melt (bonds created between
  beads closer than a cutoff). Record conversion `p`, functionality and strand-length distribution.
- Mean-field gel point for `A_f + B_g` end-linking with equal reactivity and no loops: `p_A p_B (f−1)(g−1) = 1`, where
  `p_A`, `p_B` are the conversions of the two groups. Loops and unequal reactivity shift it; compare with the measured graph.
- Elastic estimates for checking the simulated plateau modulus `G_N`: affine `G = ν k_B T` and phantom `G = (1 − 2/f) ν k_B T`,
  `ν` the number density of elastically active strands (dangling ends and free chains excluded: prune them iteratively
  from the connectivity graph before counting). Entanglements add to these; the sol fraction does not contribute.
- Relax the as-built network before any measurement (energy and pressure flat; MSD of crosslinks bounded). Check bond
  lengths against `R₀` after crosslinking; overstretched initial bonds crash FENE.

## 3. Reversible and exchangeable bonds

| Mechanism | LAMMPS tool | Notes |
|-----------|-------------|-------|
| Physical association (stickers) | attractive pair potential between sticker beads | bonds form and break physically; lifetime is Arrhenius-like in the well depth; equilibrium is Boltzmann |
| Rule-based association/dissociation | `fix bond/create` (`Nevery itype jtype Rmin bondtype ... prob fraction seed`), `fix bond/break` (`Nevery bondtype Rmax ... prob fraction seed`) | rates set by `Nevery`, `prob` and the distance cutoffs; no energy function, so the stationary state is defined by the rules, not by detailed balance; check that `Rmin < Rmax` hysteresis does not flicker |
| Bond exchange (vitrimer-like, sticker pairs) | `fix bond/swap Nevery fraction cutoff seed` | Metropolis on the energy change: bonds `A1-A2`, `B1-B2` become `A1-B2`, `B1-A2`; accepted if `ΔE ≤ 0` or with probability `exp(−ΔE/kT)`. Eligible 4-tuples: all four beads in the fix group; the four distances A1-A2, B1-B2, A1-B2, B1-A2 below `cutoff` (keep `cutoff < R₀`); **A1 and B1 carry the same molecule ID, and so do A2 and B2** (both conditions are in the source; the manual states only the first) [verify on your build]. Requires `special_bonds` 0 1 1, molecule IDs (`atom_style bond`) and `newton on off` (the manual requires it for the sticker model, so that the bond is stored on both atoms); no dihedral or improper; angle energy changes are included for chain-melt swaps, but for sticker pairs angles must not include bonds between sticker sites. The manual's documented sticker use case gives all sticker sites one molecule ID, so sticker-sticker bonds exchange partners while chain lengths are untouched. Giving every bead of a chain the same ID restricts swaps to that chain; one ID for all chains makes chain lengths change (see manual note) |
| Template-based reactions | `fix bond/react` | for chemistry with explicit reaction templates; not used for simple swaps |

Setting the exchange rate for bond swap:
- The LAMMPS fix has no activation-barrier parameter. The exchange kinetics follow from `Nevery`, `fraction`,
  the geometry criteria and the energy change. Reducing `fraction` or raising `Nevery` slows exchange.
- Per invocation each processor attempts at most one swap, whether it is accepted or not, so the exchange rate is capped by
  (processors)/`Nevery` per step; in a large system the cap can become the rate-limiting factor. Measure the lifetime instead of assuming it.
- The Boltzmann criterion uses the fix's own temperature compute (`compute fix-ID_temp all temp`, whole system). Under shear assign a
  compute with the streaming velocity removed: `fix_modify sw temp T` with `compute T all temp/deform`.
- After a swap, image flags can be inconsistent: dump unwrapped coordinates are unreliable. Reconstruct unwrapped positions
  from frame-to-frame minimum-image displacements before computing MSD or `F_s(q,t)`; `ρ_q` with commensurate `q` is unaffected.
- Detailed balance: multiplying the Metropolis acceptance by a constant `e^(−βE_a)` (same forward and back) keeps the
  equilibrium distribution unchanged and only slows the kinetics. This needs a custom move; the fix does not offer it.
  The rate per eligible pair is the attempt frequency times the acceptance probability; calibrate it empirically
  from the measured bond-exchange lifetime (see `trajectory-analysis`).
- Crosslink exchange: take group = crosslinks plus strand-end beads, one molecule ID X shared by all crosslinks and a second ID Y shared by all strand-end beads (not a unique ID per strand end: the source requires A2 and B2, as well as A1 and B1, to share a molecule ID, so unique IDs leave no eligible swap) [verify on your build], and `newton on off`. Then A1 and B1 can only both be crosslinks (or both strand ends), and A2, B2 the strand ends (or crosslinks) (if no two crosslinks are bonded
  to each other), so every swap conserves crosslink valence, strand length and the number of bonds. The manual documents only the
  chain-melt and sticker-pair use cases, so crosslink swaps with valence above two are undocumented: keep the small-system test of those
  three conservation laws.
- A barrier that is independent of stress understates stress-accelerated exchange; see
  `rare-events-sampling` (`references/bond-exchange-and-rearrangement-events.md`, force-dependent rates) for how to
  measure `k_ex` versus load from an atomistic model and feed it into the swap rule.
- Conservation checks every run: number of bonds, valence of each crosslink, connectivity graph (no isolated clusters
  unless intended), no bond longer than `R₀`.

Three distinct times in an exchanging network, not to be conflated: first-passage bond lifetime `τ_C` (a bond breaks), partner
exchange time `τ_ex` (a bond end binds a different partner), and stress relaxation time `τ_s` (from `G(t)`). Rebinding of
the same partner makes `τ_C < τ_ex`; strand topology and the number of stickers per strand set how `τ_s` relates to them
(sticky-Rouse and Green-Tobolsky pictures: `transient-networks-and-can`).

See also: [vitrimer-bond-swap-simulation](../../vitrimer-bond-swap-simulation/SKILL.md) (choosing and checking the exchange model for bond-swap networks); [polymer-network-synthesis](../../polymer-network-synthesis/SKILL.md) (real chemistry, stoichiometry and gel point behind the model).
