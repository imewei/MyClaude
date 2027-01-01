---
name: transient-networks-and-can
disable-model-invocation: true
description: Transient network rheology — physical gels and associative polymers (reversible non-covalent stickers) and covalent adaptable networks, dissociative and associative (vitrimers), with bond-exchange kinetics. Use for stress relaxation, sticky Rouse and sticky reptation, bond lifetime versus network relaxation, bond exchange and Arrhenius activation energy, Green-Tobolsky, and extracting bond lifetimes from rheology plus scattering. Linear viscoelastic fitting goes to constitutive-equations and dma-rheology; filler effects to nanocomposites-and-adaptive-materials.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Transient Networks & Covalent Adaptable Networks (CAN)

Modeling materials whose network connectivity itself relaxes over time.

## Expert Agent

- **`continuum-mechanics-engineer`** — Transient-network constitutive modeling and bond-kinetics fitting.

## Classes of Transient Network

| Class | Bond chemistry | Relaxation mechanism | Crosslink density |
|-------|----------------|----------------------|-------------------|
| Physical / associative networks | Reversible non-covalent stickers (H-bonding, ionic, metal-ligand, hydrophobic) | Sticker dissociation; may rebind at the same or another partner | Drops if bonds do not reform; can flow or dissolve |
| Dissociative CANs | Covalent bond breaks, then reforms (e.g. Diels-Alder) | Thermally activated bond breaking | Falls with T (little if `K_eq` stays large, then `τ(T)` can look vitrimer-like Arrhenius); may pass through a gel-sol transition |
| Associative CANs (vitrimers) | Exchange through an associative step: new bond forms before the old one breaks, usually catalysed | Bond-exchange rate | Constant |

"CAN" is the superset; only the associative subset are vitrimers. A well-designed vitrimer keeps constant crosslink density and behaves like a liquid whose viscosity follows the exchange rate, which is why it reprocesses like a thermoplastic yet keeps thermoset-like properties at use temperature.

## Governing Equations

**Single-mode network** (Green-Tobolsky / Tanaka-Edwards simplest form): strands are created and destroyed at equal rates, the destruction rate is independent of strain, strands are Gaussian, deformation is affine and small. Then

```text
G(t) = G_N exp(-t/τ),   G_N = ν k_B T   (ν: density of elastically active strands)
G'(ω) = G_N (ωτ)²/(1+(ωτ)²),  G''(ω) = G_N ωτ/(1+(ωτ)²),  η₀ = G_N τ,  G' = G'' at ω = 1/τ
```

After a small step strain γ₀, `σ(t) = G_N γ₀ exp(-t/τ)`. For a vitrimer τ is set by the exchange rate; for a physical network by sticker dissociation.

Green-Tobolsky treats bond breaking and reformation as a first-order kinetic process. Arrhenius (not WLF) viscosity is the vitrimer signature but only supporting evidence (checklist below).

**Distributions.** Stretched exponential `G(t) = G_N exp[-(t/τ*)^β]` has `⟨τ⟩ = (τ*/β) Γ(1/β)`; state which time is reported (τ*, ⟨τ⟩, or 1/ω_c). A Maxwell spectrum `Σ g_i exp(-t/τ_i)` is the extension for several bond types, but free-form inversion is ill-posed: do not read separate peaks as separate bond types without independent evidence.

**Temperature.** Exchange-limited: `τ(T) = τ_∞ exp(E_a/RT)` (Arrhenius). Segmental-motion-limited: WLF. Vitrimer topology-freezing temperature `T_v` is operational (viscosity reaching 10¹² Pa·s). Near Tg segmental dynamics dominate, so Arrhenius is expected only well above Tg; many vitrimers deviate (catalyst, dissociative side channel, Tg coupling), so treat Arrhenius as a test, not an assumption.

## Sticky Rouse and Sticky Reptation (scalings)

The Rouse model with "sticker" groups that transiently associate has two timescales: fast Rouse-like motion between stickers and slow terminal relaxation gated by sticker unbinding. For strongly associating systems `τ_s`, not the strand's own Rouse time, sets the terminal time, but spacing and sticker number matter too. Chain with `N_s` stickers, effective sticker lifetime `τ_s` much longer than the Rouse time of a strand between stickers, unentangled, no sticker clustering:

- Sticky Rouse terminal time `τ_sR ∼ τ_s N_s²` (O(1) prefactor not reliable). It depends on `N_s` and strand spacing as well as on `τ_s`.
- For `1/τ_sR < ω < 1/τ_s` (a window exists only for `N_s ≫ 1`): `G' ≈ G'' ∝ ω^{1/2}` (Rouse form with sticker-renormalised friction).
- Entangled: sticky reptation. Doi-Edwards with sticky-Rouse friction gives `τ_rep ∼ Z τ_sR ∼ τ_s N_s² Z` (`Z` entanglements per chain); the exact power and prefactor in Leibler, Rubinstein and Colby (1991) are not confirmed `[verify]`.
- Fails for sticker clusters (multiplets), broad `τ_s` distributions, intramolecular loops, and near the gel point (use the critical gel: `G' ∝ G'' ∝ ω^n`, frequency-independent `tan δ = tan(nπ/2)`; the moduli are equal only for n = 1/2).

## Bond Lifetime vs Network Relaxation

- The `τ_s` that enters a model is an effective lifetime. The measured terminal time also contains rebinding, topology (`N_s`, loops), and entanglement, so `τ_rheo` is not the bare lifetime of one association.
- Ideal dissociative network: `τ_rheo ≈ τ_b`. Sticky Rouse: `τ_rheo ∼ τ_s N_s²`. Associative (bimolecular) exchange: `τ_rheo ∼ 1/(k₂ [free groups])`, with the catalyst entering `k₂` or the concentration; the prefactor is topology dependent, so calibrate it on data.
- Deborah number `De = τ/t_obs`: `De ≫ 1` keeps memory (elastic); `De ≪ 1` erases it (viscous).

## Extracting Bond Lifetimes: Rheology + Scattering

1. SAOS at ≥ 5 temperatures; time-temperature superposition. Record failures (vertical shifts, changing shape).
2. Identify the regime: terminal (`G' ∼ ω²`, `G'' ∼ ω`), sticky Rouse (`ω^{1/2}`), plateau (`G' > G''`, gel), critical gel.
3. Fit stress relaxation or `G*(ω)` for `τ_long(T)` (stretched exponential or Maxwell spectrum) with honest errors.
4. Regress `ln τ` on `1/T`: `E_a ± se`, with a χ² check; inflate errors if the line does not fit.
5. Measure bond kinetics independently where possible (FTIR band, NMR, dielectric): `k(T)` and equilibrium constant. Compare `E_a`.
6. Check scattering consistency: orientation relaxation after a step strain (rheo-SAXS/SANS) against stress relaxation; XPCS/DLS `τ(q)` on tracers or labelled segments. Agreement says one process controls both; a mismatch separates local from terminal relaxation.

| Probe | Observable | Gives | Caveat |
|---|---|---|---|
| SAOS / TTS | G', G'', `a_T` | `τ_long(T)`, `E_a` | effective time, not bare lifetime |
| Stress relaxation | G(t) | spectrum, stretched-exponential `τ*, β` | choose the reported time |
| Creep recovery | permanent set | exchange vs permanent network | needs unloading at fixed T |
| Rheo-SAXS / SANS | anisotropy after step | orientation time | stress-optic assumption; 2D reduction and anisotropy: [saxs-waxs-reduction](../saxs-waxs-reduction/SKILL.md) |
| XPCS / DLS | `g₂(q,t)` | `τ(q)`, plateau (gel) | contrast: single-component networks scatter weakly; `τ(q)` at rest or after cessation, because under shear advection sets `τ ≈ 1/(q_x γ̇ σ_y)` (see [rheo-xpcs](../rheo-xpcs/SKILL.md)) |
| FTIR / NMR / dielectric | bond population, local rates | `k(T)`, `K_eq(T)` | local, not network, time |

## Diagnostic Checklist

- [ ] Confirm crosslink density is constant across the temperature/time range (vitrimer; plateau `G_N ∝ T`) vs. dropping (physical or dissociative network); use gel fraction or swelling
- [ ] Arrhenius vs. WLF temperature dependence is supporting evidence only: neither fit alone identifies topology exchange, so combine it with independent evidence on connectivity and bond kinetics
- [ ] Several bond types: a single exponential under-fits; use a distribution of exchange rates (the Prony-series extension of one Maxwell element)

## Memory in a Bond-Exchanging Network

- *Linear:* hold strain γ₀ for `t_r`, then return to zero strain. Single mode: `σ(t>t_r) = −G_N γ₀ (1 − e^{−t_r/τ}) e^{−(t−t_r)/τ}`. The reversal amplitude encodes the hold time and decays with τ(T). This is Boltzmann fading memory, not memory formation in the sense of `science-suite:physical-learning-systems`.
- *Nonlinear:* bonds formed under strain are stress-free in the strained shape (Tobolsky two-network picture), leaving a permanent set; exchange can be force dependent (Bell form `k_off(f) = k_off⁰ exp(f x_b/k_BT)` for slip bonds). Holding above `T_v` reprograms the reference shape, and the stored shape decays with `τ(T)`.
- Stress-dependent exchange kinetics could implement a local learning rule; whether it does in a given network is open.

## Further reading in this skill

`references/bond-lifetime-extraction.md` — run-tested Arrhenius extraction with uncertainty from stretched-exponential stress relaxation, the mean-time identity, and a decision table for ambiguous data. Open before fitting τ(T) or comparing rheology with scattering times.

## Delegation

For the stochastic bond-kinetics derivation, delegate to `statistical-physicist`. For fitting relaxation data to a broader constitutive framework, see `science-suite:constitutive-equations`; for DMA and TTS practice, `science-suite:dma-rheology`. For filled and self-healing composites, `science-suite:nanocomposites-and-adaptive-materials`. For memory write/read protocols, `science-suite:physical-learning-systems`.

See also: [vitrimer-bond-swap-simulation](../vitrimer-bond-swap-simulation/SKILL.md) (choosing and checking the exchange model for bond-swap networks); [polymer-network-synthesis](../polymer-network-synthesis/SKILL.md) (exchange chemistry, stoichiometry, gel point); [dielectric-spectroscopy](../dielectric-spectroscopy/SKILL.md) (when exchange is dielectrically visible).
