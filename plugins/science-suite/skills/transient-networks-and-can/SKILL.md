---
name: transient-networks-and-can
disable-model-invocation: true
description: Transient network rheology — physical gels (reversible non-covalent crosslinks) and covalent adaptable networks (vitrimers) with bond-exchange kinetics. Use when modeling stress relaxation in self-healing gels, vitrimers, or any material with reversible/exchangeable crosslinks, including sticky Rouse and Green-Tobolsky models.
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

## Two Classes of Transient Network

| Class | Crosslink Type | Relaxation Mechanism |
|-------|-----------------|------------------------|
| Physical networks | Reversible non-covalent (H-bonding, ionic, hydrophobic) | Bond lifetime — a crosslink breaks and may or may not reform at the same location |
| Covalent adaptable networks (vitrimers) | Permanent covalent connectivity, but bonds exchange via a catalyzed reaction | Bond-exchange reaction rate — network topology changes but connectivity (crosslink density) stays constant |

This distinction matters: physical networks can flow and dissolve (crosslink density itself drops if bonds don't reform), while a well-designed vitrimer maintains constant crosslink density and instead behaves like a viscosity that depends on exchange-reaction rate — this is why vitrimers can be reprocessed like thermoplastics while retaining thermoset-like properties at use temperature.

## Sticky Rouse Model (Physical Networks)

Extends the Rouse model of polymer dynamics by adding "sticker" groups that transiently associate. Relaxation occurs on two timescales: fast Rouse-like motion between stickers, and slow terminal relaxation gated by sticker unbinding. For strongly associating systems the sticker lifetime sets the timescale of terminal relaxation rather than the polymer's intrinsic Rouse time, but the terminal time also depends on sticker spacing and the number of stickers per chain, not on the lifetime alone.

## Green-Tobolsky Model (Bond-Exchange Kinetics)

Treats bond breaking/reformation as a first-order kinetic process. For a single exchange rate, stress relaxation follows:

```
σ(t) = σ₀ exp(-t/τ_exchange)
```

where `τ_exchange` is set by the bond-exchange reaction rate (typically Arrhenius in temperature: `τ_exchange = τ₀ exp(Ea/RT)`). This gives vitrimers their signature Arrhenius (not WLF) temperature dependence of viscosity — a diagnostic distinguishing vitrimer behavior from conventional polymer melt rheology.

## Diagnostic Checklist

- [ ] Confirm crosslink density is constant across the temperature/time range studied (vitrimer) vs. dropping (physical network dissociation)
- [ ] Check whether stress relaxation follows Arrhenius (vitrimer, bond-exchange-limited) or WLF (conventional polymer, reptation/segmental-motion-limited) temperature dependence — supporting evidence only: neither fit alone uniquely identifies topology exchange, so combine it with independent evidence on network connectivity (e.g., gel fraction/swelling, constant crosslink density) and bond kinetics
- [ ] For multi-exchange-rate systems (multiple bond types), a single Green-Tobolsky exponential under-fits — use a distribution of exchange rates (analogous to the Prony series extension of a single Maxwell element)

## Delegation

For the underlying stochastic bond-kinetics derivation (rather than the engineering constitutive fit), delegate to `statistical-physicist`. For fitting the resulting relaxation data to a broader constitutive framework, see `science-suite:constitutive-equations`.
