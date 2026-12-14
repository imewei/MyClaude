---
name: glass-and-collective-dynamics
disable-model-invocation: true
description: Glass physics, jamming, and collective phenomena in disordered/soft-matter systems — random landscapes, aging, cooperative dynamics, and percolation theory. Use when analyzing glassy relaxation, jamming transitions, aging dynamics, cooperative/collective particle motion, or percolation thresholds in filler networks or disordered media.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Glass & Collective Dynamics

Cooperative and collective phenomena in disordered and glassy soft-matter systems.

## Expert Agent

- **`statistical-physicist`** — Glass physics, jamming, percolation, and collective-dynamics theory.

## Glass & Jamming

- **Glass transition**: dynamical arrest without long-range structural order — relaxation times grow dramatically on cooling (often described phenomenologically by Vogel-Fulcher-Tammann, `τ = τ₀ exp(DT₀/(T-T₀))`, which formally diverges at `T₀ < Tg`). The measured Tg is an operational value (e.g. τ ≈ 100 s), not the VFT divergence temperature.
- **Jamming**: analogous arrest driven by density/packing rather than temperature — a jammed packing is mechanically rigid despite being disordered, characterized by the jamming point `φⱼ` (random close packing for frictionless spheres, ≈0.64 in 3D).
- **Aging**: glassy/jammed systems never fully equilibrate on experimental timescales — their properties (relaxation time, mechanical response) continue to evolve ("age") with waiting time since preparation/quench, breaking time-translation invariance.

## Cooperative & Collective Dynamics

Dynamics in dense/disordered systems are often dominated by cooperative rearrangements (groups of particles moving together) rather than independent single-particle motion — this is the microscopic origin of the dramatic slowdown near the glass transition despite only modest structural changes. Dynamical heterogeneity (spatially varying local relaxation rates) is the key diagnostic, measured via multi-point correlation functions (e.g. the four-point susceptibility χ₄).

## Percolation Theory

- **Percolation threshold `pc`**: the critical occupation/connection probability at which a system-spanning cluster first appears.
- **Universality**: near `pc`, cluster-size distributions and connectivity properties follow power laws with universal critical exponents depending only on dimensionality and percolation type (site vs. bond), not microscopic details.
- **Estimating `pc`**: simple-cubic lattice site ≈ 0.312, bond ≈ 0.249; overlapping spheres in 3D continuum, volume fraction ≈ 0.29; high-aspect-ratio rods, `φc` scales roughly as 1/aspect ratio (excluded-volume argument). Real filler systems deviate with dispersion, polydispersity, and tunneling/contact criteria.
- **Application to filler networks**: a nanocomposite's filler particles form a percolating network above their own geometric percolation threshold — this is the statistical-mechanics basis for the property jump referenced (but not derived) in `science-suite:nanocomposites-and-adaptive-materials`.

## Routing Within This Skill

| Question | Answer here covers |
|----------|----------------------|
| "Why does relaxation slow down approaching Tg?" | Glass transition phenomenology, VFT law |
| "What's the jamming point for this packing?" | Jamming transition, random close packing |
| "Why hasn't this system's properties stabilized?" | Aging, breaking of time-translation invariance |
| "Are these particles moving cooperatively?" | Dynamical heterogeneity, four-point susceptibility |
| "What filler fraction gives a percolating network?" | Percolation threshold, critical exponents |

## Delegation

For applying a percolation threshold to nanocomposite property prediction (not deriving the threshold itself), see `science-suite:nanocomposites-and-adaptive-materials`. For active-matter collective phenomena specifically (self-propelled particles, flocking), see `science-suite:active-matter` — that skill covers a different (non-equilibrium, driven) mechanism for collective behavior than the equilibrium/quenched-disorder mechanisms here.
