---
name: glass-and-collective-dynamics
disable-model-invocation: true
description: Glass physics, jamming, and collective phenomena in disordered soft matter — aging and rejuvenation, waiting-time dependence and broken time-translation invariance, how relaxation evolves with age, dynamic heterogeneity (χ₄), cooperative rearrangements, trap models, and percolation. Use for "aging and rejuvenation", "waiting-time dependence", "dynamic heterogeneity", jamming, or percolation in filler networks. Computing g₂ or two-time maps from XPCS data goes to correlation-computational-methods; writing and reading memory goes to physical-learning-systems.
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
- **Aging**: glassy/jammed systems never fully equilibrate on experimental timescales; their properties evolve with waiting time since preparation, breaking time-translation invariance (next section).

## Aging, Rejuvenation & Waiting-Time Dependence

**Two-time correlation.** For a fluctuating observable A, `C(t_w+t, t_w) = ⟨δA(t_w+t) δA(t_w)⟩` (normalised). Time-translation invariance (TTI) means C depends on the lag `t` only; aging means it also depends on the age `t_w`. In XPCS the two-time function is `G(q;t₁,t₂) = ⟨I_p(t₁)I_p(t₂)⟩_p / (⟨I_p(t₁)⟩_p⟨I_p(t₂)⟩_p)` over pixels p of a ring at |q|, and the Siegert relation gives `G = 1 + c₀ f²` with contrast c₀ and normalised intermediate scattering function f. A one-time g₂ from a time average is valid only if the averaging window is short compared with the age scale.

**Scaling forms** (empirical): `f = exp[−(t/τ(t_w))^β]` with `τ ∝ t_w^μ`.
- μ = 1: simple aging, f depends on `t/t_w`. μ < 1: sub-aging (common in glassy polymers and soft glasses). μ > 1: hyper-aging (reported for some gels and colloidal glasses).
- β < 1 stretched (heterogeneous relaxation); β > 1 compressed, frequently seen in arrested, gel-like systems with `τ ∝ q⁻¹` instead of the diffusive `q⁻²`. The microscopic origin of compressed forms (internal-stress relaxation is one proposal) is debated.

**Reference models.**
- *Trap model* (mean field): waiting-time density `ψ(τ) ∼ τ^(−1−x)`, 0 < x < 1 (x = T/T_g for exponentially distributed trap depths), has infinite mean waiting time, so it ages simply: the probability of no hop between `t_w` and `t_w+t` depends on `t/t_w` only (for x = 1/2 it is `(2/π) arcsin√(t_w/(t_w+t))`; tested in the reference). For x > 1 the dynamics are stationary.
- *Soft glassy rheology* adds strain to trap dynamics with a noise temperature x: x < 1 aging glass with yield stress, 1 < x < 2 power-law fluid `G′ ∼ G″ ∼ ω^(x−1)`.
- *Struik physical aging* (polymer glasses): creep compliance measured at several ages `t_e` collapses under a horizontal shift `t → t/t_e^μ` (μ about 1 well below Tg, falling toward 0 near Tg), valid while the test time is much shorter than `t_e`.

**Rejuvenation.** Heating above Tg or large deformation lowers the age; define `t_w = 0` at the end of the rejuvenating step and log it. Whether shear acts like a temperature increase is system dependent and contested: some systems rejuvenate under moderate shear, others over-age. In spin glasses, temperature cycling shows rejuvenation together with retained memory of earlier temperatures (established); see `science-suite:physical-learning-systems`.

**FDT violation.** Use absolute times `t > t_w`: `C(t,t_w) = ⟨δA(t)δA(t_w)⟩`, and `R(t,t_w)` the response at `t` to a field conjugate to A applied at `t_w`. Equilibrium gives `R = ∂C/∂t_w / (k_BT)`; aging systems give `R = X(t,t_w) ∂C/∂t_w / (k_BT)` and `T_eff = T/X`. Well defined in mean-field models; as a measured temperature in real glasses and colloids it is observable dependent and contested.

**Workflow: relaxation versus age.**
1. Build the two-time map with narrow diagonal age windows (width ≪ `t_w`).
2. Fit `g₂ − 1 = c₀ exp[−2(t/τ)^β]` per window; keep the τ–β covariance.
3. Fit `ln τ` against `ln t_w` for μ with weights from the fit errors; or fit all windows jointly with shared μ (Optimistix least squares, or NumPyro with ArviZ diagnostics).
4. Repeat at several q; the exponent of `τ(q)` distinguishes diffusive (2) from ballistic-like (1) relaxation.
5. Repeat with a dose series: beam damage can mimic rejuvenation or speed up dynamics in polymers.

**Pitfalls.** An age window wide compared with `t_w` biases β downward (τ and μ barely move; tested); τ and β are strongly correlated in a fit; two ages are not a scaling test.

## Cooperative & Collective Dynamics

Dynamics in dense/disordered systems are often dominated by cooperative rearrangements (groups of particles moving together) rather than independent single-particle motion — this is the microscopic origin of the dramatic slowdown near the glass transition despite only modest structural changes. Dynamical heterogeneity (spatially varying local relaxation rates) is the key diagnostic, measured via multi-point correlation functions.

- **Four-point susceptibility**: `χ₄(t) = N[⟨Q²⟩ − ⟨Q⟩²]`, `Q(t) = (1/N) Σᵢ w(|rᵢ(t) − rᵢ(0)|)` with a window w of width a fraction of a particle diameter (normalisation conventions and ensemble matter). Its peak height grows with the number of cooperatively rearranging particles and its peak time is near `τ_α`.
- **Experimental analogue**: the variance over time windows (or pixels) of the instantaneous degree of correlation in XPCS/DLS; definitions vary, so state the one used.
- **Adam–Gibbs** (phenomenological): `τ = τ₀ exp[C/(T S_c)]` with configurational entropy `S_c`; assumes cooperativity tied to entropy, not universally validated.
- **Elastoplastic picture**: localised shear transformations redistribute stress elastically over long range and trigger avalanches; soft spots acting as bistable (hysteron-like) units is a plausible link to cyclic-shear memory, supported by simulation.

## Percolation Theory

- **Percolation threshold `pc`**: the critical occupation/connection probability at which a system-spanning cluster first appears.
- **Universality**: near `pc`, cluster-size distributions and connectivity properties follow power laws with universal critical exponents that depend on dimensionality only. Site and bond percolation on ordinary short-range lattices share the same exponents; lattice type and site versus bond change `pc`, not the exponents.
- **Estimating `pc`**: simple-cubic lattice site ≈ 0.312, bond ≈ 0.249; overlapping spheres in 3D continuum, volume fraction ≈ 0.29; high-aspect-ratio rods, `φc` scales roughly as 1/aspect ratio (excluded-volume argument). Real filler systems deviate with dispersion, polydispersity, and tunneling/contact criteria.
- **Application to filler networks**: a nanocomposite's filler particles form a percolating network above their own geometric percolation threshold — this is the statistical-mechanics basis for the property jump referenced (but not derived) in `science-suite:nanocomposites-and-adaptive-materials`. Bond percolation of strands is the gel-point picture used in `science-suite:transient-networks-and-can`. Gel point from stoichiometry and functionality: [polymer-network-synthesis](../polymer-network-synthesis/SKILL.md).

## Routing Within This Skill

| Question | Answer here covers |
|----------|----------------------|
| "Why does relaxation slow down approaching Tg?" | Glass transition phenomenology, VFT law |
| "What's the jamming point for this packing?" | Jamming transition, random close packing |
| "Why hasn't this system's properties stabilized?" | Aging, breaking of time-translation invariance |
| "How does τ change with waiting time?" | Scaling forms, μ, extraction workflow |
| "Did shear reset the age?" | Rejuvenation, `t_w = 0` convention |
| "Are these particles moving cooperatively?" | Dynamical heterogeneity, four-point susceptibility |
| "What filler fraction gives a percolating network?" | Percolation threshold, critical exponents |

## Further reading in this skill

`references/aging-and-two-time.md` — run-tested examples: renewal-process aging against the arcsine law, extraction of τ(t_w) and μ from a synthetic two-time map, age-window bias, and a NumPyro sketch. Open before fitting aging data or designing an age series.

## Delegation

Computing g₂ or two-time maps from detector data: `science-suite:correlation-computational-methods`. Memory write/read protocols and Kovacs: `science-suite:physical-learning-systems`. Applying a percolation threshold to nanocomposite property prediction: `science-suite:nanocomposites-and-adaptive-materials`. Fluctuation theorems and FDT derivations: `science-suite:non-equilibrium-theory`. Active-matter collective phenomena (self-propelled particles, flocking): `science-suite:active-matter`, a driven, non-equilibrium mechanism distinct from the quenched-disorder mechanisms here.

See also: [parameter-identifiability](../parameter-identifiability/SKILL.md) (profile likelihood and Fisher information: whether the data determine the parameters); [interacting-hysteron-simulation](../interacting-hysteron-simulation/SKILL.md) (interacting-hysteron ensembles, return-point-memory tests and state-transition graphs).
