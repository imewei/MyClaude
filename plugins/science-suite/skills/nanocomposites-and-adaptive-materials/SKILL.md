---
name: nanocomposites-and-adaptive-materials
disable-model-invocation: true
description: Nanocomposite and adaptive-material modeling — effective-medium theory (Halpin-Tsai, Mori-Tanaka), percolation-aware property prediction, filler-network and bound-layer dynamics, history dependence (Payne and Mullins effects, thixotropy), self-healing and responsive composites, and in situ SAXS/WAXS/GISAXS signatures under strain. Use for modulus or conductivity versus filler fraction and aspect ratio, strain softening, or scattering during deformation. Matrix relaxation goes to transient-networks-and-can; XPCS or SAXS correlation analysis to correlation-experimental-data.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Nanocomposites & Adaptive Materials

Predicting effective properties of filler-reinforced and adaptive composite materials.

## Expert Agent

- **`continuum-mechanics-engineer`** — Effective-medium modeling and composite constitutive prediction.

## Effective-Medium Theories

| Method | Predicts | Best For |
|--------|----------|----------|
| Halpin-Tsai | Effective modulus from filler aspect ratio + volume fraction | Aligned or randomly-oriented short-fiber/platelet composites, low-to-moderate loading |
| Mori-Tanaka | Effective modulus via Eshelby inclusion theory, mean-field filler-filler interaction | Low-to-moderate loading with known inclusion shape; not a high-loading remedy (rigid spheres, incompressible matrix: `1 + 2.5φ/(1−φ)`, identical to Halpin-Tsai with `ζ = 3/2`) |

Halpin-Tsai: `P/P_m = (1 + ζηφ)/(1 − ηφ)`, `η = (P_f/P_m − 1)/(P_f/P_m + ζ)`, with `P` a modulus and `ζ` a shape parameter (about `2 l/d` for the longitudinal modulus of aligned fibres; in practice a fitted constant). Assumes good dispersion and adhesion.

Both are mean-field approximations — they assume filler is well-dispersed. Neither captures percolation-driven property jumps (see below); use them for modulus prediction below the percolation threshold, not across it.

## Percolation Threshold

Near a critical filler volume fraction (the percolation threshold `φc`), a filler cluster first spans the sample (other clusters can remain disconnected), causing a sharp (often orders-of-magnitude) jump in properties governed by connectivity — most dramatically electrical/thermal conductivity, but also a stiffness upturn beyond what Halpin-Tsai/Mori-Tanaka predict.

**Do not derive percolation theory (critical exponents, universality class, lattice vs. continuum percolation) here** — cross-reference `science-suite:statistical-physics-hub`'s percolation/collective-phenomena content (see `glass-and-collective-dynamics`) for that derivation. This skill's job is applying the percolation threshold as an input to composite property prediction, not deriving it from first principles.

## Filler Network & Bound Layer

- **Hydrodynamic baseline** (rigid spheres, perfect adhesion, below percolation): `G/G_m = 1 + 2.5φ + 14.1φ²` (Guth-Gold). Replace `φ` by `φ_eff = φ(1 + Δ/R)³` for bound-layer thickness `Δ` on particles of radius `R` (uniform shell, before shells overlap). Example: φ = 0.10, R = 10 nm, Δ = 2 nm gives φ_eff = 0.173 and `G/G_m` 1.39 → 1.85 (run in the reference).
- **Bound layer**: polymer near the surface with slowed segmental dynamics. Its thickness depends on the method (calorimetry, NMR, dielectric, rheology) and the definition; whether it is a glassy shell or a gradient is contested. Quote the method with every number.
- **Above `φc`** the filler network carries load. Modulus then depends on network connectivity and contact stiffness (bridged through the bound layer), which mean-field theories do not capture.

## History Dependence: Payne vs Mullins

| | Payne effect | Mullins effect |
|---|---|---|
| Observable | `G'` falls and `G''` peaks with oscillation amplitude | softer stress on reload below the previous maximum stretch |
| Stored memory | none stored; amplitude-dependent state that recovers on rest | the largest prior stretch `λ_m` (one-sided) |
| Recovery | reverses as amplitude is lowered and with rest; rate set by matrix mobility and T | partial and slow (heat, swelling) |
| Model | Kraus (phenomenological) | pseudo-elastic damage variable (Ogden-Roxburgh type) |
| Origin | contested: filler-network breakdown, bound-layer bridge yielding, matrix nonlinearity | contested: same candidates plus chain-filler detachment and scission |

Kraus: `G'(γ) = G'_∞ + (G'_0 − G'_∞)/(1 + (γ/γ_c)^{2m})`, `G''(γ) = G''_∞ + 2(G''_m − G''_∞)(γ/γ_c)^m/(1 + (γ/γ_c)^{2m})`, with `G''` peaking at `γ_c`. `m` and `γ_c` have no unique microscopic meaning, and `G'_∞` is poorly constrained unless the sweep reaches well above `γ_c`.

Protocol: precondition (3-5 cycles to the largest strain of interest) before dynamic tests; sweep amplitude up then down; log maximum strain and the full amplitude history. The Mullins effect is anisotropic: softening is largest along the earlier stretch direction. Memory framing: `science-suite:physical-learning-systems`.

## Self-Healing & Responsive Composites

Self-healing nanocomposites typically combine:
1. A transient-network matrix (see `science-suite:transient-networks-and-can`) providing the reversible bond-breaking/reforming mechanism.
2. Filler reinforcement (this skill's effective-medium methods) providing mechanical stiffness.

Model these as a composition: fit the matrix's transient-network behavior independently, then apply effective-medium theory using the matrix's (rate-dependent) modulus as the base-material modulus input — not as a single combined model from scratch.

| Adaptive mechanism | Trigger | Readout |
|---|---|---|
| Matrix bond exchange (healing) | heat, damage | modulus or strength recovery vs healing time; `τ_ex(T)` |
| Filler-network reformation (thixotropy) | pre-shear, large amplitude | `G'(t_rest)` after pre-shear; reversibility of amplitude sweeps |
| Interfacial adsorption/desorption | T, strain | slow modulus aging; bound-layer evolution (open) |

Thixotropy: an empirical form is `dλ/dt = (1 − λ)/τ_form − k_b |γ̇| λ` with `λ ∈ [0,1]` the intact-network fraction.

## In Situ Scattering Signatures

| Technique | Observable | Look for | Pitfall |
|---|---|---|---|
| SAXS | `I(q)`: Guinier, fractal `q^(−D_m)`, Porod `q⁻⁴`; invariant `∫q²I dq = 2π²Δρ²φ(1−φ)` (two phase, absolute units, orientation averaged) | structure vs strain; invariant changes flag voids or density change | needs absolute intensity and extrapolation in q; integrate over all orientations |
| SAXS affine test | uniaxial incompressible stretch λ: `q∥ → q∥/λ`, `q⊥ → q⊥ λ^(1/2)` for structure-factor features of rigid particles | departure = non-affine rearrangement or breakup | local strain exceeds macroscopic strain in the matrix |
| Load vs reload | same stretch, compare `S(q)` | equal: softening is not in filler arrangement; unequal: rearrangement (diagnostic logic, not an established result) | compare at equal stretch and time |
| WAXS | crystal peaks, strain-induced crystallisation in some rubbers | peak growth with strain | texture, beam damage |
| GISAXS | thin-film in-plane order, interfacial segregation | analyse with the distorted-wave Born approximation near critical angles | transmission Guinier/Porod formulas do not apply |
| XPCS | `g₂(q,t)` of filler or tracer motion: `τ ∝ q⁻²` diffusive, `q⁻¹` ballistic-like, compressed exponent | aging after pre-shear, healing | dose; low contrast |

## Workflow

1. Determine filler volume fraction, aspect ratio, and whether the system is below or near the percolation threshold.
2. Below threshold: apply Halpin-Tsai (fitted `ζ`) or Mori-Tanaka (known inclusion shape) for modulus prediction, with `φ_eff` if a bound layer is established.
3. Near/above threshold: flag the effective-medium prediction as unreliable and fit the connectivity-driven property to measured data (e.g., conductivity σ ∝ (φ − φc)^t above φc). `statistical-physics-hub` supplies threshold theory only, not a composite property model.
4. For adaptive/self-healing systems, decompose into transient-network matrix + filler reinforcement per the composition approach above.
5. For history effects, precondition, then separate Payne (amplitude sweeps, up and down) from Mullins (stretch to rising maxima); pair with in situ SAXS at equal stretch.

## Pitfalls

Conflating Payne and Mullins; measuring Payne before preconditioning; applying effective-medium theory across `φc`; quoting a bound-layer thickness without its method; comparing nominal `φ` with `φc` when `φ_eff` is relevant; polymer beam damage in repeated in situ exposures.

## Further reading in this skill

`references/filler-history-and-scattering.md` — run-tested Kraus fit with uncertainty, the bound-layer calculation, and a check of the SAXS invariant. Open before fitting an amplitude sweep or normalising scattering to absolute volume fraction.

## Delegation

For percolation-threshold statistical mechanics, delegate to `statistical-physicist` via `science-suite:statistical-physics-hub`. For the matrix's own transient-network rheology, see `science-suite:transient-networks-and-can`. For constitutive fits of Mullins-type damage and hyperelastic response, see `science-suite:constitutive-equations`. For detector images to `I(q)`, anisotropy and form/structure-factor fits, [saxs-waxs-reduction](../saxs-waxs-reduction/SKILL.md); for GISAXS fits, [gisaxs-dwba-fitting](../gisaxs-dwba-fitting/SKILL.md); for XPCS, `science-suite:correlation-experimental-data`. For matrix chemistry and grafted nanoparticles, [polymer-network-synthesis](../polymer-network-synthesis/SKILL.md).
