---
name: constitutive-equations
disable-model-invocation: true
description: Constitutive modeling — linear elasticity, hyperelasticity (Neo-Hookean, Mooney-Rivlin, Ogden), viscoelasticity (Maxwell, Kelvin-Voigt, Prony series), relaxation-spectrum inversion, Kohlrausch, Havriliak-Negami and fractional forms, and history-dependent models (thixotropy structure kinetics, Mullins-type softening, bond lifetime to modulus). Use when selecting or fitting a stress-strain or relaxation law, getting honest uncertainty on relaxation times (NLSQ, NumPyro), or modeling memory in associative networks. Master curves go to harmonic-response-superposition; LAOS data to dma-rheology.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Constitutive Equations

Selecting and fitting stress-strain relations for continuum materials.

## Expert Agent

- **`continuum-mechanics-engineer`** — Constitutive model selection and parameter fitting.

## Model Catalog

| Model | Form | Regime | Use Case |
|-------|------|--------|----------|
| Linear elastic | σ = Cε | Small strain (< ~5%) | Metals, stiff isotropic solids |
| Neo-Hookean | W = C₁(I₁ - 3) | Large strain | Rubber elasticity, simplest hyperelastic model |
| Mooney-Rivlin | W = C₁(I₁-3) + C₂(I₂-3) | Large strain | Rubber, better fit at moderate strain than Neo-Hookean |
| Ogden | W = Σ (μᵢ/αᵢ)(λ₁^αᵢ + λ₂^αᵢ + λ₃^αᵢ - 3) | Large strain | Most flexible hyperelastic fit, more parameters to calibrate |
| Maxwell | dσ/dt + σ/τ = E dε/dt | Linear viscoelastic | Single-relaxation-time fluid-like response |
| Kelvin-Voigt | σ = Eε + η dε/dt | Linear viscoelastic | Single-relaxation-time solid-like (creep) response |
| Generalized Maxwell (Prony series) | G(t) = G_∞ + Σᵢ Gᵢ exp(-t/τᵢ) | Linear viscoelastic | Multi-relaxation-time solids — the standard fit target for DMA data |
| Structure kinetics (thixotropy) | dλ/dt = a(1−λ) − b γ̇ λ | Nonlinear, history-dependent | Rebuild and breakdown under shear or rest |
| Pseudo-elastic (Mullins) | S = η(W₀, W_max) ∂W₀/∂E | Large strain, history-dependent | Softening of filled elastomers after a maximum strain |

The hyperelastic energies above (Neo-Hookean, Mooney-Rivlin, Ogden) assume incompressibility (J = 1); for compressible fits evaluate the shape term on volume-normalized (isochoric) stretches or invariants and add U(J) separately.

## Fitting Workflow (Prony Series to DMA Data)

1. Convert time-domain relaxation modulus or frequency-domain storage/loss modulus (from `science-suite:dma-rheology`) to the target quantity.
2. Choose the number of Prony terms (start with 3-5; more terms fit better but risk overfitting — check residuals, not just R²). Prefer a fixed log-spaced τ grid (2-3 per decade, linear non-negative fit) over free τᵢ; see the next section.
3. Fit `Gᵢ`, `τᵢ` (and `G_∞`, or fix it to the measured equilibrium modulus) via nonlinear least squares with `Gᵢ ≥ 0`, `G_∞ ≥ 0`, `τᵢ > 0` (delegate large-scale fits to `jax-pro`'s NLSQ domain; API in `science-suite:nlsq-core-mastery`). Fit G' and G'' together, in relative (log) residuals, because moduli span decades.
4. Validate: reconstructed G'(ω)/G''(ω) should match the measured data across the full frequency range, not just where fit weight was concentrated.
5. Report functionals with intervals, not individual `τᵢ` (below).

## Spectrum Inversion Is Ill-Posed

```
G(t)  = G_e + ∫ H(τ) e^(−t/τ) d ln τ              H ≥ 0 relaxation spectrum (G_e = 0 for a liquid)
G'(ω) = G_e + ∫ H ω²τ²/(1+ω²τ²) d ln τ,   G''(ω) = ∫ H ωτ/(1+ω²τ²) d ln τ,   η₀ = ∫ H τ d ln τ
```

A Prony series is `H = Σ gᵢ δ(ln τ − ln τᵢ)`. G' and G'' are smooth transforms of H, so percent-level noise removes all but coarse features (checked in `references/spectrum-inversion-and-uncertainty.md`):

- Free-τ mode sets are not unique: two five-mode fits with different mode times reached rms 0.0245 and 0.0249 against 3 % noise; one put a mode at τ ~ 10⁹ s as a plateau.
- Data fix H only for τ between about `1/ω_max` and `1/ω_min`; outside it H and any G(t) extrapolation come from the grid and penalty. Well determined: η₀, G(t) in the window, loss-peak position. Poorly determined: single `τᵢ`, `J_e⁰ = ∫ H τ² d ln τ/η₀²` (slow tail).
- Method: fixed log grid, `g ≥ 0` (convex non-negative least squares), second-difference smoothing, penalty from the discrepancy principle (rms ≈ noise), L-curve or marginal likelihood. Negative `g` signals overfitting or instrument inertia. The retardation spectrum has the same problem.

## Which Relaxation Form, and When

| Data feature | Form | Justified when | Not justified when |
|--------------|------|----------------|--------------------|
| Debye-like peak; terminal G' ∝ ω², G'' ∝ ω | Maxwell | One narrow process | Any broadening |
| Separated processes (Rouse + terminal) | Few-mode Prony or regularised spectrum | Processes decades apart; FE input | Reading each τᵢ as a lifetime |
| One broad, smooth, monotone decay | Kohlrausch `G₀ exp[−(t/τ_K)^β]`, `⟨τ⟩ = (τ_K/β)Γ(1/β)` | A few decades of dispersive relaxation | Plateau plus terminal flow; β > 1 |
| Broad asymmetric loss peak, frequency domain | Havriliak–Negami `J* = J_g + (J_e − J_g)/[1+(iωτ)^α]^γ` | Smooth interpolation of J* | α, γ read as molecular quantities; modulus/compliance mixed |
| Power law over ≥ 2 decades, constant tan δ | Springpot `G* = c(iω)^α`; springpot and spring in series, `G(t) = E E_α(−(t/τ)^α)` | Critical gel, soft glassy rheology | Exponential terminal regime; several peaks |

Each row parametrises H and is not a mechanism; none is more true than a regularised spectrum. Exponent conventions differ between papers [verify against your source]. Details: `references/empirical-relaxation-forms.md`.

## Honest Uncertainty on Relaxation Times

1. Parametrise `log τ`, `log g`; weight residuals relatively.
2. NLSQ covariance `s²(JᵀJ)⁻¹` holds only for an identifiable fit; singular values of J spread over many decades, τ leaving the data window, or merging modes mean it understates the uncertainty. Use a profile likelihood or bootstrap.
3. Bootstrap residuals or repeats on a fixed grid; report intervals on functionals (η₀, ⟨τ⟩, G(t), loss peak). It covers noise only: repeat with other grids, penalties and forms and report the spread.
4. Bayesian (NumPyro, ArviZ): a random-walk prior on `log g` on a fixed grid gives a posterior band on H(τ) that widens outside the data window, the honest answer. Order free τ (cumulative positive increments) against label switching. Report R-hat, ESS, BFMI, divergences; choose the mode count by predictive score.
5. Kohlrausch: τ_K and β are correlated; report ⟨τ⟩. Across temperature, propagate each interval into the Arrhenius or WLF fit.

## History-Dependent Models

- **Structure kinetics (thixotropy):** `dλ/dt = a(1−λ) − k_d λ`, `k_d = k₀ + b|γ̇|`; `λ_eq = a/(a + k_d)`, relaxation rate `a + k_d`. This is the mean-field bound-fraction balance of an associative network; `σ = η(λ)γ̇` plus `G(λ)` is a closure to test, and a structural measurement can turn λ into data. Test: after a rate step-down a linear viscoelastic stress decays monotonically from above; a structure variable can send it below the new steady value first.
- **Mullins-type softening:** reloading stress is below the virgin curve until the previous maximum strain (or strain energy) is exceeded; pseudo-elastic form `S = η ∂W₀/∂E`, with η(W₀, W_max) = 1 on the virgin path and falling as W₀ drops below its history maximum W_max. Distinct from Payne-type amplitude dependence (dynamic, recovers at rest); in reversible networks the recovery time is a bond-reformation time.
- **Structure variable in a transient network:** `σ = G(A − I)`, `G = ν k_B T`, upper-convected relaxation; add `ν(t)` kinetics and force-dependent `1/τ` for shear thinning, overshoot and LAOS harmonics. The closure is open: fit start-up and harmonics jointly.

Equations, a checked step-down simulation and memory-readout protocols: `references/history-dependent-models.md`.

## Bond Lifetime to Relaxation Time to Modulus

Affine strands (active-strand density ν), one lifetime, breakage rate `k_off`: `G(t) = G₀e^(−t/τ)`, `G₀ = ν k_B T`, `τ = 1/k_off`, `η₀ = G₀τ`; several bond types give `H(τ) = k_B T ×` (active-strand density per ln τ at lifetime τ); Arrhenius `k_off` gives Arrhenius `a_T`. Heuristics, not laws: τ_relax exceeds the bond lifetime when a broken sticker rebinds nearby; the sticky-Rouse terminal time grows with sticker lifetime and a power of stickers per chain [verify exponent and regime]; vitrimer τ follows the exchange rate times a model-dependent prefactor. Kinetics: `science-suite:transient-networks-and-can`.

## Selecting a Hyperelastic Model

- **Neo-Hookean**: default starting point — 1 parameter, correct at small strain, reasonable up to moderate strain.
- **Mooney-Rivlin**: use when Neo-Hookean under/overshoots at moderate strain — 2 parameters give one more degree of freedom.
- **Ogden**: use only when simpler models fail to capture the strain-stiffening or softening behavior across the full strain range — more parameters need more data to constrain without overfitting.

## Further reading in this skill

- `references/spectrum-inversion-and-uncertainty.md` — fitting a Prony or spectrum model, choosing the regularisation, intervals on τ and functionals (checked example, NumPyro stub).
- `references/empirical-relaxation-forms.md` — Kohlrausch, Havriliak–Negami, fractional forms, gel-point test.
- `references/history-dependent-models.md` — thixotropy, Mullins softening, structure-variable networks, bond lifetime to modulus, memory-readout protocols.

## Delegation

For fitting against experimental DMA/rheology data, see `science-suite:dma-rheology` for how to read the raw data first (including LAOS). For multi-temperature data and the limits of shifting, see `science-suite:harmonic-response-superposition`. For plugging the fitted law into a finite element simulation, see `science-suite:fem-fea`. For aging, see `science-suite:glass-and-collective-dynamics`; for memory written by protocols, `science-suite:physical-learning-systems`. For Bayesian workflow, see `science-suite:numpyro-core-mastery` (Python) or `science-suite:mcmc-diagnostics` (Turing.jl).
