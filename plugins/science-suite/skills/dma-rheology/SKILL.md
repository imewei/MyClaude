---
name: dma-rheology
disable-model-invocation: true
description: Dynamic Mechanical Analysis (DMA) and rheology — storage/loss modulus, tan delta, oscillatory shear (SAOS, MAOS, LAOS), Lissajous curves, Fourier-transform rheology and higher harmonics, intra-cycle elastic/viscous measures, amplitude sweeps, and shear/extensional flow curves. Use when interpreting DMA or rheometer output, finding the linear viscoelastic limit, reading nonlinear oscillatory data of associative networks, vitrimers or filled polymers, or judging whether a sample is aging. Spectrum fitting goes to constitutive-equations; master curves to harmonic-response-superposition.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# DMA & Rheology

Interpreting dynamic mechanical and rheological measurements.

## Expert Agent

- **`continuum-mechanics-engineer`** — DMA/rheology data interpretation and constitutive parameterization.

## Dynamic Mechanical Analysis (DMA)

- **Storage modulus (E' or G')**: in-phase (elastic) component of the response to oscillatory strain — energy stored and recovered per cycle.
- **Loss modulus (E'' or G'')**: out-of-phase (viscous) component — energy dissipated as heat per cycle.
- **tan δ = E''/E'**: loss tangent (loss factor; a modal damping ratio needs a model-dependent conversion); peaks at transitions (e.g. glass transition temperature Tg in a temperature sweep).
- **Complex modulus**: E* = E' + iE'', |E*| = √(E'² + E''²).

## Rheology

- **Oscillatory (small-amplitude) shear**: apply sinusoidal strain, measure stress response — determines G'(ω), G''(ω) within the linear viscoelastic (LVE) regime.
- **Amplitude sweep**: increase strain amplitude at fixed frequency to find the LVE limit (where G'/G'' become strain-dependent — data outside this regime isn't usable for linear constitutive fitting).
- **Flow curves (steady shear)**: shear stress or viscosity vs. shear rate — captures shear-thinning/thickening, yield stress.
- **Extensional rheology**: distinct from shear — relevant for fiber spinning, film blowing, and any process with a strong extensional-flow component. Requires different instrumentation (CaBER for capillary breakup, FiSER for filament stretching) since shear rheometers cannot impose pure extensional flow.

## Nonlinear Oscillatory Rheology (SAOS, MAOS, LAOS)

Strain-controlled, γ(t) = γ₀ sin ωt, steady periodic state. Under the symmetry σ(−γ, −γ̇) = −σ(γ, γ̇) the stress holds only odd harmonics:

```text
σ(t) = γ₀ Σ_{n odd} [ G'ₙ sin(nωt) + G''ₙ cos(nωt) ]
```

| Regime | Signature | Use |
|--------|-----------|-----|
| SAOS | One harmonic; σ-γ Lissajous is an ellipse; G'₁, G''₁ independent of γ₀ | The only data for spectra, TTS, Prony fits |
| MAOS | I₃/I₁ ∝ γ₀² (I₅/I₁ ∝ γ₀⁴); G'₁ shifts ∝ γ₀² | Lowest-order nonlinearity: one or two numbers per ω (sign and size of 3rd harmonic), easy to compare with a model |
| LAOS | Harmonics n ≥ 5, distorted Lissajous curves | Intra-cycle shape; describe with Chebyshev measures, fit with a model |

`Iₙ/I₁` (FT rheology) is the amplitude ratio of the nth harmonic of the stress to the fundamental; the log-log slope of I₃/I₁ against γ₀ (2 in MAOS) identifies the regime. Dissipation per cycle is `E_d = π γ₀² G''₁`: higher harmonics carry no net dissipation.

**Intra-cycle measures** (Chebyshev decomposition, σ = σ'(γ) + σ''(γ̇), σ' the part even in γ̇, σ'' the part even in γ):

- `G'_M = Σ n G'ₙ` (tangent modulus at γ = 0); `G'_L = Σ (−1)^((n−1)/2) G'ₙ` (secant modulus at γ = ±γ₀).
- `η'_M = (1/ω) Σ (−1)^((n−1)/2) n G''ₙ` (at γ̇ = 0); `η'_L = (1/ω) Σ G''ₙ` (at γ̇ = ±γ̇₀).
- `S = (G'_L − G'_M)/G'_L`: S > 0 intra-cycle strain stiffening, S < 0 softening. `T = (η'_L − η'_M)/η'_L`: T > 0 intra-cycle thickening, T < 0 thinning. In the LVE limit S = T = 0.

What these do and do not tell you:
- They describe the waveform: where linearity breaks and with which sign. Intra-cycle (S, T) and inter-cycle behavior (G'₁ against γ₀) are different things; a sample can show G'₁ falling while S > 0.
- They do not identify a mechanism. A transient network with strain-dependent breakage, a yielding filler network and wall slip can share signs. Discriminate by fitting a model's predicted harmonics, not by naming the sign.
- σ' and σ'' are symmetry-defined parts of one waveform, not stored and dissipated energy. S and T depend on ω as well as γ₀; do not compare them across frequencies.
- They exist only for a periodic steady state. The start-up transient, where memory of the previous history sits, is discarded by this analysis.

Acquisition checks, derivations, a runnable decomposition and the model-fitting recipe: `references/laos-and-ft-rheology.md`. Minimum checks: integer number of cycles in the FFT; cycle-to-cycle stress repeatability; even harmonics at the noise floor (otherwise slip, edge failure, drift or non-stationarity); noise floor of Iₙ/I₁ measured on a Newtonian oil.

## Workflow: From Raw Data to Constitutive Model

1. Confirm the measurement is within the LVE regime (amplitude sweep first; ascending then descending, to expose hysteresis).
2. Run a frequency sweep to get G'(ω), G''(ω) across the accessible frequency range.
3. If a wider frequency range is needed, use `science-suite:harmonic-response-superposition` for time-temperature superposition to build a master curve, and read its limits first.
4. Fit a generalized Maxwell (Prony series) model via `science-suite:constitutive-equations`. The mode set is not unique; report spectrum functionals, not single mode times.
5. For nonlinear or history-dependent response (LAOS, thixotropy, softening), fit a model with a structure variable and compare its harmonics with the data.

## Reading History and Aging in Associative Networks and Filled Polymers

- Amplitude sweep up then down at fixed ω and wait time: a gap between the two G'₁(γ₀) curves means the amplitude rewrites the structure; it is a training protocol, not a measurement of a fixed material.
- After a large-amplitude step, run a small-amplitude time sweep (SAOS, fixed γ₀ in the LVE regime): the recovery of G'(t) and its dependence on the preceding γ₀ and waiting time is the memory readout. Drift of G' during a nominal LVE sweep means the sample is aging; LVE analysis then needs a waiting-time label.
- Filled and associative systems commonly show amplitude-dependent G'₁ (Payne-type, reversible with rest) and, separately, quasi-static softening on repeated loading (Mullins-type, mostly not recovered at rest). Keep them apart: `science-suite:constitutive-equations`.
- Aging and rejuvenation physics: `science-suite:glass-and-collective-dynamics`; encoding memory by protocol: `science-suite:physical-learning-systems`.

## Common Pitfalls

| Pitfall | Consequence | Fix |
|---------|-------------|-----|
| Fitting outside the LVE regime | Non-physical fit parameters | Always run an amplitude sweep first to confirm LVE limits |
| Confusing shear and extensional viscosity | Wrong process prediction (e.g. fiber spinning uses extensional, not shear) | Match the rheological measurement to the actual flow geometry of the application |
| Ignoring temperature dependence | Master curve construction fails | Try time-temperature superposition (WLF) rather than assuming a single curve holds across all temperatures; use it only if the shifted curves collapse (see the tests under "Limits of TTS" in `science-suite:harmonic-response-superposition`), otherwise flag the material as not thermorheologically simple |
| Using firmware G', G'' from a large-amplitude run as linear moduli | First-harmonic values, not LVE moduli; spectra and TTS built on them are wrong | Use only γ₀ inside the LVE limit for linear analysis |
| Reading Lissajous curves before the cycles repeat | Transient or aging distorts the loop; "nonlinearity" is partly drift | Compare successive cycles; discard until stationary or report the drift |
| Ignoring even harmonics | Slip, edge failure or offset passes as material response | Treat even harmonics above the noise floor as a failed measurement |
| Naming a mechanism from the sign of S or T | Different mechanisms share signs | Fit a model and compare harmonics |

## Further reading in this skill

- `references/laos-and-ft-rheology.md` — open when acquiring or analysing LAOS/MAOS data: definitions, Chebyshev conventions, a checked numpy decomposition, noise and artefact checks, protocols for reading history, model-fitting recipe.

## Delegation

For building master curves via time-temperature superposition, see `science-suite:harmonic-response-superposition`. For fitting a constitutive model to the extracted moduli, relaxation-spectrum inversion and history-dependent models, see `science-suite:constitutive-equations`. For bond-lifetime kinetics behind the moduli of associative networks, see `science-suite:transient-networks-and-can`.

See also: [relaxation-spectrum-inference](../relaxation-spectrum-inference/SKILL.md) (relaxation spectra, mode count and kinetic rates, and what to report).
