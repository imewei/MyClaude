---
name: dielectric-spectroscopy
disable-model-invocation: true
description: "Broadband dielectric spectroscopy (BDS) of polymers, dynamic networks and nanocomposites: segmental and secondary relaxations, chain normal mode, interfacial polarization, ionic conductivity and electrode polarization, Havriliak-Negami fitting, comparison with rheology and XPCS. Use for \"dielectric spectroscopy\", \"BDS\", \"permittivity\", \"loss peak\", \"VFT\", \"Maxwell-Wagner-Sillars\", or separating bond exchange from segmental dynamics."
---

# Broadband Dielectric Spectroscopy

## Expert Agent

- **`statistical-physicist`** — dipole correlation functions and linear response.
- **`continuum-mechanics-engineer`** — comparison with mechanical spectra.

## Scope Boundary

Covered: dipole and charge dynamics versus frequency and temperature. Mechanical spectra: [dma-rheology](../dma-rheology/SKILL.md). Spectrum inversion: [relaxation-spectrum-inference](../relaxation-spectrum-inference/SKILL.md).

## Processes to assign

| Process | Temperature law | Signature |
|---|---|---|
| α (segmental) | VFT: τ = τ₀ exp[B/(T − T₀)] | follows T_g |
| β, γ (local) | Arrhenius | present below T_g |
| Normal mode (dipole component along the chain, e.g. cis-polyisoprene) | follows chain dynamics | depends on molar mass |
| Maxwell-Wagner-Sillars | set by permittivity and conductivity contrast | appears with filler or phase separation |
| Sticker-related (α*) | τ_α* ≈ τ_α(T) exp(E_a/RT): often VFT times Arrhenius, not plain Arrhenius | grows with associating-group content |
| Conductivity, electrode polarization | low frequency | ε″ ∝ 1/ω; large rise in ε′ |

Assign by composition, molar-mass and temperature series, not by peak position alone.

## Analysis

- Fit ε*(ω) = ε_∞ + Σ Δε_k/[1 + (iωτ_k)^α_k]^β_k − iσ/(ε₀ω), real and imaginary parts together, with 0 < α ≤ 1 and 0 < αβ ≤ 1.
- Report the loss-peak time 1/ω_max, not τ_HN; they differ when β ≠ 1:
  ω_max = τ_HN⁻¹ [sin(απ/(2+2β))]^(1/α) [sin(αβπ/(2+2β))]^(−1/α).
- When conduction hides a peak, use ε″_der = −(π/2) ∂ε′/∂ln ω (Wübbenhorst and van Turnhout, 2002). It sharpens peaks: fit the derivative of the model, not the model itself.
- The electric modulus M* = 1/ε* helps read conduction; a peak in M″ is not a dipole relaxation by itself.
- Check Kramers-Kronig consistency; drift during a sweep (reaction, crystallization, drying) breaks it.

`uv run python scripts/hn_check.py` (numpy) checks the peak formula and the derivative method.

## Linking to network dynamics

- Exchange is visible only if it reorients or changes a dipole. A silent spectrum does not mean no exchange.
- Dielectric and mechanical times weight different correlation functions (total dipole moment, self plus cross terms, versus stress) and need not coincide; compare activation energies and temperature trends, not one number.
- Dried, dated samples: water and residual catalyst dominate conductivity.
- Fillers: separate interfacial polarization from a true new polymer relaxation by varying filler fraction.

## Measurement

Parallel-plate film capacitor with known area and spacer thickness, C₀ = ε₀A/d; vacuum or dry N₂; repeat the first temperature at the end. For aging or history studies, fix thermal history and log waiting time: the α peak moves with structural recovery ([glass-and-collective-dynamics](../glass-and-collective-dynamics/SKILL.md)).

## Not yet checked against primary text [verify]

The secondary, normal-mode and interfacial rows, and the derivative expression against the 2002 original.

## Delegation

Fitting: [jax-optimization-pro](../jax-optimization-pro/SKILL.md), uncertainty [bayesian-inference](../bayesian-inference/SKILL.md). Bond kinetics: [transient-networks-and-can](../transient-networks-and-can/SKILL.md). Composite interfaces: [nanocomposites-and-adaptive-materials](../nanocomposites-and-adaptive-materials/SKILL.md).
