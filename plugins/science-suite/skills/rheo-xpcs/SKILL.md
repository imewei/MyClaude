---
name: rheo-xpcs
disable-model-invocation: true
description: "Workflow for X-ray photon correlation spectroscopy of a sample under shear or flow (rheo-XPCS, flow-XPCS): which q directions are blind to advection, the beam-profile decorrelation envelope that multiplies the Brownian factor in g2, telling advective from diffusive decay, banding and slip, steady versus oscillatory (stroboscopic) shear, start-up, cessation and step-strain two-time maps, cell, dose and rheometer-detector clock synchronisation. Use for \"XPCS under shear\", \"flow-XPCS\", \"g2 decays faster with shear rate\", \"stroboscopic XPCS\". Static-sample g2 fits go to correlation-experimental-data; stress and bond-lifetime modelling to transient-networks-and-can."
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Rheo-XPCS

Intensity correlations of a sample that is sheared or flowing during the exposure. Flow adds a deterministic phase q·u·τ to every scatterer; the beam profile across the velocity gradient turns it into a decorrelation envelope that multiplies the sample's own relaxation. This skill decides which q directions see the flow, what the envelope is, how to separate advective from intrinsic decay, and how to run and synchronise steady, oscillatory and transient protocols.

## Expert Agent

- **`statistical-physicist`** — correlation functions and fluctuation analysis under flow.
- **`continuum-mechanics-engineer`** — stress response, banding and slip, protocol design.

## Scope Boundary

Covered: g₂ and two-time maps while shear or flow is applied. A sample at rest (β, α, Γ(q), non-ergodic fits): [xpcs-analysis](../correlation-experimental-data/references/xpcs-analysis.md); stimulus-resolved series: [insitu-series](../correlation-experimental-data/references/insitu-series.md); Siegert relation and speckle statistics: [intensity-correlations](../correlation-math-foundations/references/intensity-correlations.md). Flow-induced anisotropy of I(q): [saxs-waxs-reduction](../saxs-waxs-reduction/SKILL.md). Γ(q) as network structure: [correlation-physical-systems](../correlation-physical-systems/SKILL.md); bond lifetimes and stress relaxation: [transient-networks-and-can](../transient-networks-and-can/SKILL.md); linear viscoelasticity and TTS: [harmonic-response-superposition](../harmonic-response-superposition/SKILL.md); memory write and read protocols: [physical-learning-systems](../physical-learning-systems/SKILL.md); whether fitted rates are determined: [parameter-identifiability](../parameter-identifiability/SKILL.md).

## Geometry: which q sees the flow

Axes: 1 flow x, 2 gradient y, 3 vorticity z; u = γ̇ y x̂. A scatterer at height y gains the phase q·u τ = q_x γ̇ y τ, so **only q_x sees affine flow**; q along y or z is blind. At small angle q ⟂ beam, so the beam direction fixes what q reaches:

| Beam along | q plane | Sensitive | Blind | Intensity profile across y |
|---|---|---|---|---|
| vorticity | flow-gradient (1-2) | q_x = q cos φ | q ∥ y | beam height (coherence-defining aperture) |
| gradient (through the gap) | flow-vorticity (1-3) | q ∥ x | q ∥ z | gap thickness: top-hat (at small angle the attenuation of the incident and scattered legs cancels), not Gaussian |
| flow (tangential) | gradient-vorticity (2-3) | none (q_x = −q²/2k, k = 2π/λ) | all | beam height; scatterers stay in the beam |

The rate goes as q|cos φ| (φ: azimuth of q from the flow direction). An azimuth error ψ from a blind direction leaks q_x = q sin ψ. Curved streamlines (Couette, cone-plate) change the flow direction along the beam path.

## The envelope (derived, checked)

Assumptions: uniform simple shear with affine motion; fully developed speckle (g₂ = 1 + β|g₁|²); single scattering, no refraction; independent scatterer positions; illumination intensity profile I_b(y) across the gradient, uniform along x over the lag (else transit). Then g₁ = Θ(q_xΔγ)·g₁,B with Θ(k) = ∫I_b e^{iky}dy and Δγ = γ(t₂) − γ(t₁): the envelope depends on the strain increment between the frames. For a Gaussian intensity profile of rms σ_y (field amplitude e^{−y²/4σ_y²}, FWHM = 2.355σ_y), steady shear:

    g₂ − 1 = β · exp(−2Dq²τ) · exp[−(q_x γ̇ σ_y τ)²]

In the repository form b + β exp[−2(Γτ)^α]: α = 2, Γ_s = q_x γ̇ σ_y/√2; equivalently τ_s = 1/(q_xγ̇σ_y). A beam centre at y_c adds only a phase (drops out of |Θ|²). Corrections: Brownian motion across streamlines adds exp[−(2/3)Dq_x²γ̇²τ³], and exp[−2Dq_xq_yγ̇τ²] when q_y ≠ 0 (either sign), negligible for qσ_y ≫ 1 (exact form, oscillatory echo factor: [envelope-derivation](references/envelope-derivation.md)); a beam centre moving at u_c = γ̇y_c adds the q-independent transit factor exp[−(u_cτ/2σ_x)²] for beam rms σ_x along the flow, the only flow decay left for q ∥ vorticity. Other profiles: a top-hat of width w (a beam through the gap) gives [sin(x)/x]² with x = q_xγ̇τw/2, with zeros and side lobes; a one-sided exponential of depth ℓ (grazing or reflection geometry) gives 1/(1+(q_xγ̇τℓ)²). Scale: q_x = 0.05 nm⁻¹, σ_y = 5 µm, γ̇ = 1 s⁻¹ give τ_s = 4 ms. At q ∥ flow advection controls the decay when γ̇σ_y > 2Dq.

```python
import numpy as np

def g2_shear(tau, beta, D, q, qx, gdot, sig_y, b=1.0):
    """Gaussian beam profile, steady shear; sig_y = rms of the INTENSITY profile; use dgamma/gdot for other histories."""
    return b + beta * np.exp(-2 * D * q**2 * tau - (qx * gdot * sig_y * tau) ** 2)
```

Fit this product with σ_y fixed from a calibration, not a stretched exponential; fit q ∥ and q ⟂ flow at the same |q| together so D and the advective rate are separable.

## Advective versus intrinsic decay

| Observable | Affine advection | Diffusion | Internal ballistic-like (empirical) |
|---|---|---|---|
| g₂ shape | Gaussian, exponent 2 (top-hat: [sin(x)/x]²; one-sided exponential: Lorentzian) | exponential | exponent 1.2-2 |
| Γ against q | linear in q_x | ∝ q² | ∝ q |
| azimuth | ∝ \|cos φ\|, zero for q ⟂ flow | isotropic | usually isotropic |
| shear rate | Γ_s ∝ γ̇; g₂ collapses against γ̇τ | independent | independent or weak |
| flow stopped | disappears | stays | stays |

## Banding, slip, non-uniform flow

For any steady flow, g₁ is the intensity-weighted characteristic function of the velocity distribution of the illuminated scatterers. Bands add as **fields**: g₂ − 1 = β|Σ f_b g₁,b|², with beating cross terms; a sum of g₂ curves holds only for separate pixels or exposures (for example pixels at different azimuth). Local rate γ̇_loc = √2 Γ_s/(q_xσ_y) with σ_y calibrated; compare with the applied V/h.

## Decision table: observed g₂ feature → likely cause → test

| Feature | Likely cause | Test |
|---|---|---|
| Gaussian decay, Γ ∝ q_xγ̇, absent for q ⟂ flow | affine advection through the profile | Γ against azimuth ∝ \|cos φ\|; collapse against γ̇τ; Γ_s/(q_xγ̇) equals the calibrated σ_y/√2 |
| Exponential, Γ ∝ q², same at all azimuths and γ̇ | diffusion unchanged by flow | repeat at two γ̇ and azimuths; rest reference |
| Compressed, Γ ∝ q, isotropic, unchanged by γ̇ | internal dynamics, not advection | azimuth scan; rest control ([xpcs-analysis](../correlation-experimental-data/references/xpcs-analysis.md)) |
| Decay at q ⟂ flow growing with γ̇ | q_x leak, transit, or non-affine motion | independent of q: transit (shift y_c); ∝ sin ψ: alignment; else non-affine |
| Rate below γ̇_app·σ_cal | wall slip or beam in a slow band | scan beam across the gap; vary h at fixed γ̇ |
| Rate above it | fast band, or σ_y larger than calibrated | beam scan; recalibrate |
| Shoulder or two decays | banding, or a wide azimuth sector | narrow the sector; two-rate g₁ mixture |
| Oscillations or revivals | static field beating at q_x u_c; top-hat zeros; stroboscopic revivals at τ = nT | move y_c (period changes); change aperture; compare with ω |
| β at the first lag falls with γ̇ | decorrelation inside one exposure | x = T_e/τ_s ≳ 0.3; shorten T_e |
| g₂(nT) decays at fixed phase | irreversible rearrangement, or Brownian | amplitude sweep; Brownian prediction from rest |
| Decay continues after cessation | non-affine relaxation | compare with stress relaxation G(t) |
| β or baseline drifts at constant γ̇ | aging, thixotropy, damage | dose series; stationarity map |

## Protocol

1. Fix geometry: beam direction, q-plane, flow azimuth in detector coordinates, sector ROIs for q ∥ and q ⟂ flow.
2. Calibrate σ_y and the profile shape on a reference with known flow; measure a rest reference.
3. Log measured strain, stress, temperature and a clock offset at start and end; assign strains to frames by that log.
4. Run steady, start-up, cessation, step or oscillatory protocols with two-time maps; compute A = exp[−(q_xσ_yΔγ)²] and divide it out, or use q ⟂ flow.
5. Cross-check local rate, stress response and dose; repeat one stage.

Pitfalls: reading a compressed decay (exponent near 2, Γ ∝ q) as internal ballistic motion when it is advection; a stretched exponential on a product; nominal rather than measured strain and time; averaging a transient as stationary; taking σ_y from the nominal beam size; summing g₂ for bands; dose per spot instead of per fluid element.

## Runnable check

`python3 scripts/rheo_xpcs_check.py` (numpy only, seeded, about 25 s): point scatterers advected by a shear with Brownian steps and a field profile across y, 2000 independent speckle pixels, g₂ along the flow, gradient and vorticity. Asserts the blind directions (identity at q_x = 0, and a decay that follows q_x alone for oblique q), the Gaussian, top-hat (including its side lobe) and exponential envelopes, β near 1, the transit factor (a factor-2 error fails), the stroboscopic echo, the exact sheared-Brownian exponent (Monte Carlo) and the exposure factor (against a simulated Gaussian field), with negative controls that fail on a wrong envelope.

## Delegation

Estimator code: [xpcs-correlators](../correlation-computational-methods/references/xpcs-correlators.md); fit covariance: [relaxation-fits](../jax-optimization-pro/references/relaxation-fits.md). Aging, yielding, jamming kinetics: [glass-and-collective-dynamics](../glass-and-collective-dynamics/SKILL.md). Rheology and DMA practice: [dma-rheology](../dma-rheology/SKILL.md). Hysteron models of cyclic irreversibility: [interacting-hysteron-simulation](../interacting-hysteron-simulation/SKILL.md). Spectrum from stress relaxation: [relaxation-spectrum-inference](../relaxation-spectrum-inference/SKILL.md). Posterior sampling: `science-suite:bayesian-inference`.

## Further reading in this skill

- `references/envelope-derivation.md` — derivation, profiles, conventions, exact sheared-Brownian exponent, transit, exposure, banding as a field mixture, beating, what the script printed. Open before using or reviewing a formula.
- `references/protocols-and-environment.md` — two-time model, start-up, cessation, step and oscillatory protocols, clock synchronisation, cell, dose, σ_y calibration, stress cross-checks, reporting checklist. Open before an experiment or when reducing one.
- `scripts/rheo_xpcs_check.py` — the self-check above.
