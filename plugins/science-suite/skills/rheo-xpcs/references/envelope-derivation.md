# Rheo-XPCS envelope: derivation, profiles, corrections

Derivations behind the formulas in [SKILL.md](../SKILL.md). Siegert relation, speckle statistics and the static-field formulas: [intensity-correlations](../../correlation-math-foundations/references/intensity-correlations.md). Fit conventions (β, Γ, α): [xpcs-analysis](../../correlation-experimental-data/references/xpcs-analysis.md).

Labels: **established** (textbook), **derived, checked** (derived here and reproduced by `scripts/rheo_xpcs_check.py`; the numbers quoted come from its output), **derived** (follows from a cited relation, not simulated), **heuristic**, **[verify]**.

## Contents
- Setup and assumptions
- Derivation of the envelope
- Profiles across the gradient direction
- Conventions: σ_y, FWHM, Γ
- Brownian factor under shear: product form and exact form
- Transit through the beam
- Finite exposure
- Velocity distributions: banding, slip, g₁ versus g₂ mixtures
- Static fields: beating at q_x u_c
- What the script checks
- Not established

## Setup and assumptions

Axes: x flow, y velocity gradient, z vorticity. Simple shear, strain history γ(t): scatterer j at height y_j moves x_j(t) = x_j(0) + [γ(t) − γ(0)] y_j (affine). Lag between frames: t₁ → t₂, Δγ = γ(t₂) − γ(t₁), τ = t₂ − t₁.

- A1 Uniform simple shear and affine motion of the scatterers (plus an independent Brownian or internal displacement δr_j).
- A2 Scatterer positions uncorrelated (dilute, or q away from structure-factor features). For interacting systems see the heuristic below.
- A3 Fully developed speckle: Gaussian field, so g₂ = 1 + β|g₁|² (established).
- A4 Single scattering, no refraction, kinematic phases only.
- A5 The scattered amplitude of scatterer j is proportional to the incident field amplitude A(y_j), times any attenuation of the scattered beam, which multiplies the profile; the effective intensity profile I_b(y) = |A|² across the gradient direction is normalized, ∫I_b dy = 1, and independent of x over the lag (otherwise see transit).
- A6 Frame exposure short against the decay (see finite exposure).

## Derivation of the envelope

E_q(t) = Σ_j A(y_j) exp[i q·r_j(t)], q·r_j(t₂) − q·r_j(t₁) = q_x Δγ y_j + q·δr_j. Cross terms j ≠ k average to zero (A2), so

    ⟨E*(t₁)E(t₂)⟩ = Σ_j I_b(y_j) exp(i q_x Δγ y_j) ⟨exp(i q·δr_j)⟩

For a uniform density of scatterers in y this is

    g₁ = Θ(q_x Δγ) · g₁,B,   Θ(k) = ∫ I_b(y) e^{iky} dy,   g₂ − 1 = β |Θ(q_x Δγ)|² |g₁,B|²

The advective factor is the characteristic function of the intensity profile, the Fourier transform of I_b at k = q_x Δγ (derived, checked). It depends on the two frames only through Δγ: steady shear gives Δγ = γ̇τ; any other history (start-up, cessation, step, oscillation) gives the strain increment between the two frames. A beam centred at y_c contributes only a phase e^{i k y_c} to Θ, which drops out of |Θ|² (for the beam centre moving with u_c = γ̇ y_c see transit). Only q_x enters, so q along y or z gives Θ = 1.

Interacting scatterers [heuristic, not simulated]: cross terms j ≠ k carry the phase q_x Δγ y_j with y_j ≈ y_k inside the correlation length ℓ_c, so the product form g₁ = Θ · F(q,τ)/S(q) holds when ℓ_c ≪ σ_y (error of order q_x Δγ ℓ_c, small inside the decay window q_x Δγ σ_y ≈ 1).

## Profiles across the gradient direction

| Intensity profile I_b(y) | Θ(k) | g₂ envelope, squared modulus of Θ | Note |
|---|---|---|---|
| Gaussian, rms σ_y | e^{iky_c} e^{−k²σ_y²/2} | exp(−k²σ_y²) | compressed, exponent 2 |
| Top-hat, width w (beam through a gap, or a slit) | e^{iky_c} sin(kw/2)/(kw/2) | [sin(kw/2)/(kw/2)]² | zeros at k = 2πn/w, side lobes up to 4.7%; small k: exp(−k²w²/12), rms σ_y = w/√12 |
| One-sided exponential, e^{−y/ℓ} for y ≥ 0 (grazing incidence or reflection: both legs attenuate and the profile is still exponential, with 1/ℓ = μ(1/sin α_i + 1/sin α_f), μ the linear attenuation coefficient and α_i, α_f the incidence and exit angles to the surface) | 1/(1 − ikℓ) | 1/(1 + k²ℓ²) | Lorentzian, tail ∝ τ⁻², no single exponent |

All three reproduce the simulation (D = 0; maximum deviations 0.012 Gaussian, 0.014 top-hat, 0.035 exponential in r(τ), tolerance 0.06). For a beam through a gap the attenuation of the incident leg to depth y and of the scattered leg back out multiply to exp[−μh/cos β] · exp[−μy(1/cos α − 1/cos β)], with α and β the angles of the incident and scattered beams to the slab normal. At normal incidence the y-dependent factor is second order in the scattering angle 2θ, exp[2μyθ²], so the profile is a top-hat of width h whenever μhθ² ≪ 1, which holds for small-angle scattering however absorbing the sample; for a tilted slab it is first order in θ and weights the depth exponentially with 1/ℓ = μ|1/cos α − 1/cos β|, as in the last row (in reflection both legs lengthen with depth, so their attenuations add in the exponent and the profile stays exponential, as in the table). A real coherent beam is none of these exactly (aperture diffraction, tails): fit the shape and width on a reference with known flow, do not take σ_y from the nominal beam size.

## Conventions: σ_y, FWHM, Γ

σ_y is the rms of the **intensity** profile; the field amplitude is exp(−y²/4σ_y²). FWHM = 2√(2 ln 2) σ_y = 2.355 σ_y; the 1/e² intensity half-width is w₀ = 2σ_y. In terms of FWHM the exponent is (q_x γ̇ τ · FWHM)²/(8 ln 2).

In the repository's form g₂ = b + β exp[−2(Γτ)^α] the advective factor alone has α = 2 and Γ_s = q_x γ̇ σ_y/√2; in the common form g₂ = 1 + β exp[−(τ/τ_s)²] it is τ_s = 1/(q_x γ̇ σ_y). Illustrative scale: q_x = 0.05 nm⁻¹, σ_y = 5 µm, γ̇ = 1 s⁻¹ give q_x σ_y = 250 and τ_s = 4 ms, so a micrometre beam makes advection dominate unless q_x is small.

When it dominates (q along the flow): the advective exponent (qγ̇σ_yτ)² equals the Brownian exponent 2Dq²τ at τ_× = 2D/(γ̇σ_y)², independent of q. The decay finishes near τ_d = 1/(2Dq²), so advection controls it when τ_d > τ_×, that is γ̇σ_y > 2Dq.

## Brownian factor under shear: product form and exact form

The advective factor multiplies the Brownian one only to leading order. Free Brownian motion (diffusivity D, no hydrodynamic interactions, no confinement) across streamlines shears itself: with δy = B_y(τ) and, by parts, δx = B_x(τ) + ∫₀^τ γ̇(s)B_y(s) ds = B_x(τ) + ∫₀^τ [γ(τ) − γ(s)] dB_y(s), the displacement is Gaussian and

    g₁,B = exp{ −D [ (q_x² + q_z²) τ + ∫₀^τ (q_y + q_x [γ(τ) − γ(s)])² ds ] }

(derived, checked by Monte Carlo of the discrete walk). Steady shear: g1 exponent D[q²τ + q_x q_y γ̇ τ² + q_x² γ̇² τ³/3], so g2 carries 2D[q²τ + q_x q_y γ̇ τ² + q_x² γ̇² τ³/3], that is the extra factors exp[−2Dq_x q_y γ̇ τ²] (either sign) and exp[−(2/3)Dq_x² γ̇² τ³]. One full oscillation cycle, γ = γ₀ sin(ωs + φ₀), τ = 2π/ω, q_y = 0: D[q²τ + q_x² γ₀² τ (½ + sin²φ₀)], so the stroboscopic Brownian rate is raised by the factor 1 + (q_x/q)² γ₀² (½ + sin²φ₀).

Monte Carlo (q = (1.5, 0.8, 0), D = 0.1, γ̇ = 1, τ = 1): g₁,B = 0.615 against 0.616 from the formula and 0.749 for exp(−Dq²τ). Full cycle at γ₀ = 1, φ₀ = π/2, q = (1.5, 0, 0): 0.573 against 0.570 and 0.799.

Size of the τ³ term in steady shear along the flow (the cross term is first order in γ̇τ, q_x q_y γ̇ τ/q² of the Brownian exponent, so it matters for oblique q even when the τ³ term does not): against the advective exponent (2/3) D τ/σ_y², against the Brownian exponent (γ̇τ)²/3. Inside the decay window both are at most of order 1/(qσ_y)², negligible for XPCS (qσ_y ≫ 1). It matters for large-amplitude oscillation (γ₀ ≳ 1), where the full-cycle factor above is O(1). For a real sample the Brownian factor stands for the rest-state F(q,τ)/S(q) only if the relaxation is not changed by the flow (linear regime); under strong shear it is a hypothesis to test.

## Transit through the beam

If the beam is finite along the flow (rms σ_x of the intensity) and its centre sits where the velocity is u_c = γ̇ y_c, scatterers leave it. The amplitude overlap of two Gaussians displaced by Δ is exp[−Δ²/(8σ_x²)], so

    g₂ − 1 = β · exp[−(u_c τ)²/(4σ_x²)] · exp[−(q_x γ̇ σ_y τ)²] · (Brownian factor)

Transit time τ_t = 2σ_x/u_c. It is independent of q, so **it is the only flow decay left for q along the vorticity direction** and sets a floor on the relaxation times measurable under flow. Valid for qσ_x ≫ 1 and γ̇τσ_y ≪ σ_x (derived, checked: q₀σ_x = 2.4, y_c/σ_y = 8, γ̇τσ_y/σ_x up to 0.75 at the longest lag, so the validity condition is only marginal there; maximum deviation 0.012 along the flow and 0.037 along the vorticity, against 0.438 and 0.969 without the factor and 0.164 and 0.233 with 8σ_x² in place of 4σ_x²). The ratio of the two Gaussian rates is τ_s/τ_t = y_c/(2 q_x σ_x σ_y), so along the flow the shear envelope dominates unless the beam is far off the stagnant plane. Geometries where scatterers stay in the beam (path along the flow) have no transit. Rigid vibration of the cell acts like transit: a rigid displacement d shifts every phase equally (no change of |E|²) and decorrelates only through the beam profile.

## Finite exposure

A frame of length T with constant strain rate averages the speckle. For |g₁|² = exp[−(s/τ_s)²] the contrast is multiplied by β_T/β = √π erf(x)/x − (1 − e^{−x²})/x², x = T/τ_s, with limit 1 − x²/6 for small x (derived, checked on a simulated Gaussian field with g₁ = exp[−s²/(2τ_s²)]; at T = τ_s the factor is 0.862 in the simulation and in the formula, at T = 2τ_s 0.640 against 0.637, while the exponential-g₁ form 2(e^{−x} − 1 + x)/x² would give 0.568). With τ_s = 1/(q_x |γ̇| σ_y) and |γ̇| the instantaneous rate, x ≲ 0.3 keeps the loss below 1.5%. In oscillatory shear |γ̇| = γ₀ω|cos φ| is zero at the strain extrema, which is where exposure smearing is smallest.

## Velocity distributions: banding, slip, g₁ versus g₂ mixtures

For any steady flow field the advective factor is the intensity-weighted characteristic function of the velocity distribution P(u) of the illuminated scatterers, g₁ = ∫P(u) e^{i q_x u τ} du · g₁,B (derived). The linear profile gives Θ above. For bands b with intensity fractions f_b, g₁ = Σ f_b g₁,b and

    g₂ − 1 = β | Σ_b f_b g₁,b |²

(derived from Siegert for independent band fields, not simulated). The sum is over **fields**: it contains cross terms 2 f₁ f₂ Re(g₁,₁ g₁,₂*), which beat at q_x(u₁ − u₂) when the bands differ in velocity. A sum of g₂ curves is correct only for separate detector pixels or separate exposures, for instance averaging pixels at different azimuth, where each pixel has its own q_x. A band whose local rate is γ̇_b gives its own Γ_s,b; slip lowers the bulk rate below the applied V/h, and a beam in a slow band reads a lower rate than the applied one.

## Static fields: beating at q_x u_c

A flowing sample's field carries the phase e^{i q_x u_c τ}. With a static field present (window, cell wall, frozen part) the cross term 2 f(1 − f) Re g₁,d of [intensity-correlations](../../correlation-math-foundations/references/intensity-correlations.md) oscillates as cos(q_x u_c τ) times the envelope, so g₂ shows damped oscillations at angular frequency q_x u_c (derived, not simulated; this gives u_c at the beam centre with no free parameter). For a static field that is a random speckle the total field is still Gaussian, so g₂ − 1 = β|(1 − f) + f g₁,d|², which contains the same cross term when g₁,d is complex; the real-valued form quoted for that case in the neighbouring references holds only for real g₁,d.

## What the script checks

`python3 scripts/rheo_xpcs_check.py` (about 25 s, seeded): scatterers on a regular y grid with field amplitude from the profile, 2000 independent speckle pixels, r(τ) = (g₂ − 1)/(g₂(0) − 1). With D = 0 and q_x = 0 exactly, frames for q along y and z are identical (an identity: only q_x enters the phase). Tilting q by q_x = 1 (from y) or 2 (from z) restores a decay that follows q_x alone (maximum deviation 0.011 and 0.010). Along x the Gaussian envelope fits with maximum deviation 0.012 (a g₁-type exp(−k²/2) control deviates by 0.245), β = 0.987, and a fit of σ_y returns 0.993 of the true value. With Brownian steps, maximum deviations from exp(−2Dq²τ) × envelope are 0.012 (x), 0.059 (y) and 0.008 (z); the Brownian-only curve misses the x case by 0.753. The top-hat profile deviates by 0.014 and the exponential by 0.036; the top-hat first side lobe, r(8) = 0.029 against zero for a same-rms Gaussian, is asserted (the same-rms Gaussian misses by 0.079). Transit and exposure numbers are quoted above. Oscillatory shear with q_x σ_y γ₀ = 0.5: strain maximum to minimum r = 0.260 (predicted 0.267, Brownian-only 0.726); same phase one cycle 0.492 (0.527); same strain, other phase 0.703 (0.726). Tolerances come from the seed-to-seed spread: with Brownian steps the scatterer-sampling noise (not reduced by more pixels) reaches several percent.

## Not established

- Non-Gaussian or aberrated coherent profiles: measure the shape on a reference.
- Interacting and strongly sheared structure (distorted S(q)): the product form with the rest-state F(q,τ)/S(q) is a hypothesis.
- Slip, banding and curved streamlines are modelled only through P(u); no simulation here.
- Multiple scattering and refraction in thick or strongly scattering cells break A4.
