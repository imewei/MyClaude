# XPCS analysis: g2, estimators, stationarity, fits, non-ergodic data

Canonical notation and working formulas for the correlation skills. Other skills link here instead of restating them. Derivations and speckle statistics: [correlation-math-foundations](../../correlation-math-foundations/references/intensity-correlations.md). Estimator code: [correlation-computational-methods](../../correlation-computational-methods/references/xpcs-correlators.md). Fitting code and covariance: [relaxation-fits](../../jax-optimization-pro/references/relaxation-fits.md).

Status labels: **established** = textbook or widely reproduced; **heuristic** = rule of thumb; **open** = interpretation still debated. Checked numerically (numpy, seeded) means a simulation reproduced the formula.

## Contents
- Notation
- Siegert relation and contrast
- Estimators: multi-tau versus two-time
- Stationarity and aging checks
- Fit model, parameter conventions, q-dependence
- Non-ergodic samples and static components
- Counting statistics and speckle
- Artifacts and controls
- Protocol for history-dependent samples

## Notation

| Symbol | Meaning |
|--------|---------|
| q = (4π/λ) sin θ | 2θ is the scattering angle (X-ray). DLS: q = (4πn/λ₀) sin(θ_s/2), θ_s the scattering angle, n the refractive index, λ₀ the vacuum wavelength |
| g₁(q,τ) | normalized field correlation = F(q,τ)/F(q,0), F the intermediate scattering function |
| g₂(q,τ) | intensity correlation ⟨I(t)I(t+τ)⟩/⟨I⟩² |
| β | speckle contrast, 0 < β ≤ 1; set by coherence and detector geometry. Not the stretching exponent |
| Γ, τ_c = 1/Γ | relaxation rate and time in g₁ = exp[−(Γτ)^α] |
| α | shape exponent: α < 1 stretched, α = 1 simple exponential, α > 1 compressed |
| b | baseline of g₂ (1 when normalization is exact) |
| C(q,t₁,t₂) | two-time correlation; age t_w = (t₁+t₂)/2 or t₁, delay τ = t₂ − t₁ |

Older text in this repository writes the exponent as β_stretch; read it as α here.

## Siegert relation and contrast

g₂ = 1 + β|g₁|² (established). Assumptions: the scattered field is a zero-mean circular complex Gaussian (many independent scatterers per coherence volume, no deterministic reference field), the process is stationary, and time averages equal ensemble averages. It fails for few scatterers, for a static or reference field (see "Non-ergodic samples"), and for non-stationary data averaged over a drifting window.

With g₁ = exp[−(Γτ)^α] the working model is

    g₂(q,τ) = b + β exp[−2(Γτ)^α]

Convention hazard: many papers write g₂ = 1 + β exp[−(τ/τ_K)^α] and absorb the 2 into τ_K. Then Γ_g2 = 2^(1/α) Γ_g1. Record which form a number refers to.

Mean relaxation time of g₁: ⟨τ⟩ = τ_c · gamma(1/α)/α, with gamma the Euler gamma function (checked numerically). Report ⟨τ⟩ when comparing curves with different α; τ_c alone is not comparable across α.

Gaussian displacements (established): g₁ = exp[−q²⟨Δr_∥²(τ)⟩/2], and for isotropic 3D motion exp[−q²⟨Δr²(τ)⟩/6]. If ⟨Δr²⟩ ∝ τ^x then α = x and Γ ∝ q^(2/x). Brownian: x = 1, α = 1, Γ = Dq². A measured pair (α ≈ 1.5, Γ ∝ q) does not satisfy this mapping (it would need Γ ∝ q^(4/3)), so such data signal non-Gaussian displacement statistics. Use that as a diagnostic, not a conclusion.

## Estimators: multi-tau versus two-time

| | Multi-tau g₂(τ) | Two-time C(t₁,t₂) |
|---|---|---|
| Assumes | stationary over the whole run | nothing; stationarity becomes a result |
| Cost | O(N_t log N_t) with log-spaced lags, small memory | O(N_t²) per q-bin; a matrix product of frames × ROI pixels |
| Gives | one averaged curve per q | age-resolved decay, stimulus response, intermittency |
| Use when | equilibrium, steady state, long stationary run | aging, annealing, training or shear protocols, any trend in Γ |
| Error bars | pixel-group or segment spread | per element ∝ 1/√N_pix; average along bands |

Normalization (heuristic but standard):
- **Symmetric** normalization divides the lag-τ product by ⟨I⟩ over the frames used as first factor times ⟨I⟩ over the frames used as second factor. It reduces the bias from slow drifts in mean intensity and from finite run length.
- **Two-time** normalization divides by the ROI mean of each frame separately, which also cancels common frame-to-frame beam fluctuations. Prefer it for non-stationary runs.
- The τ = 0 point (the diagonal of C) carries shot noise: for Poisson counts with mean k̄ per pixel and frame, g₂(0) − 1 = β + 1/k̄ (checked numerically). Drop it.

## Stationarity and aging checks

1. Plot ROI mean intensity versus frame. Steps and trends (beam decay, drift, sample change) are not dynamics.
2. Compute C for each q-bin and plot it with the diagonal masked. Stationary data have contours parallel to the diagonal; contours that fan out or narrow with t̄ mean aging or a drifting condition.
3. Cut g₂(τ; t̄) in windows of width W around t̄. Fit each and track Γ(t̄), α(t̄), β(t̄). A changing β(t̄) means the contrast or a static fraction is changing; do not read it as a dynamics change.
4. Compare the first and second half of a nominally stationary run: the difference of g₂ against its error bars (a χ² over τ).
5. For aging, fit τ_c(t_w) ∝ t_w^μ: μ = 1 simple aging, μ < 1 sub-aging, μ > 1 super-aging (definitions are established; which value a given material shows is empirical).

Averaging over an aging window broadens the decay: a locally single-exponential relaxation with τ_c ∝ t̄, fitted with a stretched exponential over lags of 0.01 to 100 times τ_c at the start of the window, gives α ≈ 0.86 for t̄ uniform in 100 to 1000 (0.82 for log-uniform weighting), 0.93 for 100 to 400 (0.92 log-uniform) and 1.00 for 100 to 110 (checked numerically). The fitted α depends on the age weighting and on the lag range and grid (0.72 to 0.86 for the 100 to 1000 window over the choices tried), so quote them. Apparent stretching can be an averaging artifact, so establish stationarity before interpreting α < 1.

Window width trades age resolution against noise; choose W small compared with the age and large compared with τ_c, and say which.

## Fit model, parameter conventions, q-dependence

- Fit g₂ itself, with weights from empirical error bars. Use τ > 0 only (the gradient of (Γτ)^α is singular at 0 for α < 1). Fit ln Γ, not Γ.
- Limit τ_max to a fraction of the stationary window; long lags have few independent time origins (heuristic: beyond roughly one tenth of the window the points are poor).
- β, α and Γ are strongly correlated, especially when the decay does not reach the baseline inside the window. Report the correlation matrix; fix β from a static reference or from the short-τ plateau when ρ(β,α) is near ±1.
- Frame exposure T averages the signal. For an exponential g₁ the contrast is multiplied by 2(e^(−x) − 1 + x)/x² with x = 2ΓT (checked numerically), so β_eff depends on Γ and therefore on q. Free β per q-bin or correct for it.
- Fit each q-bin separately, then fit Γ(q) = Γ₀ q^n in log-log with σ(ln Γ) = σ_Γ/Γ. Plot Γ/q^n versus q to see deviations. Use q-bins with δq/q ≲ 10% (heuristic).

| Γ(q) | α | Typical origin | Status |
|------|---|----------------|--------|
| q² | 1 | Brownian diffusion of independent scatterers | established |
| q²·H(q)/S(q) | ≈ 1 | collective diffusion near the structure-factor peak (de Gennes narrowing; H(q) hydrodynamic factor) | established for colloids |
| q² | ≈ 1 | cooperative (gel-mode) diffusion D_c = (K + 4G/3)/f, with osmotic modulus K, shear modulus G, friction f | established for equilibrium gels |
| ∝ q | 1.2–2, often near 1.5 | hyperdiffusive, ballistic-like motion in gels, glasses, jammed and nanocomposite networks; internal stress relaxation | empirical; mechanism model-dependent (open). Under shear or drift, plain advection also gives Γ ∝ q_x with exponent 2, anisotropic: rule it out by an azimuth scan or a flow stop ([rheo-xpcs](../../rheo-xpcs/SKILL.md)) |
| independent of q | any | local relaxation not limited by transport, such as bond exchange events | heuristic |

See [correlation-physical-systems](../../correlation-physical-systems/SKILL.md) for how these map to network structure.

## Non-ergodic samples and static components

Gels, glasses and network-filled composites have a frozen part of the scattered field. Write E = E_s + E_d, with E_s a static speckle field (fixed per pixel) and E_d fluctuating, and let f be the fraction of the intensity that is dynamic.

- With pixel-ensemble normalization (ROI mean as denominator) and Gaussian statistics for both parts: g₂ − 1 = β|(1 − f) + f g₁,d(τ)|², which equals β[(1 − f) + f g₁,d(τ)]² only for real g₁,d (no flow or drift) (derived; checked numerically at f = 0.6). At τ → 0 it gives β for any f. A plateau β(1 − f)² at long τ gives f = 1 − √(plateau/β), provided g₁,d has decayed and the static speckle is a fair random sample across the ROI [heuristic].
- With per-pixel time-average normalization (each pixel divided by its own ⟨I⟩_t) the static speckle contributes no contrast, the plateau is lost and the apparent amplitude drops (the same simulation gave g₂ − 1 = 0.71 against 0.95 at the shortest lag). Time-averaged g₂ of a non-ergodic sample is therefore not the ensemble g₂; use pixel-ensemble averaging over many speckles and say so.
- A deterministic reference field (heterodyne, strong constant beam) gives a different law, g₂ − 1 = β[2f(1−f) Re g₁ + f²|g₁|²] with f the dynamic fraction. Do not mix the two forms.
- Aging also breaks time averaging (see the previous section). Non-ergodicity and non-stationarity can appear together; check both.

## Counting statistics and speckle

- Fully developed speckle: single-pixel intensity is exponentially distributed (contrast 1). A pixel that averages M independent speckles has gamma-distributed intensity with β = 1/M. Photon counts with mean k̄ then obey var(k) = k̄ + β k̄² (checked numerically), so β can be measured from count histograms of a static scatterer.
- For τ ≥ one frame the g₂ estimate is unbiased at any count rate (counts at different times are conditionally independent); low counts raise the noise, not the bias. For k̄ ≪ 1 the signal in ⟨k_t k_{t+τ}⟩ is β k̄² against a noise of about k̄/√(N_pix N_pairs), so SNR ≈ β k̄ √(N_pix N_pairs) = β · (count rate per pixel) · √(N_pix · T_total · t_frame): linear in flux (derived; signal-to-noise treatments: Lumma et al., Rev. Sci. Instrum. 71, 3274 (2000); Falus et al., J. Synchrotron Rad. 13, 253 (2006)).
- Error bars: take the standard error across independent pixel groups of the ROI, or a block bootstrap over time segments longer than a few τ_c. The scatter of g₂(τ) across realizations scaled as 1/√N_pix in simulation. Closed-form variances exist in the photon-correlation literature but depend on β, k̄ and the number of independent samples; validate by simulation before using one. Do not use √(counts) as the error bar of g₂.
- Neighboring lags and neighboring q-bins share data, so errors are correlated and the covariance of a fit is optimistic. Say so in the report.

## Artifacts and controls

- Measure a rigid, non-ergodic scatterer under the same exposure, flux and stage conditions. It fixes β and shows instrument-induced decay. Drift and vibration decorrelate at rates set by displacement and beam size, and need not follow the sample's q-law; exclude τ ranges where the control decays.
- Beam damage changes polymer networks: take a dose series on a fresh spot, compare g₂ and I(q) before and after, and keep the dose per spot below the threshold where either changes.
- Mask hot, dead and flickering pixels; hot pixels act as static fields.
- Speckle size at the detector is of order λL/s for transverse beam size s and distance L [verify]; the pixel should be smaller than a speckle or β drops.
- Count-rate nonlinearity at high flux lowers contrast; check β against flux.

## Protocol for history-dependent samples

1. Define a reference state (known preparation, rest time) and measure it first and last to detect drift.
2. At each stage of the stimulus history, record enough frames to cover several τ_c within one stationary window, and log the stimulus (time stamps, strain, stress, temperature) next to the frames.
3. Use two-time maps whenever the stimulus changes during acquisition; use windowed multi-tau only where C shows stationarity.
4. Compare states by the whole curve (β, Γ, α with covariance) and by ⟨τ⟩, not by Γ alone.
5. Repeat one stage to establish reproducibility before attributing a difference to history.
6. Keep dose per spot constant across stages, or translate the sample between stages and state it.

Cooperative or intermittent rearrangements: the variance of C at fixed τ over t̄ (a χ₄-like quantity, corrected for 1/N_pix noise) shows temporal heterogeneity that the averaged g₂ hides; definition in [intensity-correlations](../../correlation-math-foundations/references/intensity-correlations.md), interpretation in [glass-and-collective-dynamics](../../glass-and-collective-dynamics/SKILL.md).

See also: [parameter-identifiability](../../parameter-identifiability/SKILL.md) (profile likelihood and Fisher information: whether the data determine the parameters).
