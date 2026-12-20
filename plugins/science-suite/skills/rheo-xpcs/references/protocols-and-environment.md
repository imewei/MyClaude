# Rheo-XPCS protocols, sample environment, clocks, dose, stress cross-checks

Formulas used here are derived in [envelope-derivation](envelope-derivation.md). Static-sample protocol for history-dependent samples: [xpcs-analysis](../../correlation-experimental-data/references/xpcs-analysis.md). Stimulus-resolved series and the distance-map memory read-out: [insitu-series](../../correlation-experimental-data/references/insitu-series.md). Phase-resolved (lock-in) analysis of a modulated series: [insitu-series-processing](../../signal-processing/references/insitu-series-processing.md).

Labels: **established**, **derived** (from the envelope derivation; the script reproduces the Δγ-dependence), **heuristic**, **[verify]**.

## Contents
- Two-time model
- Steady shear
- Start-up, cessation, step strain
- Oscillatory shear
- Clock synchronisation
- Sample environment
- Dose under flow
- Calibration of σ_y and the flow azimuth
- Cross-checks against the stress response
- Reporting checklist

## Two-time model

For every pair of frames, with the logged strain γ(t) and σ_y calibrated,

    C(t₁,t₂) − 1 = β · A · B · N,   A = exp{−[q_x σ_y (γ(t₂) − γ(t₁))]²} (Gaussian profile)

A is the affine factor (computed, no free parameter apart from σ_y); B is Brownian or any rest-state relaxation, exp(−2Dq²τ) in the simplest case; N ∈ (0, 1] collects what the material does beyond affine motion: non-affine rearrangements, irreversible events, relaxation. N is the physics. Two ways to reach it: divide C by A where A ≳ 0.1 (the noise on N grows as 1/A), or measure with q ⟂ flow, where A = 1 by construction. Comparing q ∥ flow and q ⟂ flow at the same |q| separates the affine part from shear-induced non-affine decorrelation; a difference left after dividing by A is anisotropic non-affine motion (derived; the test is a comparison, not a proof of mechanism).

## Steady shear

1. Wait for the stress and the ROI mean intensity to reach a plateau; run a two-time map and require contours parallel to the diagonal (stationarity) before using multi-tau g₂. Start-up overshoots, thixotropy and aging each break stationarity.
2. Measure the same |q| at q ∥ flow and q ⟂ flow, and a rest reference at the same q.
3. Fit the explicit product g₂ = b + β exp[−2Γ_Bτ − (q_x γ̇ σ_y τ)²], with Γ_B = Dq² or the rest-state rate and σ_y fixed from calibration, not one stretched exponential: a single exponent between 1 and 2 mixes the two terms and is not a displacement exponent.
4. Report the decay window against the transit time τ_t = 2σ_x/u_c; relaxation times longer than τ_t are masked by transit.

## Start-up, cessation, step strain

Take t₀ as the start, t_c the end, t_s the step time. Using A with the logged strain (derived):

| Protocol | Frame pair | A | Two-time contours |
|---|---|---|---|
| Start-up, rate γ̇ | both after t₀ | exp[−(q_xσ_yγ̇τ)²] | parallel to the diagonal |
| | t₁ < t₀ < t₂ | exp[−(q_xσ_yγ̇(t₂ − t₀))²] | depend on t₂ only |
| Cessation | both after t_c | 1 | decay is N and B only |
| | t₁ < t_c < t₂ | exp[−(q_xσ_y(γ_c − γ(t₁)))²] | depend on t₁ only |
| Step of size γ_s | t₁ < t_s < t₂ | exp[−(q_xσ_yγ_s)²] | a plateau block, ≈ 0 when q_xσ_yγ_s ≫ 1 |
| | both after t_s | 1 | decay is non-affine relaxation |

After cessation or a step the affine factor is 1, so any decay is relaxation (compare with the stress relaxation time, below). For q_xσ_yγ_s ≫ 1 the speckle before and after the step is uncorrelated: compare the state before and after with SAXS/WAXS (insitu-series distance map), not with C across the step. A step rise time t_r must be short against the frame period; frames inside the rise are smeared (finite-exposure factor). The step is also a clock marker (next section).

## Oscillatory shear

Strain γ(t) = γ₀ sin(ωt + φ). Because A depends on γ(t₂) − γ(t₁) only (derived, checked):

- Two frames at the **same strain** have A = 1 even at different phase, for example γ = 0 going up and going down. Frames one period apart have A = 1 at any phase: stroboscopic frames carry no affine decorrelation, and g₂(nT) − 1 = β B N measures irreversibility per cycle. The script check (with Brownian steps): same phase, one period, r = 0.492 against 0.527 predicted from Brownian motion alone.
- A half cycle from the strain maximum to the minimum has Δγ = −2γ₀ and A = exp[−(2q_xσ_yγ₀)²]. The two-time map is periodic in t₁ with period T and shows revivals along t₂ − t₁ = nT.
- Brownian echo: the full-cycle rate includes the shear-enhanced factor 1 + (q_x/q)² γ₀² (½ + sin²φ₀); at γ₀ ≳ 1 do not compare a stroboscopic rate with the rest-state D without it.
- Timing tolerance: a strain mismatch δγ between nominally equal-strain frames costs exp[−(q_xσ_yδγ)²], so q_xσ_yδγ ≤ 0.1 keeps the loss to 1%. A timing error δt gives δγ = γ₀ω|cos φ|δt: first-order insensitive at the strain extrema (δγ ∝ (ωδt)²), worst at the zero crossing. Strobe at the extremum, but there sin²φ₀ = 1 and the Brownian echo factor above is largest: for γ₀ ≳ 1 correct for it.
- Exposure: x = T_e/τ_s with τ_s = 1/(q_xσ_yγ₀ω|cos φ|); x ≲ 0.3 keeps the contrast loss below 1.5%.
- Frame rate not commensurate with ω: assign the phase of each frame from the measured strain log (never the nominal setting), bin by phase, and average g₂ within a bin; the strain spread inside the bin is a δγ. A trigger-gated detector that integrates the same phase window over many cycles adds counts without smearing as long as the response is reversible; irreversibility lowers the contrast of the sum [heuristic].
- Discard the transient cycles after each amplitude change; track g₂(nT) against cycle number until it stops drifting.
- Amplitude sweep: g₂(nT) against γ₀ gives the onset of irreversibility. Transient-memory protocols write at one amplitude and read by this sweep or by the distance map (see [physical-learning-systems](../../physical-learning-systems/SKILL.md)); reading beyond the stored amplitude overwrites it. Interacting-hysteron models of the same cyclic irreversibility: [interacting-hysteron-simulation](../../interacting-hysteron-simulation/SKILL.md).

## Clock synchronisation

Constant offset δ between rheometer and detector clocks shifts every correlation with the stimulus; in oscillation it is a phase error ωδ.

1. Time-stamp each frame at mid-exposure in the detector clock; log rheometer time, **measured** strain (encoder, not the commanded value), torque or stress at its own sampling.
2. Prefer a hardware marker: one trigger line from the rheometer to the detector (or shutter) at the start of each protocol, recorded in both logs.
3. Without a trigger, use the signal itself as the marker: a strain step (sharp) or the onset of rotation (gradual) produces a visible drop of C(t₁ < t_m < t₂) at t_m (derived). Locate t_m in detector time to about one frame period/√12 and write δ = t_m(detector) − t_m(rheometer) with its uncertainty. Do it at the start and the end of the run; a linear change of δ is clock drift.
4. In oscillation, scan δ as a nuisance parameter: the value that maximises the fit of nominally equal-strain frame pairs to A = 1 is the offset [heuristic].
5. Store clock_offset_s, its uncertainty, the sign convention (t_rheometer = t_detector − δ) and the drift with the run metadata, and apply it before any frame is assigned a strain.

## Sample environment

- Gap h and rate: γ̇ = V/h for parallel surfaces; in plate-plate γ̇ = Ωr/h varies with radius (state r of the beam), cone-plate is uniform. The shear rate and the strain at the beam position, not the nominal value, go into A.
- Beam along the gradient: the profile is a top-hat of width h (incident and scattered attenuation cancel at small angle; rms h/√12), the rate q_x γ̇ h/√12 is large for mm gaps, and q ∥ flow decorrelates almost at once. These cells are usable mainly for q ∥ vorticity.
- Beam along vorticity or flow: σ_y is the beam height, set by the coherence-defining aperture. Align the beam to the midplane or to the stagnant plane to minimise u_c and transit.
- Windows and walls scatter: measure the empty cell and the solvent; static window speckle acts as a reference field (beating, plateau) and a rigid-wall contribution has its own g₂. Keep the window thin and low-Z; path length near the transmission optimum (about 1/μ for a weakly scattering sample, heuristic).
- Slip: smooth walls slip for pastes, gels and suspensions. Use roughened or serrated surfaces, check by varying the gap at fixed γ̇ (slip lowers the true rate by an amount that depends on h), and compare the advective rate with the applied one.
- Flow-field uniformity: edge fracture, free-surface distortion, secondary flow, and curved streamlines (Couette, cone-plate) change the flow direction along the beam path; for pressure-driven channels u(y) is quadratic and the centreline has zero gradient but non-zero velocity (transit only).
- Temperature: viscous heating and beam heating change rates; log the sample temperature next to the strain.

## Dose under flow

Dose per fluid element, not per spot, is what damages a polymer network. Under flow it is the flux times the time an element spends in the beam, about 2σ_x/u for u ≠ 0, and an element recirculating in a rotational cell is hit once per revolution. In oscillation with displacement amplitude below σ_x each element stays in the beam: full dose. Near the stagnant plane the dose equals the static one. Repeat a reference g₂ and I(q) at the start and end under the same flow; dose thresholds measured at rest do not transfer [heuristic]. A series on a fresh spot or a translated sample controls drift.

## Calibration of σ_y and the flow azimuth

1. Use a reference with a known flow field in the same cell and gap: a dilute tracer in a Newtonian fluid at a rate where the flow is laminar. At q ∥ flow, g₂(τ) shape tests the profile (Gaussian: exponent 2) and Γ_s against γ̇ gives σ_y_eff = √2 Γ_s/(q_x γ̇).
2. Scan azimuth at fixed |q|: Γ_s ∝ |cos(φ − φ_flow)|; the minimum fixes φ_flow in detector coordinates. The leak at an error ψ is q sin ψ.
3. The script recovers σ_y within 1% from a Gaussian-profile simulation (0.993); real calibrations carry the pixel and tracer noise.

## Cross-checks against the stress response

- Local rate: γ̇_loc = √2 Γ_s/(q_xσ_y) against the applied V/h. Lower means slip or a beam in a slow band, higher a fast band; scan the beam position across the gap and vary h.
- Affine prediction: A from the logged strain against the measured C; the deficit is N, to be compared with the stress curve.
- Start-up: overshoot strain of the stress against the strain where N begins to fall (they coincide for many yielding samples, not a law) [heuristic].
- Cessation: N(t) after the flow stops against the stress relaxation function G(t) ([relaxation-spectrum-inference](../../relaxation-spectrum-inference/SKILL.md) for the spectrum); the same time scale suggests one set of rearrangements controls both, a mismatch separates local from terminal relaxation (see [transient-networks-and-can](../../transient-networks-and-can/SKILL.md), bond-lifetime section).
- Oscillation: g₂(nT) against γ₀ and the nonlinear onset in the strain sweep (G′ falling, G″ peak); linear viscoelastic data and TTS: [harmonic-response-superposition](../../harmonic-response-superposition/SKILL.md). Whether the fitted rates are determined: [parameter-identifiability](../../parameter-identifiability/SKILL.md).

## Reporting checklist

Beam direction and q-plane; flow azimuth in detector coordinates; q ∥ and q ⟂ ROIs with sector widths; σ_y with shape and the calibration used; applied and local γ̇ and the strain log used; clock offset and drift; exposure and frame period; dose per fluid element; rest reference; fit model with covariance (rates are correlated); the stationarity test and which protocol stage each curve belongs to.
