# Identifying a memory-variable model from protocols

Companion to `../SKILL.md`. Which protocol excites which variable, how to split data so that a missing variable shows, and what to report. Parameter recipes for single laws are in the neighbours: structure-kinetics protocols in [constitutive closures](../../constitutive-equations/references/history-dependent-models.md) §1 and §5; SINDy remedies, memory features and the held-out-protocol rule in [history-dependent-sindy](../../equation-discovery/references/history-dependent-sindy.md) §1, §3, §5, §6; the test of whether fitted parameters are determined in [parameter-identifiability](../../parameter-identifiability/SKILL.md). This file adds the model-class view.

## 1. Protocol against variable

| Protocol | Variable it excites | What it fixes | What it cannot fix |
|---|---|---|---|
| Small-amplitude frequency sweep | linear modes with `1/τ_i` inside the band | `G_∞`, `g_i`, `τ_i` in the band; linear regime only | modes outside the band (see section 2); anything that needs flow or large strain; aging if the sweep is slower than the drift |
| Step strain (relaxation), step stress (creep) | linear modes from the rise time to the end of the record | the same, in the time domain | the rise-time interval; a closure, unless the amplitude is varied |
| Amplitude series of the same step | closure `σ(z, γ̇)` against kinetics | where linearity ends | kinetics hidden behind the closure |
| Start-up and rate steps at several rates | structure breakdown | `k_d`, and `k_b` through the relaxation rate `k_b + k_d·abs(γ̇)` against rate | rest-state aging |
| Rest after pre-shear, several rest times | build-up and recovery of `λ`, aging | `k_b`, the recovery law (exponential, stretched or logarithmic is data) | breakdown kinetics |
| Waiting-time series (same step after different ages) | the slow variable | age dependence of the rates; time-translation invariance | the fast modes |
| Two-step temperature (Kovacs) | number and spread of modes; clock versus mode-wise nonlinearity | existence of two or more variables | individual weights and times |
| Reversal sequences at several amplitudes | hysterons | threshold density (non-negative linear problem) | thresholds outside the explored range |

A steady-state flow curve fixes `k_d/k_b` only. A single frequency gives two numbers (`G'`, `G''`).

## 2. Windows, slaved modes, merged modes

- A mode with `τ_i` far below the shortest protocol time is slaved: `σ_i ≈ g_i τ_i γ'`, only the viscosity `g_i τ_i` is identifiable (measured ratio of exact to slaved value 1.0045 at `τ = 1e-3`, drive period π).
- A mode with `τ_i` far above the window gives `σ_i ≈ g_i γ`: only `g_i`, added to the apparent plateau.
- Modes with equal `τ_i` are one mode (a single input cannot separate them). Order `τ_i` or parametrise by `ln τ_1` and positive log-increments, or report permutation-invariant summaries: `G_∞`, `Σ g_i`, the strength-weighted mean `ln τ`, the spectrum width.
- Individual `τ_i` are poorly determined even when integrated quantities are (measured in the SINDy neighbour §3 and in [parameter-identifiability](../../parameter-identifiability/SKILL.md)).

## 3. Fit on one protocol, validate on another

Measured example (`check_protocol_transfer`): a material with two modes (`τ = 1, 30`, equal strengths, `G_∞ = 0.2`) observed in a relaxation step over `t = 0.1` to `3` with noise 0.005. A one-mode fit reaches rms 0.0057, at the noise floor, with `G_∞ = 0.63` (the slow mode absorbed into the plateau). Its prediction for a constant-rate start-up out to `t = 100` is off by 83 %. A residual at the noise floor on one protocol is not evidence of the model; the held-out test is.

1. List the protocols you can run: at least one in each row of section 1 that corresponds to a variable you claim.
2. Fit on a set that excites the fast and the slow variables; hold out a protocol of a different kind (a new rate, amplitude, age, or the Kovacs two-step).
3. If the held-out prediction fails, add a variable or a nonlinearity and refit on both; do not retune within the failed model.
4. Report the held-out error with the training error, the window, and the number of modes chosen by held-out prediction, not by training residual.

## 4. Initial state and reachability

- Prepare the initial state by a logged rest at known strain, temperature and age, or fit the initial `σ_i(t0)` (N more parameters). Never assume zero after a prior protocol.
- A protocol with bounded input and finite duration reaches a subset of state space. Parameters that act only in unvisited regions stay free, whatever the optimiser reports. Kovacs-type preparations reach states with equal total deviation but different splits among modes; record the hold time `t1` as part of the design.
- Enforce the physical region in the model: `λ ∈ [0, 1]`, `g_i ≥ 0`, `D` non-decreasing. The ODE can pass states the material never occupies.

## 5. Fitting routes

| Situation | Route |
|---|---|
| Linear, time-translation invariant | non-negative least squares on a fixed `τ` grid (memory features), then reduce to a few modes; integrated functionals first; see the SINDy neighbour §3 |
| Few modes, nonlinear rates | ODE inside Optimistix least squares with parameters `ln τ_i`, `ln g_i`, `ln a`; warm start from the linear fit; then NumPyro with ArviZ diagnostics (R-hat, ESS, BFMI) for uncertainty |
| Internal variable measured (scattering order parameter, spectroscopy band) | fit `z' = f(z, u)` directly, or SINDy with input-state cross terms (SINDy neighbour §2) |
| Hidden variable, nonlinear | delay embedding of output and input lags, or an ODE model with the variable latent; choose by held-out protocol |
| Hysterons | non-negative weights on a threshold grid with random-reversal input |

Solver tolerance enters the gradient: set `rtol` well below the noise (rule of thumb: two to three orders), use an implicit solver for a wide `τ` spread (stiffness section of `../SKILL.md`), and restart at input jumps.

## 6. Report

Gauge-invariant quantities (rates, steady-state gains, `G_∞`, `Σ g_i`, mean `ln τ`), the time window, the held-out protocol and its error, the controls (naive sample, equally aged sample without the write), and the parameters that the data did not fix.
