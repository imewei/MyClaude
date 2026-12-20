# Kovacs hump: what needs a spread, what nonlinearity changes

Companion to `../SKILL.md`. Notation follows the catalogue ([history-dependent-models](../../nonlinear-dynamics/references/history-dependent-models.md) §4): equilibrate at `T0`, quench to `T1`, hold until the total deviation `δ` equals its equilibrium at the intermediate `T2` (`T1 < T2 < T0`), then jump to `T2`. The write-and-read framing of the same experiment is in [memory-protocols](../../physical-learning-systems/references/memory-protocols.md) §3, which labels `T2` as `T_f`. Every number below is asserted in `../scripts/memory_variable_checks.py` (`check_kovacs`, about 5 s). Units are arbitrary; the response is `r(s) = δ(t1 + s) − T2` with `s` the time after the jump.

## 1. Model and closed form

Modes `δ_i' = −(δ_i − w_i δ_eq(T))/τ_i`, `Σ w_i = 1`, `δ_eq(T) = T`, `δ = Σ δ_i`. With `φ(t) = Σ w_i exp(−t/τ_i)`:

- hold: `δ(t) = T1 + (T0 − T1) φ(t)`, so `t1` solves `(T0 − T1) φ(t1) = T2 − T1`;
- recovery: `r(s) = (T0 − T1) φ(t1 + s) − (T2 − T1) φ(s)`.

Integrating the ODEs piece by piece (Radau, rtol 1e-9, `t1` by root-finding on dense output, not on an output grid) reproduced this to 1e-6 in both `t1` and `r(s)`.

## 2. What the linear model guarantees

- **Sign.** `r(s) = (T2 − T1) [φ(t1 + s)/φ(t1) − φ(s)]`. A mixture of exponentials is log-convex and `φ(0) = 1`, so `ln φ` is convex through the origin and `φ(a + b) ≥ φ(a) φ(b)`. Hence `r ≥ 0`, with equality for all `s` only if `φ` is a single exponential (strict log-convexity otherwise). Observed minimum over the grid: above −1e-9.
- **One variable gives nothing.** If `δ' = F(δ, T)` with `F(δ_eq(T2), T2) = 0`, then `δ(t1) = δ_eq(T2)` is a fixed point at `T2`. This holds for any `F`, so a nonlinear rate does not rescue a single variable. Observed: max `|r|` 3e-17 (linear ODE), 2e-16 (closed form), 2e-17 (nonlinear, both shift variants).
- **Spread.** Two modes, equal weights, `τ = (1, ratio)`: hump height 0, 0.030, 0.23, 0.44 for ratio 1, 2, 10, 100 (units `T0 − T2 = 1`). Equal times are one mode. For `τ = (1, 100)`: `t1 = 3.399`, height 0.4409 at `s ≈ 4.6`, `r` returns to 1e-9. The catalogue's 0.882 and `t1 = 3.40` with strengths `(1, 1)` are twice this height at the same `t1`: consistent.
- **Symmetries.** Mirroring the protocol (`T0, T1 → −T0, −T1`, `T2 = 0`) gives `−r`; doubling all temperatures doubles `r` (both to 1e-6). Failure of either in data is evidence of nonlinearity.

The hump shows two or more variables; it does not count them, and individual `w_i`, `τ_i` are not fixed by it (see [identification-protocols](identification-protocols.md)).

## 3. A shift factor common to all modes is a change of clock

Let `δ_i' = −(δ_i − w_i T)/(τ_i Θ)` with any positive `Θ(T, δ, ...)`, for example the TNM-type form of [first-order-forms](first-order-forms.md) §3. With `dξ = dt/Θ` the equations become `dδ_i/dξ = −(δ_i − w_i T)/τ_i`: the linear model in reduced time `ξ`. The protocol switches where `δ = T2`, a state condition, so it switches at the same `ξ1` as the linear model. Therefore, for instantaneous temperature steps and any such closure:

- `r` against `ξ` is identical to the linear `r(s)`, and the hump height is the linear one;
- `t1`, the peak time and every real-time shape change, through `t(ξ) = ∫ Θ dξ`.

The result needs four conditions: (i) one shift factor shared by all modes; (ii) piecewise-constant temperature, that is instantaneous jumps (a ramp makes `T` a nonlinear function of `ξ`); (iii) the switch made on a state condition (`δ = T2`), not at a fixed real time; (iv) linear equilibrium and readout (`δ_eq` linear in `T`, output `Σ δ_i`).

**Counter-example for (ii).** Replace the quench jump by a linear ramp of duration 2 (hold ends after the ramp, `t1` > 2): height 0.4398 for the linear model, 0.4364 for `a = 2`, `x = 0.5` (asserted: difference above 2e-3; the peak is resolved to 1e-4). With jumps and `a = 2` the height is 0.4409, the linear value (asserted to 1e-4). The effect is small here, but the height is no longer exactly the linear one.

Asserted for `a = 0.5`, `x = 0.5`, `τ = (1, 100)`, equal weights: reduced hold time 3.399 (= linear `t1`); `r(ξ)` against the linear closed form to 9e-11 (asserted below 1e-8); hold time `t1` 3.40 → 4.09; peak time ≈ 4.6 → ≈ 4.3; height 0.4409 for the protocol, its mirror and doubled amplitude (to 1e-4, the grid resolution of the peak). What does change in real time: `max |r + r_mirror|` is 6 % of the hump and the amplitude-normalised curves differ by 3 % of the hump, so the mirror and scaling symmetries fail as functions of `s` while the heights stay equal. `a → 0` returns the linear curve (difference below 1e-3 of the hump at `a = 1e-4`).

**Consequence for data.** A common-clock closure predicts equal normalised heights for up and down jumps and for different amplitudes; what moves is `t1` and the peak time. Unequal heights point to something else: mode-specific rates, a nonlinear equilibrium or output map `[not tested here]`, or noise. Test the clock hypothesis directly: compute `ξ` from the fitted `Θ` along the measured history and check that the responses collapse.

## 4. Mode-specific nonlinearity changes the height

Replace the total `T_f = δ` by each mode's own `T_f,i = δ_i/w_i` in `Θ` (so each mode has its own clock; the variant is a test case, not a recommended physical model). Same parameters (`a = 0.5`, `x = 0.5`): height 0.4254 (linear 0.4409), mirrored protocol 0.4537, doubled amplitude divided by 2: 0.4071. Height, mirror symmetry and amplitude scaling all fail, and `r ≥ 0` still holds.

## 5. Statement to carry

For this model class: the hump needs a spread of relaxation times and no nonlinearity of the rate creates it; linear kinetics fix its sign and, given `w_i` and `τ_i`, its height; a structure-dependent `τ` shared by all modes moves it in time and distorts its shape without changing its height, when conditions (i) to (iv) hold (a finite-rate ramp changes the height slightly: 0.4364 against 0.4398); within the tested class only a mode-specific nonlinearity changes the height of instantaneous-step protocols and the up-down asymmetry of heights.
