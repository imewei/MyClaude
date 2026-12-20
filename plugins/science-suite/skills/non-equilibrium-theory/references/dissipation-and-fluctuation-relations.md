# Dissipation, entropy production and fluctuation relations in driven networks

Open this file to quantify dissipation in a simulated or measured driven soft network (oscillatory shear, training
cycles, aging, steady shear), to choose between Green-Kubo and nonequilibrium measurement, or to test an
effective-temperature claim. Units: `k_B = 1` where entropy is quoted; `β = 1/k_B T`.

## 1. Definitions (overdamped or Langevin dynamics, bath at fixed T)

- Heat to the bath `Q[x]` along a trajectory; medium entropy production `Σ_med = βQ`.
  For `dx = μF dt + √(2D) dW` (`D = μ k_B T`) with force `F`, `Q = ∫ F ∘ dx` (Stratonovich), so `Σ_med = β ∫ F ∘ dx`.
- System (Shannon) entropy change `Δs_sys = -ln p(x_t, t) + ln p(x_0, 0)` needs the time-dependent density `p`.
  Total: `Σ_tot = Σ_med + Δs_sys = ln( P[x] / P̃[x̃] )`, the log-ratio of forward and time-reversed path probabilities
  (reversed protocol, reversed path started from the final density).
- Integral fluctuation theorem: `⟨e^(-Σ_tot)⟩ = 1`, hence `⟨Σ_tot⟩ ≥ 0`.
- Detailed fluctuation theorem: `P_F(Σ_tot = s) / P_R(Σ_tot = -s) = e^s`, where `P_R` is the distribution of `Σ_tot` under
  the reversed protocol started from the final distribution of the forward run. Only for a steady state or a time-symmetric
  protocol (`P_R = P_F`) does this reduce to `P(Σ_tot = s) / P(Σ_tot = -s) = e^s`; in a steady state the same holds
  asymptotically in the rate `s/t` for long observation (Gallavotti-Cohen form).
- Work relations for a protocol `λ(t)` started in equilibrium: Jarzynski `⟨e^(-βW)⟩ = e^(-βΔF)`; Crooks
  `P_F(W)/P_R(-W) = e^(β(W-ΔF))`; hence `⟨W⟩ - ΔF = k_B T · D_KL[P_F(W) ‖ P_R(-W)] ≥ 0`.
- Established vs not: all of the above are exact for stochastic dynamics that satisfy local detailed balance with
  the bath, and for a start from equilibrium (work relations). They do not apply to a protocol that starts from an aged,
  non-equilibrium state without extra care, and they apply to the full microscopic dynamics, not to a coarse-grained
  observable (see section 3).

## 2. Measuring dissipation in a driven-network simulation

1. Stress-strain loop. Energy absorbed per unit volume per cycle: `w_cyc = ∮ σ dγ`. For a purely sinusoidal strain
   `γ = γ₀ sin ωt` and the Fourier expansion `σ = γ₀ Σ_{n odd}[G'_n sin nωt + G''_n cos nωt]`, only n = 1 survives:
   `w_cyc = π γ₀² G''_1` exactly (also in the nonlinear regime); in linear viscoelasticity `G''_1 = G''(ω)`.
2. Heat to the thermostat. In a periodic steady state the internal energy returns to its value each cycle, so the heat
   delivered to the bath per cycle equals the work: `Q_cyc = V w_cyc`. With a Langevin thermostat in LAMMPS,
   `fix langevin ... tally yes` accumulates the energy exchanged with the reservoir (`ecouple` thermo keyword; the
   energy added to the atoms is minus the heat to the bath). Under an SLLOD Nosé-Hoover thermostat (`fix nvt/sllod`) the
   cumulative thermostat energy is read through `ecouple`/`econserve` [verify for your version]. Agreement of `Q_cyc` with `V ∮σ dγ` is a consistency
   check on the thermostat, the stress definition and the drift; disagreement means energy is leaking somewhere.
3. Entropy production per cycle in a periodic steady state of an isothermal bath: `ΔS_tot = Q_cyc / T` (units of
   `k_B` with `Q` in energy and `T` in energy), because the system entropy returns to its starting value.
4. Aging runs are not stationary: `Δs_sys ≠ 0`, the rate of `Σ_med` is time dependent, and a steady-state fluctuation
   theorem does not apply. Report the heat as a function of waiting time instead.
5. Steady shear at rate `γ̇`: dissipated power density `σ γ̇` (= `η γ̇²` in the Newtonian regime); with an SLLOD
   thermostat the same energy balance holds against the thermostat heat flux. Avoid thermostats that act on the
   streaming velocity (use the profile-unbiased temperature).

## 3. Probing dissipation through FDT violation

- Equilibrium FDT, classical: `R_AB(t) = -β dC_AB(t)/dt` for `t > 0` with `H = H₀ - f(t) B`.
  Frequency domain (A = B or a time-reversal-even pair, `C_AB(∞) = 0`): `χ''_AB(ω) = (βω/2) S_AB(ω)`, `S_AB(ω) = ∫ e^{iωt} C_AB(t) dt` (two-sided).
- Aging: define `C(t, t_w)` and the integrated response `χ(t, t_w) = ∫_{t_w}^{t} R(t, s) ds`. In equilibrium
  `χ = β [C(t,t) - C(t,t_w)]`. Parametric plot of `χ` against `C` has slope `-β` at equilibrium; in aging glassy
  systems the late-time slope defines `T_eff = -1/slope > T` (a measured effective temperature, not a thermodynamic
  temperature unless it is independent of the observable).
  Measure `χ` with a small step field (verify linearity by repeating with 2h) or by an estimator that does not
  need a perturbation run (weight-based response estimators [verify availability for your engine]).
- Harada-Sasa equality (overdamped Langevin with friction `γ`, steady state): the mean heat dissipation rate is
  `⟨J⟩ = γ { v_s² + ∫_{-∞}^{∞} (dω/2π) [ C̃(ω) - 2 k_B T R̃'(ω) ] }`. Here `v_s` is the mean velocity, `C̃(ω)` the two-sided
  Fourier transform of the connected velocity autocorrelation `⟨δv(t) δv(0)⟩`, and `R̃'(ω)` the real part of the velocity
  response to a force conjugate to `x`; sum over every degree of freedom that couples to the bath, and `γ` must be known.
  The delta-function parts of `C̃` and `2 k_B T R̃'` (white noise) cancel. In equilibrium `v_s = 0` and the FDT gives
  `C̃ = 2 k_B T R̃'`, so `⟨J⟩ = 0`. It needs the response, hence perturbation runs or a response estimator, and is useful when the
  dissipation is hidden in degrees of freedom you do not observe directly.
- Thermodynamic uncertainty relation: in a steady state, for a time-antisymmetric (current-like) observable `J_t` accumulated
  over a window `t`, `Var(J_t) / ⟨J_t⟩² ≥ 2 / ⟨Σ_tot(t)⟩`, with `Σ_tot(t)` the total entropy production (units of `k_B`) over
  the same window. It holds at any finite `t` and gives a lower bound on dissipation from current fluctuations. Scope:
  continuous-time Markov jump processes and overdamped diffusion. It can be violated by underdamped dynamics (for example with
  magnetic fields), by discrete-time chains and by periodic driving; time-dependent generalisations exist (Koyuk-Seifert
  type); no general relation is established for non-Markovian or hidden-variable dynamics.
- Coarse-grained observables see only a lower bound on `Σ_tot` (hidden dissipation is invisible); state it.

## 4. Green-Kubo versus nonequilibrium measurement

| Question | Green-Kubo (equilibrium fluctuations) | NEMD / oscillatory measurement |
|----------|----------------------------------------|---------------------------------|
| Output | linear response only: `G(t)`, then `G*(ω)` | linear and nonlinear: `η(γ̇)`, `N₁`, start-up overshoot, LAOS harmonics |
| Cost | long runs, many replicas; noise in `G(t)` grows with `t` | one run per `(γ̇, ω, γ₀)`; noise in the stress per cycle |
| Valid when | stationary equilibrium, connected `C(t)` decays inside the window | transients discarded; thermostat does not bias the flow |
| Cross-check | `η(γ̇ → 0)` and `G'(ω → 0)`, `G''(ω → 0)/ω` from NEMD must match GK | linear-regime `G'`, `G''` independent of `γ₀` and consistent with GK |

- Liquids (`⟨σ_xy⟩ = 0`, complete relaxation): `G(t) = (V/k_B T) ⟨σ_xy(t) σ_xy(0)⟩`, `η = ∫₀^∞ G dt`,
  `G*(ω) = iω ∫₀^∞ G(t) e^(-iωt) dt`, i.e. `G'(ω) = ω ∫ G sin ωt dt`, `G''(ω) = ω ∫ G cos ωt dt`; needs `G(t) → 0`.
- Solids and permanent (or slowly exchanging) networks, fixed-strain NVT ensemble. The connected autocorrelation
  `C(t) = (V/k_B T) ⟨δσ_xy(t) δσ_xy(0)⟩` (with `δσ = σ - ⟨σ⟩`, the mean taken over the thermal fluctuations of one quenched
  configuration) decays to zero once the network has sampled its basin. The relaxation modulus is `G(t) = G_eq + C(t)`, with
  `G_eq = μ_A - μ_F`: `μ_A` is the affine part (average Born term plus `ρ k_B T`; its pre-stress terms depend on the strain
  convention) and `μ_F = (V/k_B T)(⟨σ_xy²⟩ - ⟨σ_xy⟩²)` is the stress-fluctuation term, evaluated per quenched configuration and
  then averaged over configurations. `G(0) = μ_A`. In a liquid `μ_A = μ_F`, so `G_eq = 0` and `G = C`, the formula above.
  Since `G_eq ≠ 0`, `∫ G dt` diverges and `η` is not defined. The formula is for the NVT ensemble; other ensembles add terms [verify].
- Do not fit `G_eq + Σ_i g_i e^(-t/τ_i)` to a raw (uncentred) autocorrelation of a solid: `(V/k_B T)⟨σ_xy(t) σ_xy(0)⟩` averaged over
  configurations plateaus at `V/k_B T` times the variance of the frozen-in mean stress, which is not `G_eq`. Subtract the
  per-configuration mean first (or use `C(t)`), take `G_eq` from the formula or from a small-strain static or oscillatory run,
  and check that `C(t)` reaches zero inside the run. `G'(ω → 0)` from small-amplitude oscillatory runs is the independent check.
- Strain control: a stress-correlation `G(t)` and a step-strain run give the same `G(t)` only in the linear regime;
  step strains larger than the linear limit probe nonlinear relaxation (damping function).
- Linear-regime check for oscillatory runs: `G'`, `G''` unchanged when `γ₀` is halved, and a third harmonic below
  about 1% of the first (heuristic threshold).

## 5. Worked check: dragged trap, work distribution and the exponential average

Harmonic trap `U = (k/2)(x - vt)²` dragged at speed `v` through an overdamped bath: `ΔF = 0`, so
`⟨e^(-βW)⟩ = 1`; the work is Gaussian with `Var(W) = 2 k_B T ⟨W⟩`, and
`⟨W⟩ = γ v² [T - τ(1 - e^(-T/τ))]`, `τ = γ/k`. The exponential average is dominated by rare low-work trajectories:
at about 4 `k_B T` dissipated it is still visibly off with 4×10⁴ samples.

```python
import numpy as np

kT, gam, k, T, dt, n = 1.0, 1.0, 1.0, 5.0, 0.005, 40000
tau = gam / k
for v in (0.5, 1.0):
    rng = np.random.default_rng(5)
    x = rng.normal(0.0, np.sqrt(kT / k), n)            # equilibrium start, trap at lambda = 0
    W = np.zeros(n)
    for i in range(int(T / dt)):
        lam = v * i * dt
        W += -k * (x - lam) * v * dt                    # dW = (dU/dlambda) dlambda
        x += -(k / gam) * (x - lam) * dt + np.sqrt(2 * kT / gam * dt) * rng.standard_normal(n)
    e = np.exp(-W / kT)
    print("v=%.1f <W>=%.3f (exact %.3f)  Var(W)=%.3f vs 2kT<W>=%.3f  <exp(-W/kT)>=%.3f +- %.3f (exact 1)  cumulant dF=%.3f"
          % (v, W.mean(), gam * v**2 * (T - tau * (1 - np.exp(-T / tau))), W.var(), 2 * kT * W.mean(),
             e.mean(), e.std() / np.sqrt(n), W.mean() - W.var() / (2 * kT)))
```

The tight checks are `Var(W) = 2 k_B T ⟨W⟩` and the second-cumulant estimate `ΔF ≈ ⟨W⟩ - β Var(W)/2 ≈ 0`. At
`v = 0.5` (about 1 `k_B T` dissipated) the exponential average is 0.99 ± 0.01. At `v = 1` (about 4 `k_B T`) it comes out at
0.88 with a sample standard error of 0.07, which is 1.8 sample errors low; that error bar is too optimistic because the
average is carried by rare samples (the Gaussian-work formula puts the true standard error near 0.3 at this N). This is
why the parent skill recommends BAR or a cumulant check once `⟨W_diss⟩` exceeds a few `k_B T`.
