# Rare-event methods for bond exchange, dissociation and network rearrangements

Open this file to get a rate, a lifetime or a pathway for a bond-exchange, sticker-dissociation or cooperative
rearrangement event in a polymer network, or to validate a sampler before trusting it on one.

## 1. What is rare, and what is the target quantity

| Event | Typical target | Notes |
|-------|----------------|-------|
| Sticker dissociation (A-B to A + B) | first-passage lifetime `τ_C`, rate `k_off` | rebinding of the same partner is a separate step |
| Bond exchange (A-B + C to A-C + B) | rate `k_ex(T, stress)`, barrier, mechanism | associative (intermediate with extra bond) and dissociative (free intermediate) mechanisms differ in kinetics and stress response |
| Cooperative rearrangement (local plastic event, strand pull-out, sliding of an entanglement-like constraint) | event rate vs stress and waiting time, pathway | collective coordinate; no accepted universal choice [open] |

Coarse-grained (Kremer-Grest-type) simulations with an MC bond-swap move do not need a rare-event method: the exchange
rate is set by the move (see `md-simulation-setup`, `references/network-models.md`), and lifetimes are read
from the trajectory (see `trajectory-analysis`, `references/network-dynamics-observables.md`). Use rare-event methods to
(a) obtain `k_ex` and its barrier from an atomistic or ab initio model that then parametrises the coarse-grained
rule, or (b) reach events whose lifetime exceeds the accessible run length.

## 2. Rate theory used for validation and reporting

- Transition-state theory with a dividing surface at `s*` of the collective variable `s`:
  `k_TST = (⟨|ṡ|⟩/2) · P(s*) / ∫_{s<s*} P(s) ds`, `P(s)` the equilibrium density along `s`; equals
  `ν₀ e^(-βΔF‡)` with the prefactor set by the dynamics along `s`.
- Bennett-Chandler: `k = κ k_TST`, with `κ ≤ 1` the transmission coefficient from short trajectories started at `s*`
  with thermal velocities (`κ = ⟨ṡ(0) δ(s(0)-s*) θ(s(t)-s*)⟩ / ⟨ṡ(0) δ(s(0)-s*) θ(ṡ(0))⟩` at the plateau time).
- Overdamped Kramers (high barrier, single well and single saddle, friction coefficient `γ`):
  `k = √(U''(a) |U''(b)|) / (2πγ) · e^(-βΔU)`. Typically a few to ten percent off at 4-5 `k_B T`.
- One-dimensional overdamped exact result (reflecting at `-∞`, absorbing at `b`): `T(x₀ → b) = (1/D) ∫_{x₀}^{b} dy e^(βU(y)) ∫_{-∞}^{y} dz e^(-βU(z))`.
  For a symmetric double well the rate A to B is `1/T(a → b_min)`; the mean time to reach the barrier top is about half of it.
- Rates are meaningful only with a separation of timescales (barrier ≳ 3-5 `k_B T`). Below that, report the relaxation
  spectrum of a Markov model of the dynamics instead of a single rate.

## 3. Method choice for network events

| Situation | Method | Output / caution |
|-----------|--------|------------------|
| Mechanism unknown, endpoints known | TPS (shooting) or TIS/RETIS | path ensemble, rate with TIS; committor from shooting points |
| Mechanism known, good CV (e.g. `s = d_AB - d_AC`) | umbrella sampling or metadynamics for `F(s)`, then Bennett-Chandler | rate depends on `κ` and on the CV; run the committor test |
| Event rate under load or flow (non-equilibrium) | forward flux sampling or weighted ensemble | no equilibrium measure needed; interfaces along bond length or progress coordinate |
| Rate from a single long biased run | infrequent metadynamics: unbiased time `t = Σ Δt e^(βV(s(t),t))` | bias must not touch the transition state; check that escape times are exponentially distributed (KS test against a Poisson process) |
| Free-energy difference from pulling | Jarzynski/Crooks/BAR (`non-equilibrium-theory`) | gives `ΔF`, not a rate |
| Events frequent enough to observe | direct survival analysis | handle censoring (section 5) |

Collective variables and states for a bond exchange `A-B + C -> A-C + B`: states `{A bonded to B}` and `{A bonded to C}` defined by
distance cutoffs with hysteresis (`r_form < r_break`) so that flicker does not count as events; CV `s = d_AB - d_AC` as a first
choice, plus the A-B-C angle or a coordination number if the committor test fails. Committor test: from configurations
at `s ≈ s*` launch many short trajectories with fresh velocities; the fraction reaching product should be near 0.5 for a
good dividing surface; a broad or bimodal histogram means a missing coordinate (solvent, catalyst, neighbouring strand).

## 4. Force-dependent rates

Bell law (single barrier, constant distance to the transition state `x‡`, force `f` along the reaction coordinate):
`k(f) = k₀ exp(f x‡ / k_B T)`, so `τ(f) = τ₀ exp(-f x‡ / k_B T)`. In a network the force on a bond is the local tension, with a
distribution; `k_off` is then an average over that distribution. At high load the barrier position shifts and the law
overestimates the lowering [heuristic limit]. A stress-based form `τ(σ) = τ₀ exp(-σ V‡ / k_B T)` with an activation
volume `V‡` is the Eyring-type analogue used for stress-accelerated exchange in bulk rheology; treat `V‡` as a fit parameter.
Fit `ln τ` against `f` or `σ` over at least a decade of lifetimes and report the confidence interval of the slope.

## 5. Survival analysis with censoring

Bonds still intact when the run ends are right-censored; averaging only the observed lifetimes biases the lifetime short
(the rate high). Bonds already intact at the start have an unknown birth time (left-truncated: they are observed only because
they survived to `t = 0`). For an exponential lifetime the maximum-likelihood rate is `k̂ = n_events / Σ_i t_i`, with `t_i`
the time at risk of every bond (broken or censored), counted from the start of observation or from formation, whichever is
later (memoryless, so unknown age does not matter), and standard error `k̂ / √n_events`. For non-exponential lifetimes the
age of a bond present at `t = 0` is unknown and these bonds are length-biased toward long lifetimes: use bonds formed inside
the window, with right-censoring at the run end, in a Kaplan-Meier survival curve, and fit that (stretched exponential or a
two-component mixture) rather than the histogram of observed lifetimes. Lifetimes longer than the window are then not
resolved: run longer or report a lower bound.

```python
import numpy as np

rng = np.random.default_rng(11)
k_true, t_end, n = 0.02, 60.0, 400
life = rng.exponential(1 / k_true, n)
t_obs = np.minimum(life, t_end)                      # run ends at t_end: right-censored
event = life <= t_end
k_naive = 1 / t_obs[event].mean()                    # biased: ignores censored bonds
k_mle = event.sum() / t_obs.sum()                    # censored MLE
print("true %.4f  naive %.4f  MLE %.4f +- %.4f  (events %d/%d)"
      % (k_true, k_naive, k_mle, k_mle / np.sqrt(event.sum()), event.sum(), n))
```

## 6. Validate the sampler on a case with a known answer

Overdamped particle in `U(x) = ΔU (x² - 1)²`, `γ = 1`, `k_B T = 1`, `ΔU = 5`: exact rate from the first-passage
integral, Kramers estimate, and direct first-passage simulation. Run the FFS, TIS or WE implementation on this
problem first; its rate must match the exact value within error bars.

```python
import numpy as np

kT, gam, dU = 1.0, 1.0, 5.0
D = kT / gam
U = lambda x: dU * (x**2 - 1) ** 2
dUdx = lambda x: 4 * dU * x * (x**2 - 1)

# exact mean first-passage time from the left well bottom to the right well bottom (1-D quadrature)
z = np.linspace(-2.5, 1.0, 70001)
inner = np.cumsum(np.exp(-U(z) / kT)) * (z[1] - z[0])
outer = np.exp(U(z) / kT) * inner
i0, i1 = np.searchsorted(z, -1.0), np.searchsorted(z, 1.0)
mfpt = np.sum(outer[i0:i1]) * (z[1] - z[0]) / D
print("exact MFPT(-1 -> +1) = %.1f -> k = %.4f" % (mfpt, 1 / mfpt))

k_kr = np.sqrt(8 * dU * 4 * dU) / (2 * np.pi * gam) * np.exp(-dU / kT)   # U''(+-1) = 8 dU, U''(0) = -4 dU
print("Kramers k = %.4f (finite-barrier correction: about +10%% at dU = 5 kT)" % k_kr)

rng = np.random.default_rng(3)
n, dt = 1000, 0.002
x = np.full(n, -1.0); t_hit = np.full(n, np.nan); t = 0.0
alive = np.ones(n, bool)
while alive.any() and t < 600:
    x[alive] += -D / kT * dUdx(x[alive]) * dt + np.sqrt(2 * D * dt) * rng.standard_normal(alive.sum())
    t += dt
    hit = alive & (x >= 1.0)
    t_hit[hit] = t
    alive &= ~hit
m = np.nanmean(t_hit); se = np.nanstd(t_hit) / np.sqrt(np.sum(~np.isnan(t_hit)))
print("direct MFPT = %.1f +- %.1f (%d/%d absorbed)" % (m, se, np.sum(~np.isnan(t_hit)), n))
```

Expected: exact `k` near 0.027, Kramers near 0.030, direct MFPT near 36.

## 7. Pitfalls specific to networks

- One CV for many pathways: a bond can exchange through different partners; define the event by the connectivity
  change, not by one distance, and bin rates per pathway.
- Rates depend on the state definitions when the barrier is low; report the cutoffs and hysteresis used.
- A rate error of `δE` in the barrier changes the rate by `e^(δE/k_B T)`: a 1 kcal/mol error at 300 K is a factor of about 5.4.
  This is why force-field barrier validation matters (see `ml-force-fields`, `references/polymer-validation-traps.md`).
- Loading changes the rate and the pathway; a zero-stress `k_ex` cannot be reused in a sheared network without the
  force dependence of section 4.
- Time accounting in biased or accelerated schemes (infrequent metadynamics, parallel replica) must be reweighted; do not
  quote wall-clock or biased time as physical time.

See also: [vitrimer-bond-swap-simulation](../../vitrimer-bond-swap-simulation/SKILL.md) (choosing and checking the exchange model for bond-swap networks).
