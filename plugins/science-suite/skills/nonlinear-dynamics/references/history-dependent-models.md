# History-Dependent Dynamical Models

Reference for **nonlinear-dynamics**. Models in which the response depends on past input through an internal state, a delay, or a hereditary kernel: hysteron (Preisach) models, internal-variable models for aging and structure recovery, delay models, and fractional-derivative models. Open this file when the question is "what dynamical model class produces this history dependence", before choosing a fitting or inference route. Experimental write/read protocols (memory readout, Mullins softening, transient memory in sheared systems) are in `physical-learning-systems/references/memory-protocols.md`; this file covers the model class, its tests and its identification.

## 1. Organising idea: memory is state

- **Exponential-sum kernel = internal variables.** A hereditary response `y(t) = sum_i a_i z_i(t)` with `z_i(t) = int_{-inf}^{t} exp(-(t-s)/tau_i) u(s) ds` is exactly `dz_i/dt = u - z_i/tau_i`. A generalised Maxwell (Prony) relaxation modulus `G(t) = G_inf + sum_i g_i exp(-t/tau_i)` is therefore `sigma = G_inf*gamma + sum_i sigma_i`, `d sigma_i/dt = g_i * dgamma/dt - sigma_i/tau_i`.
- **Erlang (gamma) distributed delay = ODE chain.** Kernel `K_n(s) = (n/tau)^n s^(n-1) exp(-n s/tau) / (n-1)!` (mean `tau`, variance `tau^2/n`) is a cascade of `n` first-order lags with time constant `tau/n`: `dz_1/dt = (n/tau)(u - z_1)`, `dz_j/dt = (n/tau)(z_{j-1} - z_j)`, output `z_n`. As `n -> infinity` it approaches a discrete delay `tau`.
- **Power-law kernel = continuum of modes.** `K(t) ~ t^(-alpha)`, `0 < alpha < 1`, is completely monotone, hence a positive mixture of exponentials, but no finite set of modes reproduces it at all times. In practice a log-spaced Prony series covers the measured window.
- **Consequence.** Express memory as extra ODE states whenever possible: ODE solvers, JAX/Diffrax gradients, SINDy and NumPyro all work on that form. Use a true DDE solver (Julia `DelayDiffEq.jl`: `DDEProblem`, `MethodOfSteps`) only for a pure lag.
- **Limit.** Memory whose rates depend on the state (aging, shear rejuvenation, bond kinetics under load) is not a convolution; superposition fails. Use internal-variable ODEs with state-dependent rates (section 4), not a kernel.

## 2. Decision guide

| Observation | Model class | Discriminating test |
|---|---|---|
| Loop persists as drive rate goes to 0; return-point memory | Hysteron / Preisach (rate-independent) | Sweep the rate over 2+ decades; area tends to a nonzero limit |
| Loop area proportional to rate | Viscous lag (linear or nonlinear internal variable), not hysteresis | Same test; area/rate tends to a constant |
| Response depends on waiting time `t_w`; step response differs after rest | Aging, state-variable model; not a linear time-invariant kernel | Repeat one step test after different `t_w` |
| Non-monotone recovery after a two-step protocol (Kovacs) | At least two internal variables, or a distribution of relaxation times | Run the Kovacs protocol (section 4) |
| `G'`, `G''` both `~ omega^alpha` with constant `tan(delta)` over many decades | Power-law relaxation: fractional or broad spectrum | Log-log slopes; check `tan(delta) = tan(pi alpha/2)` |
| Oscillation or instability from a lag in a feedback loop | Delay or distributed-delay model | Hopf onset versus lag (section 5) |

## 3. Hysteron and Preisach models (rate-independent memory)

**Relay.** A hysteron has thresholds `beta < alpha`. Its state `s` in `{-1, +1}` becomes `+1` when `u >= alpha`, becomes `-1` when `u <= beta`, and otherwise keeps its previous value. The **Preisach model** sums independent relays: `y(t) = double_integral_{alpha > beta} mu(alpha, beta) * s_{alpha,beta}[u](t) d alpha d beta`, with `mu >= 0`.

**Established properties of non-interacting hysterons.**
- Rate independence: `y` depends on the path of `u`, not on its speed.
- Wiping-out: a new extremum erases all earlier extrema it exceeds; only a decreasing-amplitude sequence of alternating extrema is stored.
- Congruency: all minor loops traversed between the same two reversal values have the same shape (are congruent). By the Mayergoyz representation theorem, wiping-out plus congruency characterise the classical Preisach model (for rate-independent scalar hysteresis, with technical conditions).
- Return-point memory (RPM): when `u` returns to a stored reversal value, the state equals the state at that earlier visit, so minor loops close. The stored memory is a **sequence of extrema**, not a set of patterns; do not equate it with Hopfield-style pattern capacity.

**Interacting hysterons.** Mean-field (moving) Preisach models and no-passing systems (ferromagnetic-type couplings) keep RPM but need not be congruent, so the classical Preisach identification above does not apply to them. Frustrated or mixed-sign interactions can break RPM and produce multi-cycle transients and multi-period responses under cyclic driving. Test RPM and congruency on the data; do not assume them. Multiple transient memories of trained amplitudes (Keim and Nagel 2011, a model of sheared non-Brownian suspensions, not a hysteron model) are a different mechanism from return-point memory: see `physical-learning-systems/references/memory-protocols.md`.

**Identification is linear in `mu`.** Discretise `mu` on a threshold grid. With `h_k(t) in {0, 1}` computed from the measured input path, `y(t) + 1 = sum_k w_k h_k(t)` (for a normalised mean output), `w_k >= 0`: a non-negative least-squares problem. The input must sweep reversal amplitudes across the whole threshold range (persistent excitation).

```python
import numpy as np
from scipy.optimize import nnls

rng = np.random.default_rng(0)
n = 400                                                  # true system: n independent relays
a, b = rng.normal(size=n), rng.normal(size=n); up, dn = np.maximum(a, b), np.minimum(a, b)

def relays(u, th_up, th_dn):                             # state history of relays, start all at -1
    s, out = -np.ones(th_up.size), []
    for x in u:
        s = np.where(x >= th_up, 1.0, np.where(x <= th_dn, -1.0, s)); out.append(s.copy())
    return np.array(out)

def reversals(k):                                        # random alternating extrema, ramped between
    pts = [-3.5]
    for h, l in zip(rng.uniform(0, 3.2, k), rng.uniform(-3.2, 0, k)): pts += [h, l]
    pts.append(3.5)
    return np.concatenate([np.linspace(p, q, 40, endpoint=False) for p, q in zip(pts[:-1], pts[1:])])

# (1) return-point memory: minor loop 1.5 -> 0.5 -> 1.5 closes; later reaching 3 wipes it out
path = np.concatenate([np.linspace(p, q, 200, endpoint=False) for p, q in zip([-4, 3, -1, 1.5, 0.5, 1.5], [3, -1, 1.5, 0.5, 1.5, 3])] + [[3.0]])
S = relays(path, up, dn)
print("RPM closes:", np.array_equal(S[600], S[1000]), "| wiped out at 3:", np.array_equal(S[-1], S[200]))

# (2) identify a discretised Preisach density from one random-reversal path, test on another
u_tr, u_te = reversals(40), reversals(40)
y_tr = relays(u_tr, up, dn).mean(1) + 0.01 * rng.standard_normal(u_tr.size); y_te = relays(u_te, up, dn).mean(1)
g = np.linspace(-3.5, 3.5, 25); pairs = [(x, y) for x in g for y in g if x > y]
tu, td = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
H = lambda u: (relays(u, tu, td) + 1) / 2
w, _ = nnls(H(u_tr), y_tr + 1.0)
print("held-out RMS %.3f, output range %.2f" % (np.sqrt(np.mean((H(u_te) @ w - 1.0 - y_te) ** 2)), np.ptp(y_te)))
```

Observed when run (numpy 2.5, scipy 1.18, seed 0, untuned): `RPM closes: True | wiped out at 3: True`; held-out RMS 0.052 on an output range 2.00 (25 grid points; 13 points gave 0.105). A squashed random-walk input that hovers near its saturation values and rarely reverses at mid-range amplitudes gave held-out RMS about 0.20 on range 1.4 for 13, 25 and 41 grid points: the error was set by excitation, not by grid size.

**Rate-independence test (do this before fitting a hysteron model).** Sweep a fold-type system and a linear lag at several rates and compare loop areas.

```python
import numpy as np
trap = getattr(np, "trapezoid", None) or np.trapz       # np.trapezoid needs numpy >= 2; np.trapz is gone in recent numpy

def loop_area(f, rate, x0, mu_max=1.0, dt=2e-3):        # explicit Euler along mu: -mu_max -> mu_max -> -mu_max
    n = int(2 * mu_max / rate / dt); mu = np.concatenate([np.linspace(-mu_max, mu_max, n), np.linspace(mu_max, -mu_max, n)])
    h = 2 * mu_max / (n - 1) / rate; x = np.empty(2 * n); x[0] = x0
    for i in range(2 * n - 1): x[i + 1] = x[i] + h * f(x[i], mu[i])
    return abs(trap(x, mu))                              # enclosed area

fold = lambda x, mu: mu + x - x**3                       # bistable for |mu| < 2/(3*sqrt(3)) = 0.385
lag = lambda x, mu: mu - x                               # linear lag, tau = 1
for rate in (0.1, 0.03, 0.01, 0.003):
    print(rate, round(loop_area(fold, rate, -1.32), 3), round(loop_area(lag, rate, -1.0), 4))
```

Observed with this snippet (an RK4 run agreed within 1 %): fold area 2.91, 2.14, 1.81, 1.64 and lag area 0.37, 0.117, 0.040, 0.012 for the four rates. The fold loop area tends to a nonzero limit (about 1.6 at the slowest rate shown, still decreasing); the lag area falls in proportion to the rate (`area/rate -> 4`). A loop that shrinks with rate is viscous, not hysteretic.

## 4. Internal-variable models for aging, thixotropy and structure recovery

**(a) Structure-parameter kinetics (thixotropy, shear rejuvenation, rest recovery).** `lambda` in `[0, 1]` is a scalar structure level (intact fraction of bonds or aggregates):

`d lambda/dt = k_b (1 - lambda) - k_d |gamma_dot| lambda`

- Steady state `lambda_ss = k_b / (k_b + k_d |gamma_dot|)`; relaxation rate `k_b + k_d |gamma_dot|`.
- **Identifiability.** The steady-state flow curve fixes only the ratio `k_d/k_b` (plus the closure `sigma(lambda, gamma_dot)`). The rates `k_b`, `k_d` need transients: rate steps, start-up, and rest recovery at `gamma_dot = 0` (recovery rate `k_b`).
- Assumptions: one scalar structure variable, first-order kinetics, build-up independent of flow, breakdown linear in rate. A rest-state breakdown rate `k_0` can be added (then `lambda_ss(0) = k_b/(k_b + k_0) < 1` and the rest-recovery rate is `k_b + k_0`); `constitutive-equations/references/history-dependent-models.md` carries that form together with stress closures. The stress closure `sigma = eta(lambda) * gamma_dot` (or an elastic term) is model-specific and must be chosen separately.

**(b) Reversible associations under load.** Bonded fraction `p`: `dp/dt = k_a (1 - p) - k_d(f) p`, with the Bell form `k_d(f) = k_d0 * exp(f * x_b / (k_B T))` (`f` force per bond, `x_b` distance to the transition state). Equilibrium `p = k_a/(k_a + k_d)`. This is the structure-kinetics equation with a force-activated breakdown rate. For the stress closure (sticky Rouse, Green-Tobolsky) use `transient-networks-and-can`.

**(c) Aging with a distribution of times (fictive temperature, TNM).** The Tool-Narayanaswamy-Moynihan form uses `tau(T, T_f) = tau_0 * exp[x*dh/(R*T) + (1-x)*dh/(R*T_f)]`, `0 < x <= 1`, reduced time `xi(t) = int dt'/tau`, and `T_f(t) = T(t) - int M(xi(t) - xi(t')) (dT/dt') dt'`, `M(xi) = exp(-xi^beta)`. Here `dh` is an apparent activation enthalpy and `beta < 1` encodes a spectrum of relaxation times.

**(d) Same structure elsewhere.** Rate-and-state friction has the state law `d theta/dt = 1 - V*theta/D_c` (build-up at unit rate, loss proportional to slip speed `V`) with `mu_f = mu_0 + a ln(V/V_0) + b ln(V_0 theta/D_c)`: logarithmic strengthening with rest time is the aging branch.

**Kovacs memory effect: why one internal variable is not enough.** Protocol: equilibrate at `T0`, quench to `T1`, hold until the volume deviation `delta` equals its equilibrium value at an intermediate `T2` (`T1 < T2 < T0`), then jump to `T2`. If a single variable obeyed `d delta/dt = F(delta, T)` with `F(delta_eq(T2), T2) = 0`, then `delta = delta_eq(T2)` would be a fixed point and nothing would happen. Experiments show a non-monotone hump, so the state has at least two components. Two linear modes already do it:

```python
import numpy as np
from scipy.optimize import brentq

c, tau = np.array([1.0, 1.0]), np.array([1.0, 100.0])  # fast and slow mode, equal strength (arbitrary units)
T0, T1, T2 = 1.0, -1.0, 0.0
d_eq = lambda T: c * T                                  # per-mode equilibrium deviation
hold = lambda t1: d_eq(T1) + (d_eq(T0) - d_eq(T1)) * np.exp(-t1 / tau)
t1 = brentq(lambda t: hold(t).sum() - d_eq(T2).sum(), 1e-3, 1e3)       # total deviation equals its T2 value
s = np.logspace(-2, 3, 400)
d = (d_eq(T2) + (hold(t1) - d_eq(T2)) * np.exp(-s[:, None] / tau)).sum(1)
print("t1 = %.2f, hump max %.3f at s = %.2f, final %.1e" % (t1, d.max(), s[d.argmax()], d[-1]))
```

Observed: `t1 = 3.40`, hump maximum 0.882 at `s = 4.67`, decaying to about 4e-5 by `s = 1000`. Real glasses additionally need `tau(T, state)` (section 4c), which changes the numbers, not the logic. A hump shows that the state has more than one internal variable; it does not count them.

## 5. Delay and distributed-delay models

- **Pure delay.** `x_dot = f(x(t), x(t - tau))` has an infinite-dimensional state (the history on `[t - tau, t]`) and needs an initial function. For `x_dot = -b x(t - tau)` the zero solution is asymptotically stable iff `0 < b*tau < pi/2`; at `b*tau = pi/2` a Hopf bifurcation occurs with angular frequency `pi/(2*tau)`.
- **Fading memory is not a delay.** A passive viscoelastic network forgets through decaying kernels (section 1), not through a lagged copy of its past. Use delays for feedback with latency, such as a responsive material whose actuation lags its sensing.
- **Distributed delay with an exponential or Erlang kernel** is an ODE system (section 1); prefer it in JAX pipelines. Do not assume a JAX library has native DDE support unless you have checked the installed version [verify].

## 6. Fractional-derivative models and relaxation-time distributions

- **Springpot.** `sigma = c * D^alpha gamma` (Caputo derivative, `0 < alpha < 1`, `c` in Pa*s^alpha). Relaxation modulus `G(t) = c t^(-alpha) / Gamma(1 - alpha)`; `G*(omega) = c (i omega)^alpha`, so `G' = c omega^alpha cos(pi alpha/2)`, `G'' = c omega^alpha sin(pi alpha/2)`, `tan(delta) = tan(pi alpha/2)` independent of frequency.
- **Fractional Maxwell** (spring `E` in series with a springpot): `G(t) = E * E_alpha(-(t/tau_a)^alpha)`, `tau_a = (c/E)^(1/alpha)`, where `E_alpha` is the one-parameter Mittag-Leffler function.
- **It is a relaxation spectrum.** For `0 < alpha < 1`: `E_alpha(-t^alpha) = int_0^inf exp(-r t) K_alpha(r) dr` with `K_alpha(r) = (sin(alpha pi)/pi) * r^(alpha-1) / (r^(2 alpha) + 2 r^alpha cos(alpha pi) + 1) >= 0` (checked numerically here to 6 digits at `alpha` = 0.3, 0.5, 0.8 and `t` = 0.1 to 2). A fractional model is a particular broad positive spectrum with two shape parameters.
- **Stretched exponential.** `phi(t) = exp(-(t/tau)^beta)` is completely monotone for `0 < beta <= 1` (a positive spectrum) and is not for `beta > 1`. Mean relaxation time `<tau> = (tau/beta) * Gamma(1/beta)` (checked numerically: 1.5046 for `beta = 0.6`, `tau = 1`). Compressed forms `beta > 1`, seen in some scattering correlation functions, are not relaxation spectra.
- **Finite-window equivalence (heuristic, measured here).** `exp(-t^0.6)` on a log-spaced grid with 0.5 % additive noise (sd 0.005), best of 20 random multistarts, free-weight and free-time sums of exponentials: on a 2-decade window the rms residual was 0.031, 0.0069, 0.0049, 0.0045 for 1, 2, 3, 4 modes; on 4 decades 0.041, 0.010, 0.0053, 0.0046. So three modes sit at the noise floor on 2 decades and three to four on 4 decades; stretched-exponential and few-mode fits cannot be separated by fit quality alone inside such a window. They differ outside it.
- **Choose by purpose.** Fractional or stretched forms: compact frequency-domain description, few parameters. Prony / internal variables: time-domain simulation, nonlinear coupling, JAX gradients, SINDy. As linear-viscoelastic kernels all of these are time-translation invariant and cannot describe aging (parameters drift with `t_w`); aging needs state-dependent rates (section 4).

## 7. Pitfalls

| Pitfall | Consequence | Fix |
|---|---|---|
| One sweep rate | Cannot separate hysteresis from viscous lag | Rate series over 2+ decades |
| Probe amplitude comparable to the writing amplitude | Read-out erases the memory it measures | Probe with amplitude well below the training amplitude; check repeatability |
| Fitting `beta` or `alpha` as a physical constant | Window artefact when the spectrum is broader than the window | Report the window; compare with a few-mode fit |
| Linear-kernel fit to aging data | Parameters drift with `t_w` | Test time-translation invariance first |
| Preisach fit to input that rarely reverses | Density unidentified in unexcited cells | Random-reversal protocol spanning the threshold range |
| Equating Preisach memory with network capacity | Wrong capacity statements | Preisach stores a nested extremum sequence |

## Related skills

`equation-discovery` (identifying these laws from data), `bayesian-inference` (parameter posteriors), `network-coupled-dynamics` (adaptive edges), `transient-networks-and-can` and `constitutive-equations` (stress closures, Prony fits), `glass-and-collective-dynamics` (aging physics), `physical-learning-systems` (training protocols).

See also: [interacting-hysteron-simulation](../../interacting-hysteron-simulation/SKILL.md) (interacting-hysteron ensembles, return-point-memory tests and state-transition graphs); [memory-variable-dynamics](../../memory-variable-dynamics/SKILL.md) (memory models as first-order ODEs, Kovacs and stiffness checks, identifying protocols).
