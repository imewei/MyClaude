---
name: memory-variable-dynamics
disable-model-invocation: true
description: "Workflow for dynamical models of history-dependent materials with memory (internal-state) variables: choosing between an internal-variable ODE (structure parameter, fictive temperature, damage, rate-and-state), a hereditary integral, a fractional kernel and a hysteron model; writing each as a first-order system for Diffrax or DifferentialEquations.jl; the exact Prony-to-ODE equivalence; where nonlinearity enters; stiffness; which protocol excites which variable. Use for \"which memory model\", \"Prony series as ODEs\", \"Kovacs hump\", \"fits one protocol but not the next\". Model catalogue: nonlinear-dynamics; SINDy: equation-discovery; write/read protocols: physical-learning-systems."
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Memory-Variable Dynamics

Workflow layer for models whose memory is carried by internal variables: pick the class, write it as a first-order system, check it against an exact limit, identify it from protocols, avoid the usual mistakes. The catalogue (hysteron, structure kinetics, TNM, delay, fractional) is [history-dependent-models](../nonlinear-dynamics/references/history-dependent-models.md) under hub `science-suite:nonlinear-dynamics`; stress closures are in [constitutive closures](../constitutive-equations/references/history-dependent-models.md). This skill does not repeat either.

## Expert Agent

- **`nonlinear-dynamics-expert`** — state-space form, stiffness, identification.
- **`continuum-mechanics-engineer`** — stress closures and relaxation spectra.

## Scope Boundary

Covered: model choice, first-order form, exact limits, solver choice, identification design. Elsewhere: writing and reading memory in a sample ([physical-learning-systems](../physical-learning-systems/SKILL.md), protocols in [memory-protocols](../physical-learning-systems/references/memory-protocols.md)); aging kinetics and t_w scaling ([glass-and-collective-dynamics](../glass-and-collective-dynamics/SKILL.md)); SINDy libraries ([equation-discovery](../equation-discovery/SKILL.md)); whether fitted parameters are determined ([parameter-identifiability](../parameter-identifiability/SKILL.md)).

## Choose the class

Four tests on one sample, cheapest first. (1) Rate series over 2+ decades: loop area tends to a nonzero limit, hysteron; it vanishes with rate, viscous. (2) Halve the input amplitude: normalised response unchanged, linear. (3) Repeat one step after different rest ages: unchanged, time-translation invariant. (4) Two-step Kovacs protocol: a non-monotone return needs two or more variables with distinct rates.

| Outcome | Class | State carried |
|---|---|---|
| Linear, invariant | Prony modes (the hereditary integral is the same object); fractional or stretched (β ≤ 1) forms are log-spaced Prony; a compressed form (β > 1, common in XPCS of arrested gels) has no Prony series with g_i ≥ 0 | `σ_i` or `q_i`, N modes |
| Small probe, not invariant | Aging: slow state set by the protocol, fast modes probe it | slow `z` with rates `1/τ_i(z)` |
| Nonlinear, invariant | Structure `λ`, damage `D`, nonlinear closure `σ(z, γ̇)` | `λ`, `D` |
| Nonlinear, not invariant | Fictive temperature (TNM-type), rate-and-state | modes `δ_i` with shift `Θ(T, T_f)`; `θ` |
| Rate-independent loop | Hysteron array | `s_k ∈ {±1}`, update map, not an ODE |

By purpose: simulate or differentiate in JAX or Julia, use ODE states; compact frequency-domain summary, a fractional form, then convert to modes for the time domain. Do not evaluate the convolution inside a fit loop (cost O(n²) in samples against O(nN) for N modes).

## Prony series = linear ODEs (exact)

For `G(t) = G_∞ + Σ g_i e^(−t/τ_i)`, any strain history of bounded variation gives `σ = G_∞ γ + Σ σ_i` with `σ_i' = g_i γ' − σ_i/τ_i`; a strain step Δγ is an impulse, `σ_i += g_i Δγ`. Initial state: `σ_i(t0) = 0` only after a rest at constant strain much longer than `τ_max`; otherwise N unknowns. Measured strain without differentiation: `q_i' = (γ − q_i)/τ_i`, `σ_i = g_i (γ − q_i)`, `q_i(t0) = γ(t0)` at rest. Piecewise-linear input has an exact update `σ_i ← e^(−h/τ_i) σ_i + g_i τ_i (1 − e^(−h/τ_i)) Δγ/h`, with no stiffness limit.

```python
import numpy as np
from scipy.integrate import quad, solve_ivp

rng = np.random.default_rng(0)
tau = np.logspace(-1, 2, 4); g = rng.uniform(0.3, 1.0, 4); g_inf = 0.5   # G(t) = g_inf + sum g_i exp(-t/tau_i)
amp, om, ph = 0.3, 2.0, 0.7
gam = lambda t: amp * (np.sin(om * t + ph) - np.sin(ph))                 # smooth history, gamma(0) = 0
rate = lambda t: amp * om * np.cos(om * t + ph)
G = lambda t: g_inf + np.sum(g * np.exp(-t / tau))
t = np.linspace(0.5, 20, 40)
hered = np.array([quad(lambda s: G(tt - s) * rate(s), 0, tt, epsabs=1e-12, epsrel=1e-12)[0] for tt in t])  # Boltzmann integral
ode = solve_ivp(lambda tt, s: g * rate(tt) - s / tau, (0, 20), np.zeros(4), t_eval=t, rtol=1e-11, atol=1e-13)  # N linear ODEs
sigma = g_inf * gam(t) + ode.y.sum(0)
err = np.max(np.abs(sigma - hered)) / np.max(np.abs(hered))
print(f"max relative difference {err:.1e}")
assert err < 1e-8
```

Measured (`scripts/memory_variable_checks.py`, 5 modes, smooth history plus a step): below 1e-12 relative for both forms; dropping the impulse term gives 0.16. A power law is a continuum of modes: `G = c t^(−α)/Γ(1−α)` is `g_k = A r_k^α Δ`, `τ_k = 1/r_k`, `A = c sin(πα)/π`, `Δ = Δln r`; add the dropped slow tail `A (r_min e^(−Δ/2))^α/α` to `G_∞` (3 modes per decade over 8 decades, α = 0.5, t in [0.01, 100]: error 8e-4, against 9e-2 without it).

## Where nonlinearity enters

- **Rates** `1/τ_i(state, input)`: aging, fictive temperature, flow-induced breakdown. Superposition and time-translation invariance fail and the Prony equivalence no longer applies.
- **Closure** `σ(z, γ̇)`: kinetics stay as written; amplitude dependence sits in a static map, so linear modes keep their `τ_i`.
- **Ratchets and switches**: damage `D' ≥ 0`, maximum-strain memory, hysterons. Non-smooth: restart at events; the gradient with respect to a threshold is zero almost everywhere, so fit weights on a threshold grid (NNLS).

**Kovacs hump.** It needs a spread of relaxation times, and nonlinearity does not create it; nonlinearity only reshapes it. Asserted for τ = 1, 100, equal weights, `T0, T1, T2 = 1, −1, 0`: one mode gives zero for any rate law, because `δ_eq(T2)` is a fixed point. Two modes give a non-negative hump (a mixture of exponentials is log-convex), height 0.030, 0.23, 0.44 for τ ratio 2, 10, 100. For instantaneous temperature steps, a structure-dependent τ shared by all modes only changes the clock: against reduced time `ξ = ∫dt/Θ` the response equals the linear one to better than 1e-8, so the height is the linear one, while `t1` (3.40 to 4.09), the peak time and the mirror and amplitude symmetries move in real time. This needs four conditions: one shift factor for all modes, piecewise-constant temperature, a switch made on a state condition, linear equilibrium and readout. A finite-rate quench (ramp of duration 2, a = 2) breaks it: height 0.4364 against 0.4398 for the linear model. The height changes for mode-specific nonlinearity (0.425; 0.454 mirrored; 0.407 at doubled amplitude; linear 0.441); a nonlinear equilibrium or output map was not tested. Details: `references/kovacs-and-nonlinearity.md`.

## Time-scale separation and stiffness

An explicit solver is limited by `τ_min` for stability, not accuracy: τ from 1e-3 to 10 over a window of 10 at rtol 1e-6 took 22,910 RK45 evaluations against 1,673 for Radau. Use an implicit solver (Diffrax `Kvaerno5`; DifferentialEquations.jl `Rodas5P`, `KenCarp4`) or the exact update above. Diffrax `max_steps` defaults to 4096; raise it for long windows. Restart at input jumps. A mode with `τ_i` far below the protocol time scale is slaved, `σ_i ≈ g_i τ_i γ'`, so only the product is identifiable (checked: 1.0045); far above the window, `σ_i ≈ g_i γ`, so only `g_i`. Eliminate such modes rather than integrate them.

## Identify from protocols

| Protocol | Excites | Fixes |
|---|---|---|
| Small-amplitude frequency sweep | linear modes with `1/τ` inside the band | `G_∞`, `g_i`, `τ_i` in the window |
| Step strain, relaxation | linear modes; amplitude series gives the closure | same, plus nonlinearity |
| Rate steps, start-up | structure breakdown `k_d` | `k_d`, `k_b` from rate against `γ̇` |
| Rest after pre-shear, several rests | build-up, aging | `k_b`, recovery law |
| Waiting-time series | slow variable | age dependence of the rates |
| Kovacs two-step | number and spread of modes | not individual amplitudes |
| Reversal sequences | hysterons | threshold density |

Fit on one protocol, validate on another (rate, amplitude or age), not on a held-out segment. Prepare the initial state by a logged rest or fit it. Merge modes with equal `τ`; sort `τ` to remove permutation. Mode count and regularised spectra: [relaxation-spectrum-inference](../relaxation-spectrum-inference/SKILL.md). For SINDy, memory features and library design see [history-dependent-sindy](../equation-discovery/references/history-dependent-sindy.md); the internal variable must be measured or reconstructed.

## Pitfalls

| Pitfall | Check or fix |
|---|---|
| Aging read as memory | A monotone drift with age is not memory: write, read and erase must differ, with a control aged equally without the write |
| Fit passes one protocol, fails the next | A variable or nonlinearity is missing. A one-mode fit of a two-mode relaxation sat at the noise floor and missed a start-up by 83 %; hold out a protocol |
| Unreachable states | Bounded input and finite time reach part of state space; unvisited regions leave parameters free; keep `λ ∈ [0, 1]`, `g_i ≥ 0`; log `t1` |
| Unknown initial `σ_i` | Rest the sample or fit N initial values |
| Step smeared by the controller | Restart or `jump_ts` at every input jump |
| Counting variables from a hump | A hump needs two or more; it does not count them |

## Further reading in this skill

- `references/first-order-forms.md` — equations, initial conditions and Diffrax and Julia sketches per class. Open before coding a model.
- `references/kovacs-and-nonlinearity.md` — derivation of the hump, the clock result, the mode-wise variant. Open before claiming a nonlinear effect.
- `references/identification-protocols.md` — design of the protocol series and the validation split. Open before planning experiments.
- `scripts/memory_variable_checks.py` — all asserted numbers above; run `python3 -B scripts/memory_variable_checks.py` (about 6 s).
