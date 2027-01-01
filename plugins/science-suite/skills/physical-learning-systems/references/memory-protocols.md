# Memory protocols: write, read, erase

Companion to `../SKILL.md`. Each section states the model or protocol, what is established, and a short run-tested example where numpy suffices. Examples use fixed seeds.

## 1. Return-point memory and Preisach hysterons

**Model.** Hysteron i has state s_i = ±1 and thresholds β_i ≤ α_i: it switches to +1 when the field H ≥ α_i and to −1 when H ≤ β_i, otherwise it keeps its state. The output is M = Σ_i w_i s_i. The response is rate independent.

**Properties.**
- *Wiping-out:* a new extremum beyond earlier extrema erases them. After H passes above all earlier maxima, the state no longer depends on the earlier history.
- *Congruency:* all minor loops between the same two extrema are congruent.
- A rate-independent scalar hysteresis operator has a Preisach representation if and only if it has both properties (Mayergoyz representation theorem).
- *Return-point memory (RPM):* after any sub-excursion inside [H_min, H_max], returning to a stored extremum restores the state exactly. The state stores the nested sequence of non-wiped extrema, a staircase in the (β, α) half-plane.
- Reversal-curve readout: reverse at H_r, then sweep H. For a true Preisach system, −½ ∂²M/∂H_r∂H is proportional to the hysteron density.

**Where it breaks.** Interactions between hysterons (one flip shifts another's thresholds) violate congruency and can violate RPM. Interacting-hysteron models give transient cycles, multi-period responses, and sequence-dependent readout. Established in models and simulation; experimental evidence is limited to a few mechanical systems. Amorphous solids show approximate RPM; the deviation is the information.

```python
import numpy as np

rng = np.random.default_rng(0)
N = 4000
ab = rng.uniform(-1, 1, (N, 2))
alpha, beta = ab.max(1), ab.min(1)            # beta <= alpha

def drive(extrema):
    s = -np.ones(N)                            # start from negative saturation
    for H in extrema:
        s[H >= alpha] = 1.0
        s[H <= beta] = -1.0
    return s

c1 = drive([0.8, -0.5, 0.3])                   # first visit to extremum C = 0.3
c2 = drive([0.8, -0.5, 0.3, -0.2, 0.3])        # sub-loop to D = -0.2, return to C
assert np.array_equal(c1, c2)                  # return-point memory
w = drive([0.8, -0.5, 0.3, 0.9])
assert np.array_equal(w, drive([0.9]))         # wiping-out
other = drive([0.8, -0.2, 0.3])                # same C, different history
assert not np.array_equal(c1, other)
print("M(C) same-history:", c1.mean(), c2.mean(), " other history:", other.mean())
```

## 2. Transient memory of a training amplitude

**Write.** N cycles of oscillatory shear (or strain/field) at amplitude γ_t, fixed rate and temperature.

**Read.** Starting from the trained state, apply cycles of rising amplitude γ_r (one or a few per step). Record the per-cycle irreversibility d(γ_r): distance between end-of-cycle configurations in consecutive cycles, change of stress at a fixed phase, or change of the scattering pattern. The memory appears as a change of slope in d(γ_r) near γ_r ≈ γ_t: cycles below γ_t are nearly reversible, cycles above produce rearrangements.

**Status.** Observed in cyclically sheared non-Brownian suspensions and in simulated amorphous solids. Related established result: below a critical amplitude a periodically sheared system reaches a reversible (periodic) state after a transient that lengthens on approaching the critical amplitude. Several amplitudes can be stored. In the sheared-suspension model of Keim and Nagel (2011), with noise added, without noise only one or two trained amplitudes survive at long times, while with noise multiple memories are retained; the experimental follow-up on sheared suspensions (Paulsen, Keim and Nagel, 2014) reports multiple transient memories. Ordering and cycle-count effects are system specific; measure the lifetime for the sample at hand.

**Pitfalls.**
- The sweep must pass γ_t to show the kink, and cycles at γ_r > γ_t overwrite the stored amplitude. Retrain or use a fresh sample for each read, and log the largest amplitude applied.
- Transient length depends on cycle count; report cycles per training amplitude.
- Compare with a naive sample and a sample trained at a different amplitude.

**Kink location with uncertainty.** Fit d(γ) = d₀ + b·max(0, γ − γ*) by scanning γ* (profile least squares) and bootstrapping over replicate sweeps.

```python
import numpy as np

rng = np.random.default_rng(1)
g = np.linspace(0.02, 0.20, 30)
true = dict(d0=0.01, b=1.5, gs=0.10)
reps = true["d0"] + true["b"] * np.maximum(0, g - true["gs"]) + 0.02 * rng.standard_normal((8, g.size))

def fit_kink(y, g, grid=np.linspace(0.04, 0.18, 141)):
    best = (np.inf, None)
    for gs in grid:
        X = np.column_stack([np.ones_like(g), np.maximum(0, g - gs)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = float(np.sum((y - X @ coef) ** 2))
        if r < best[0]:
            best = (r, gs)
    return best[1]

est = fit_kink(reps.mean(0), g)
boot = [fit_kink(reps[rng.integers(0, 8, 8)].mean(0), g) for _ in range(300)]
print(f"gamma* = {est:.3f} +/- {np.std(boot):.3f} (true {true['gs']})")
assert abs(est - true["gs"]) < 3 * np.std(boot) + 0.01
```

## 3. Kovacs memory

**Protocol (two-step, intermediate temperature).** Equilibrate at T₀. Quench to T₁ < T₀ and hold for a time t_w chosen so that the departure from equilibrium at the new target temperature T₂ (T₁ < T₂ < T₀) is exactly zero: δ(t_w) = 0, where δ = (V − V_eq(T₂))/V_eq(T₂). Jump to T₂ and record δ(t). Observable: volume, enthalpy, or for networks a modulus.

**Result.** δ starts at zero, rises to a maximum at t_max, then relaxes to zero. A single scalar vanishing does not mean equilibrium: the faster modes and the slower modes sit at different effective states. The effect needs at least two relaxation times; a single exponential gives δ ≡ 0.

**Linear (Boltzmann superposition) model.** With normalised relaxation function φ(t) and Δα the expansion-coefficient difference:

```text
δ(t) = Δα [ (T₀ − T₁) φ(t) − (T₂ − T₁) φ(t − t_w) ],   t ≥ t_w
(T₀ − T₁) φ(t_w) = (T₂ − T₁)                              (defines t_w)
```

If φ is a mixture of exponentials, δ(t) ≥ 0 for all t > t_w (log-convexity of φ). Quantitative asymmetry between up- and down-jumps and the dependence on jump size need a nonlinear model: Tool–Narayanaswamy–Moynihan makes the relaxation time depend on the fictive temperature T_fic, τ = A exp[xΔh*/(RT) + (1−x)Δh*/(R T_fic)], with nonlinearity parameter 0 < x ≤ 1 and activation enthalpy Δh*. Given the weights and times of φ, the linear model fixes the sign, existence and amplitude of the hump. A shift factor common to all modes (the TNM form) only rescales time for instantaneous temperature steps: it moves t_w and the peak time and makes up- and down-jumps differ in real-time shape, but leaves the hump height unchanged. Different heights need a mode-specific nonlinearity, a nonlinear equilibrium or readout, or finite-rate ramps.

**Status.** The hump is established in glassy polymers and other glasses (also reported in spin glasses and granular compaction). No verified report for covalent adaptable networks or vitrimers is known here; using the modulus as the observable there is a plausible test and an open question. The Kovacs model is linear, yet it passes the working test in `../SKILL.md`: the observable sits at its equilibrium value while the slow modes do not, so the instantaneous observable does not reveal the history.

```python
import numpy as np
from scipy.optimize import brentq

tau = np.logspace(-1, 3, 40)
phi = lambda t: np.mean(np.exp(-np.atleast_1d(t)[None, :] / tau[:, None]), axis=0)
T0, T1, Tf = 1.0, 0.0, 0.5                      # reduced temperatures, dalpha = 1
tw = brentq(lambda t: (T0 - T1) * phi(t)[0] - (Tf - T1), 1e-3, 1e5)
u = np.logspace(-2, 4, 400)
delta = (T0 - T1) * phi(tw + u) - (Tf - T1) * phi(u)
assert delta.min() > -1e-12 and delta.max() > 1e-3          # positive hump
print(f"t_w={tw:.2f}  hump={delta.max():.4f} at t={u[delta.argmax()]:.2f}")

tau1 = 10.0                                      # single exponential: no hump
tw1 = -tau1 * np.log((Tf - T1) / (T0 - T1))
d1 = (T0 - T1) * np.exp(-(tw1 + u) / tau1) - (Tf - T1) * np.exp(-u / tau1)
assert np.abs(d1).max() < 1e-12
```

## 4. Mullins softening as a maximum-extremum memory

**Protocol.** Stretch a filled elastomer to λ_m, unload, and reload. The reload curve is softer than the virgin curve for λ < λ_m and rejoins it at λ_m. Repeat with rising λ_m. The softening is anisotropic (largest along the earlier stretch direction) and recovers partly with heat, swelling, or long rest.

**Relation to RPM.** A Preisach system stores a nested sequence of extrema; the Mullins effect stores essentially one number, the largest prior extremum, plus incomplete recovery. Pseudo-elastic damage models multiply the stress by a variable that depends on the largest prior strain energy; the constitutive forms, the Payne effect, and filler-network mechanisms are in `science-suite:nanocomposites-and-adaptive-materials`. Precondition (three to five cycles to the maximum strain of interest) before any dynamic modulus measurement, or the first-cycle softening contaminates the result.

## 5. Aging, rejuvenation, and memory

The written variable is the waiting time t_w (or the thermal history). In spin glasses, temperature-cycling experiments show both rejuvenation at the new temperature and retained memory of the earlier one (established). Soft-matter analogues under mechanical history are an active research question. Waiting-time kinetics, two-time correlations, and rejuvenation protocols: `science-suite:glass-and-collective-dynamics`.

## 6. In situ scattering as a memory readout (hypotheses, not established)

- SAXS between consecutive cycles: reversible (affine) changes track the strain, irreversible changes accumulate per cycle. A change in per-cycle irreversibility near the training amplitude would mirror the mechanical kink.
- XPCS two-time map across a write/read sequence: read amplitudes above the stored amplitude should reset the aging clock (relaxation time drops back); below should not. Compute the map with `science-suite:correlation-experimental-data`.
- Control for beam damage with a dose series; polymer damage mimics rejuvenation.

## 7. Checklist

- [ ] Naive control and a control trained at another amplitude
- [ ] Write and read protocols differ; largest read amplitude logged
- [ ] Delay between write and read varied; lifetime fitted
- [ ] Instantaneous observables identical across compared preparations
- [ ] Temperature, rate, cycle count, and sample age recorded

See also: [interacting-hysteron-simulation](../../interacting-hysteron-simulation/SKILL.md) (interacting-hysteron ensembles, return-point-memory tests and state-transition graphs); [memory-variable-dynamics](../../memory-variable-dynamics/SKILL.md) (memory models as first-order ODEs, Kovacs and stiffness checks, identifying protocols).
