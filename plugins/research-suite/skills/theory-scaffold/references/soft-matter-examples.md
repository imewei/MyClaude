# Soft-matter scaffolds: what to state first

For `T2_formalism.tex` step 1 ("Assumptions and framework") when the claim is about relaxation, aging, memory or learning in polymer networks, nanocomposites or other soft matter. Each scaffold gives the equations with their assumptions and the limits to check first. Detail, fitting and data handling live in the science suite: reach it through the hub named in each section, not by path. Symbols: β_K is the stretching exponent of a stretched exponential and c_sp is the speckle contrast, kept apart on purpose.

## 1. Relaxation claim (linear, non-aging)

- Boltzmann superposition: σ(t) = ∫ G(t − t′) γ̇(t′) dt′ over t′ ≤ t. Assumes linear response (confirm with a strain sweep), time-translation invariance (no aging during the measurement), isotropic incompressible shear.
- Generalised Maxwell: G(t) = G_e + Σ g_i exp(−t/τ_i), g_i ≥ 0. G_e = 0 for a liquid-like network and G_e > 0 for a solid-like one. Then G′(ω) = G_e + Σ g_i ω²τ_i²/(1 + ω²τ_i²) and G″(ω) = Σ g_i ωτ_i/(1 + ω²τ_i²).
- Stretched exponential φ(t) = exp[−(t/τ)^β_K], 0 < β_K ≤ 1, with mean time ⟨τ⟩ = (τ/β_K) Γ(1/β_K). It is a fit form: a value of β_K does not identify a mechanism. The inverse problem from G′, G″ to a spectrum or a mode count is ill-posed, so state the regularisation and the pre-registered criterion that compares the stretched exponential with the multi-mode fit.
- Associative or exchangeable-bond networks: state the bond lifetime τ_b apart from Rouse and entanglement times and say which side of τ_b the claim lives on. For times well below τ_b the bonds act as permanent crosslinks, so G(t) recovers the plateau; well above, the network flows.

Limits to check first:

- β_K → 1 gives a single exponential, ⟨τ⟩ → τ.
- Liquid-like network at ωτ_max ≪ 1: G′ → ω² Σ g_i τ_i² and G″ → ω Σ g_i τ_i (so η = Σ g_i τ_i).
- Plateau: an ideal affine network of strands at number density ν gives G_e ≈ ν k_B T, an order-of-magnitude check only; entanglements, loops and dangling ends move real networks away from it.
- Kramers–Kronig: G′ and G″ of a causal, linear, stable response determine each other. A violation signals nonlinearity, aging during the sweep, or an artifact. Also require the mutation number (the time one measurement takes divided by the time over which the modulus changes appreciably) to be much less than 1.
- Time–temperature superposition is a hypothesis to test, not a step: check that the phase angle against |G*| (a van Gurp–Palmen plot) from different temperatures falls on one curve before shifting. It tends to fail when two processes, such as bond exchange and segmental motion, have different temperature dependence (heuristic).
- Exchange-dominated flow often follows an Arrhenius form, τ_b = τ_0 exp(E_a / k_B T), with segmental motion adding non-Arrhenius behaviour near the glass transition (heuristic; test it on the data).

```python
# numpy and standard library only; run in this environment
import numpy as np
from math import gamma

def mean_tau(tau, beta_k):
    return tau / beta_k * gamma(1.0 / beta_k)

def mean_tau_numeric(tau, beta_k):
    s = np.linspace(-40.0, np.log(1e4 * tau), 200001)  # integrate in s = ln t
    t = np.exp(s)
    f = np.exp(-((t / tau) ** beta_k)) * t
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(s)))

for tau, beta_k in [(2.0, 0.5), (3.0, 0.8)]:
    assert abs(mean_tau(tau, beta_k) - mean_tau_numeric(tau, beta_k)) < 1e-4 * mean_tau(tau, beta_k)
assert mean_tau(1.7, 1.0) == 1.7  # beta_K = 1 recovers the single exponential

rng = np.random.default_rng(0)
g, tau = rng.uniform(0.5, 2.0, 5), np.logspace(-2, 1, 5)
w = 1e-4 / tau.max()  # terminal regime, liquid-like network (G_e = 0)
Gp = np.sum(g * (w * tau) ** 2 / (1 + (w * tau) ** 2))
Gpp = np.sum(g * (w * tau) / (1 + (w * tau) ** 2))
assert abs(Gp / (w**2 * np.sum(g * tau**2)) - 1) < 1e-6
assert abs(Gpp / (w * np.sum(g * tau)) - 1) < 1e-6
print("limit checks pass")
```

Hub for detail: `science-suite:continuum-mechanics-and-rheology` (then constitutive-equations, dma-rheology, transient-networks-and-can).

## 2. Aging claim

- Define waiting time t_w from the erase protocol. For an aging system the two-time function C(t_w + τ, t_w) depends on both arguments; stationarity means it depends on τ alone. State where t_w and τ sit relative to any equilibration time.
- Simple aging, τ_r(t_w) ∝ t_w^μ: μ ≈ 1 is called full aging and μ < 1 sub-aging. These are empirical forms, not universal laws. Report μ with an interval.
- XPCS two-time function: C(q, t_1, t_2) = ⟨I(q, t_1) I(q, t_2)⟩_pix / (⟨I(q, t_1)⟩_pix ⟨I(q, t_2)⟩_pix). A time-averaged g_2(q, τ) is meaningful only over a window where C depends on t_2 − t_1 alone.
- Siegert relation: g_2(q, τ) = 1 + c_sp |g_1(q, τ)|², with g_1 the normalised field correlation. Assumes fully developed (Gaussian) speckle, a constant contrast c_sp with 0 < c_sp ≤ 1, no static scattering or heterodyne mixing, and stationarity. With a static component the relation changes; say so. If decay at the shortest accessible delay is negligible, g_2(q, 0) − 1 estimates c_sp; calibrate c_sp on a static scatterer (the run-plan note `../../experiment-designer/references/in-situ-run-plan.md` calls the contrast beta and lists the stationarity checks).
- Kovacs protocol: quench to a temperature below the final one, hold until the property equals its equilibrium value at the final temperature, then jump up to the final temperature. A linear model with a fixed spectrum of two or more modes already produces the hump, and one mode gives none, so the hump shows more than one internal variable and not a nonlinear state memory; nonlinearity (structure-dependent relaxation times) changes its size and asymmetry. Compare the measured hump with the linear multi-mode prediction first.

```python
# numpy only; run in this environment
import numpy as np

def kovacs_delta(taus, w, T0=10.0, T1=0.0, T2=5.0, dt=1e-3, tmax=40.0):
    """Linear structural relaxation: mode i relaxes to w_i*T with time tau_i; delta = V - V_eq(T2)."""
    taus, w = np.asarray(taus), np.asarray(w)
    t = np.arange(1, int(tmax / dt) + 1) * dt
    decay = np.exp(-t[:, None] / taus)
    d1 = (w * T1 + (w * T0 - w * T1) * decay).sum(1) - w.sum() * T2  # hold at T1 after the quench
    t1 = t[int(np.argmax(d1 <= 0.0))]                                  # first time delta = 0
    x1 = w * T1 + (w * T0 - w * T1) * np.exp(-t1 / taus)
    d2 = (w * T2 + (x1 - w * T2) * decay).sum(1) - w.sum() * T2        # jump up to T2
    return t1, d2

t1, d = kovacs_delta([1.0, 100.0], [0.5, 0.5])
assert d.max() > 2.0                         # a hump of about 2.2 from a linear model
_, d_one = kovacs_delta([1.0], [1.0])
assert np.abs(d_one).max() < 0.01            # one mode: no hump (up to the time step)
print("kovacs check passes")
```

Limits to check first: the no-training arm reproduces pure aging; the erase protocol resets t_w to zero within tolerance; g_2 from a stationary window agrees with the time-averaged g_2 of a stationary reference sample.

Hubs for detail: `science-suite:statistical-physics-hub` (then glass-and-collective-dynamics) and `science-suite:science-hub` (then correlation-analysis, which routes to correlation-experimental-data).

## 3. Learning or adaptation claim

- Separate time scales: a fast response with time τ_resp and slow adaptation with time τ_adapt. The assumption ε = τ_resp / τ_adapt ≪ 1 justifies quasi-static response with slow plasticity. State ε with a measured estimate.
- State variables: slow tunable parameters θ (stiffnesses, bond or sticker populations, rest lengths) and fast variables x. Response: x* minimises an energy E(x; θ, u) for input u, or relaxes by stated dynamics. Plasticity: dθ/dt = F(θ, x, u). Say whether F is local (element e is updated from quantities at e only).
- Task loss J(θ) = ⟨‖y(u; θ) − y*(u)‖²⟩ over inputs. The conventional-optimisation reference minimises J over the same θ with the same bounds and conservation constraints; the learned θ need not match it, and the gap is a result to report.
- Dimensionless groups for the prototype sweeps: ε above; a Deborah number, the relaxation time over the observation time; the read time over the retention time; the nudge amplitude over the linear range; training dose over the dose that saturates the effect.

Limits to check first: with the learning rule off the model reduces to the no-training aging law; if y = y* for all inputs, state whether the update vanishes (a fixed point at J = 0) or not; θ stays inside its bounds.

Hubs for detail: `science-suite:statistical-physics-hub` (then physical-learning-systems) and `science-suite:nonlinear-dynamics` for slow-fast structure.

## 4. Prototype stack

JAX first: Diffrax for the fast relaxation and the slow dynamics, optax for the conventional-optimisation reference, Optimistix for relaxation fits, NumPyro with ArviZ diagnostics for uncertainty, explicit PRNG keys, a pinned environment. Julia alternative: SciML and Turing. See `science-suite:bayesian-inference` for the inference workflow.
