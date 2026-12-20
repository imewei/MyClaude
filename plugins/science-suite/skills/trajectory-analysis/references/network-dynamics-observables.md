# Network dynamics observables: bond lifetimes, stress relaxation, spectra, aging, LAOS

Open this file when analysing a bead-spring or atomistic network trajectory for bond lifetimes and partner exchange,
the relaxation modulus and its spectrum, waiting-time dependence, or oscillatory-shear harmonics. Simulation protocols:
`md-simulation-setup` (`references/nonequilibrium-protocols.md`). Spectrum inversion theory and constitutive fits:
`constitutive-equations`, `dma-rheology`. Aging theory: `glass-and-collective-dynamics`.

## 1. Bond lifetime, partner exchange, stress relaxation are different times

Let `h_ij(t) ∈ {0,1}` mark that pair `(i,j)` is bonded (define it per pair, with identity). Use a bond criterion with hysteresis
(`r < r_form` to form, `r > r_break` to break, `r_form < r_break`) so thermal flicker does not count as events; report the cutoffs and
test the sensitivity of the lifetime to them. Frame spacing must be much smaller than the shortest lifetime of interest.

- Intermittent autocorrelation `C_I(t) = ⟨h(0) h(t)⟩ / ⟨h⟩`: probability that a pair bonded at 0 is bonded at `t`, whatever happened in
  between (rebinding of the same partner counts).
- Continuous autocorrelation `C_C(t) = ⟨h(0) H(0,t)⟩ / ⟨h⟩`, with `H(0,t) = 1` only if the pair stayed bonded throughout `[0,t]`.
  Its integral or exponential decay time is the first-passage bond lifetime `τ_C`.
- Two-state check (rates `k_off`: bonded to free, `k_on`: free to bonded; `p = k_on/(k_on + k_off)`):
  `C_I = p + (1 − p) e^(−(k_on + k_off) t)`, `C_C = e^(−k_off t)`.
- Partner-exchange function: the probability that a bonded end at time `t` is attached to the same partner as at time 0
  (including through intermediate unbinding). It decays on `τ_ex ≥ τ_C`.
- Stress relaxation time `τ_s` comes from `G(t)` (section 2). The three times are different in general: `τ_s` depends on strand
  length, stickers per strand, and the probability of rebinding the same partner. Compare empirically; do not equate them.
- Bonds intact at the end of a run are right-censored and bonds intact at the start are left-truncated; use the censored maximum-likelihood rate
  `k̂ = n_events / Σ t_at_risk` (see `rare-events-sampling`, `references/bond-exchange-and-rearrangement-events.md`).

## 2. Stress autocorrelation, relaxation modulus, spectrum

- Liquid (`⟨σ_xy⟩ = 0`, complete relaxation): `G(t) = (V/k_B T) ⟨σ_xy(t) σ_xy(0)⟩`, with `σ_xy` the intensive stress component
  (kinetic plus virial; all bonded and non-bonded contributions). Average over the five independent components of the traceless
  symmetric stress tensor for isotropic systems: `σ_xy`, `σ_xz`, `σ_yz`, `(σ_xx − σ_yy)/2` and one orthogonal normal combination,
  e.g. `(σ_xx + σ_yy − 2σ_zz)/(2√3)`. Both normal combinations have the same variance as `σ_xy` (isotropic deviatoric
  identity), so the five are equally weighted. Output the stress every step or every few steps, since it fluctuates on the shortest
  time of the model; use a multi-tau or FFT correlator.
- Statistical noise at long `t` does not decay while `G` does: truncate where `G` (liquid) or `C` (solid, below) is within about 3
  standard errors of zero, average over many replicas, and prefer fitting a multi-mode model to integrating a noisy tail.
- Solid, permanent or slowly exchanging network, fixed-strain NVT ensemble: the connected autocorrelation
  `C(t) = (V/k_B T) ⟨δσ_xy(t) δσ_xy(0)⟩` decays to 0. The modulus is `G(t) = G_eq + C(t)` with `G_eq = μ_A − μ_F`
  (affine part minus the stress-fluctuation term, the latter per quenched configuration, then averaged over configurations);
  `G = C` holds only in a liquid. Fit `G_eq + Σ_i g_i e^(−t/τ_i)` to `G`, never to the raw uncentred autocorrelation, which plateaus at
  the quenched-stress variance, not at `G_eq`. `∫G dt` diverges, so `η` is not defined on that timescale. Definitions and the ensemble
  caveat: `non-equilibrium-theory`, `references/dissipation-and-fluctuation-relations.md` (Green-Kubo section). The independent check
  of `G_eq` is `G'(ω → 0)` from small-amplitude oscillatory runs, or a quasi-static small-strain deformation.
- Frequency domain from a multi-mode fit: `G'(ω) = G_eq + Σ g_i ω²τ_i²/(1 + ω²τ_i²)`, `G''(ω) = Σ g_i ωτ_i/(1 + ω²τ_i²)`.
  Numerical transform of noisy data: `G'(ω) = G_eq + ω ∫₀^∞ (G − G_eq) sin ωt dt`, `G''(ω) = ω ∫₀^∞ (G − G_eq) cos ωt dt`
  (for a liquid `G_eq = 0`); high-`ω` truncation and low-`ω` noise limit the usable window.
- Relaxation spectrum: `G(t) = G_eq + ∫ H(τ) e^(−t/τ) d ln τ`. Inversion is ill-posed: use non-negative least squares on a
  log-spaced `τ` grid with a smoothness penalty, choose the penalty by cross-validation or an L-curve, and bootstrap over
  replicas. Features narrower than about one decade in `τ` are not resolvable [heuristic].
- Stretched exponential: `G(t) = G₁ exp[−(t/τ_K)^β]`, mean relaxation time `⟨τ⟩ = (τ_K/β) Γ(1/β)`. `τ_K` and `β` are strongly
  correlated; report both with uncertainty from a bootstrap over replicas, state the fit window (need at least two decades of
  decay), and compare with a two-exponential model before attaching a physical meaning to `β`. Bootstrap over replicas captures
  statistical error only; it misses model error and window truncation.

## 3. Waiting-time dependence (aging)

Compute two-time functions with the origin at `t_w` (fixed), average over replicas and over the `q`-shell or particles, never
over time origins. Extract `τ_α(t_w)` and the exponent `μ` from `τ_α ∝ t_w^μ`; test a collapse `C(t_w, t_w + τ) = 𝒞(τ/t_w^μ)`.
`μ ≈ 1` is called simple aging, `μ < 1` sub-aging [phenomenology; not a universal law]. A plateau of `τ_α` at long `t_w` marks
equilibrium. For scattering-function versions use `references/scattering-from-trajectories.md`.

## 4. LAOS: harmonics and dissipated work

For strain `γ = γ₀ sin ωt`, steady-state stress over an integer number of cycles:
`σ(t) = γ₀ Σ_{n odd} [G'_n sin nωt + G''_n cos nωt]`. Project: `G'_n = (2/(γ₀ T_tot)) ∫ σ sin nωt dt`,
`G''_n = (2/(γ₀ T_tot)) ∫ σ cos nωt dt`. The ratio `|σ₃|/|σ₁|` measures nonlinearity (a value above about 0.01-0.05 means the
response is no longer linear [heuristic]). Dissipated work per unit volume per cycle: `∮ σ dγ = π γ₀² G''_1`, exactly, for sinusoidal strain.

## 5. Return-point and training read-out observables

Stroboscopic irreversibility `Δ_k = ⟨|r_i(kT) − r_i((k−1)T)|²⟩` (strain-matched frames, non-affine part), per-cycle dissipated work,
and `G'`, `G''` of the trained state versus an aging control. Read memory as a feature in `Δ` or `w_cyc` versus probe amplitude near the
training amplitude; the feature is reported in several amorphous systems and is not universal.

## 6. Run-checked example (numpy and scipy, seeded)

```python
import numpy as np
from scipy.optimize import nnls, curve_fit
from scipy.special import gamma as Gam

rng = np.random.default_rng(7)

# (1) bond autocorrelations of a two-state bond (rates per unit time), discrete-time Markov chain
k_off, k_on, dt, n_b, n_t = 0.05, 0.20, 0.1, 4000, 800
h = np.empty((n_t, n_b), bool)
h[0] = rng.random(n_b) < k_on / (k_on + k_off)
for i in range(1, n_t):
    u = rng.random(n_b)
    h[i] = np.where(h[i - 1], u > k_off * dt, u < k_on * dt)
lags = np.array([0, 50, 100, 200, 400])
p = h.mean()
C_int = np.array([np.mean(h[: n_t - l] & h[l:]) / p for l in lags])
def cont(l, origins=(0, 100, 200)):                       # continuous: stays bonded on [t0, t0 + l]
    stay = [np.logical_and.reduce(h[t0 : t0 + l + 1], axis=0)[h[t0]] for t0 in origins]
    return np.mean(np.concatenate(stay))
C_con = np.array([cont(l) for l in lags])
t = lags * dt
print("intermittent sim", C_int.round(3), "theory", (p + (1 - p) * np.exp(-(k_on + k_off) * t)).round(3))
print("continuous   sim", C_con.round(3), "theory", np.exp(-k_off * t).round(3))

# (2) relaxation spectrum: NNLS on a log-spaced tau grid with a second-difference smoothness penalty
tt = np.logspace(-2, 3, 120)
G_obs = (2.0 * np.exp(-tt / 0.5) + 1.0 * np.exp(-tt / 40.0)) * (1 + 0.01 * rng.standard_normal(tt.size))
tau = np.logspace(-2.5, 3.5, 60)
A = np.exp(-tt[:, None] / tau[None, :]) / G_obs[:, None]           # relative-error weighting
D2 = np.diff(np.eye(tau.size), 2, axis=0)
g, _ = nnls(np.vstack([A, 1e-2 * D2]), np.concatenate([np.ones(tt.size), np.zeros(D2.shape[0])]))
print("sum g = %.2f (G(0) = 3); weight tau<5: %.2f (true 2), tau>=5: %.2f (true 1)" % (g.sum(), g[tau < 5].sum(), g[tau >= 5].sum()))

# (3) LAOS harmonics by projection over an integer number of cycles
w, g0, n_cyc, n_pc = 1.0, 0.5, 4, 256
tl = np.arange(n_cyc * n_pc) * (2 * np.pi / w / n_pc)
sig = g0 * (1.2 * np.sin(w * tl) + 0.7 * np.cos(w * tl) - 0.15 * np.sin(3 * w * tl) + 0.05 * np.cos(3 * w * tl))
sig += 0.02 * rng.standard_normal(tl.size)
for n in (1, 3):
    gp = 2 / (g0 * tl.size) * np.sum(sig * np.sin(n * w * tl)); gpp = 2 / (g0 * tl.size) * np.sum(sig * np.cos(n * w * tl))
    print("n=%d  G'_n = %.3f  G''_n = %.3f   (true %s)" % (n, gp, gpp, "1.2, 0.7" if n == 1 else "-0.15, 0.05"))

# (4) stretched-exponential fit, bootstrap over replicas
tk = np.logspace(-1, 2, 40)
kww = lambda t, A0, tau0, beta: A0 * np.exp(-(t / tau0) ** beta)
reps = np.array([kww(tk, 1.0, 5.0, 0.6) + 0.03 * rng.standard_normal(tk.size) for _ in range(12)])
est = []
for _ in range(200):
    idx = rng.integers(0, reps.shape[0], reps.shape[0])
    (a, ta, be), _ = curve_fit(kww, tk, reps[idx].mean(0), p0=(1, 3, 0.8), bounds=([0.5, 0.1, 0.2], [1.5, 1e3, 1.0]))
    est.append((ta, be, ta / be * Gam(1 / be)))
est = np.array(est)
print("tau_K %.2f +- %.2f, beta %.3f +- %.3f, <tau> %.1f +- %.1f (true 5, 0.6, %.1f); corr(tau_K, beta) = %.2f"
      % (est[:, 0].mean(), est[:, 0].std(), est[:, 1].mean(), est[:, 1].std(), est[:, 2].mean(), est[:, 2].std(),
         5 / 0.6 * Gam(1 / 0.6), np.corrcoef(est[:, 0], est[:, 1])[0, 1]))
```

Expected: the intermittent and continuous correlations agree with theory to about 0.02; the spectrum puts about 2 and 1 of the total
weight on the fast and slow modes (smoothing spreads the weight over neighbouring `τ`); `G'_1, G''_1` near 1.2, 0.7; the stretched fit
recovers `τ_K ≈ 5`, `β ≈ 0.6` with a `τ_K`-`β` correlation of about +0.8.
