# SINDy for History-Dependent Laws

`--mode deep` content for **equation-discovery**. Discovering constitutive or kinetic laws whose output depends on the past of the input: internal-variable kinetics, memory kernels, smooth hysteresis. Model classes and their tests are in `nonlinear-dynamics/references/history-dependent-models.md`; posteriors on the discovered coefficients are in `bayesian-sindy-workflow`.

## 1. Why plain SINDy fails, and three remedies

`dX/dt = Theta(X) Xi` assumes the measured state `X` is complete. With history dependence the measured output `y` (stress, scattering intensity, viscosity) is not a function of the measured input `u` (strain, rate) and `y` alone: `y(t) = F[u(s), s <= t]`. Choose one of three remedies:

| Remedy | Use when | Cost |
|---|---|---|
| **Augment the state** with an internal variable `z` and learn `dz/dt = f(z, u)` | `z` is measured (for example a structure order parameter from in situ scattering) or can be reconstructed | Needs `z`; library must contain input-state cross terms |
| **Add memory features** `m_tau(t) = int_0^t exp(-(t-s)/tau) g(x(s)) ds` as library columns | The law is a (nonlinear) functional of the past with a few decay times | Dictionary of `tau` values is ill-conditioned (section 3) |
| **Delay-embed** output and input lags | `z` is hidden and cannot be measured | Forced-embedding theorems exist (Stark, 1999; deterministic forcing, noise-free data, generic dimension about 2(n+m)+1); choose dimension and lag by held-out prediction |

SINDy with control inputs (SINDYc, supported by PySINDy; see `pysindy-and-symbolic-regression.md`) covers the first remedy when the input is known.

## 2. Augmented state: library design

- Include **input-state cross terms**. Flow-induced breakdown is proportional to rate times structure, so `gamma_dot * lambda` and `|gamma_dot| * lambda` belong in the library; `gamma_dot` alone does not make a hysteretic or kinetic law.
- Target for structure kinetics: `d lambda/dt = k_b (1 - lambda) - k_d |gamma_dot| lambda`, library `[1, lambda, |gamma_dot|, |gamma_dot| lambda]`. Expected sparse result: nonzero entries on `1`, `lambda`, `|gamma_dot| lambda` with coefficients `k_b`, `-k_b`, `-k_d`.
- **Rate-independent hysteresis as a library constraint.** A smooth internal-variable law `z_dot = u_dot * h(z, sgn(u_dot))` is rate independent because it is positively homogeneous of degree one in `u_dot`. The Bouc-Wen law `z_dot = A u_dot - beta |u_dot| |z|^(n-1) z - gamma u_dot |z|^n` has this form. Build the library only from `u_dot` and `|u_dot|` times functions of `z` (never `u_dot^2`); every discovered term is then rate independent by construction. The exponent `n` is a hyperparameter: scan integer `n`.
- SINDy does not discover discontinuous relay thresholds. For hysteron-type memory use the linear non-negative formulation in `nonlinear-dynamics/references/history-dependent-models.md`, or put relay states with a grid of thresholds into the library as columns.
- Bounds (`0 <= lambda <= 1`) and positivity of rates are constraints on the identified law; check them on the simulated model, since sparse regression does not enforce them.

## 3. Memory features: integral terms

For a linear relaxation law `sigma = G_inf gamma + sum_i g_i m_{tau_i}(t)` with `m_tau(t) = int_0^t exp(-(t-s)/tau) gamma_dot(s) ds`, the model is **linear in the weights** for a fixed grid of `tau`. Avoid differentiating a noisy strain by using the integrated form `m_tau = gamma(t) - gamma(0) exp(-t/tau) - (1/tau) int_0^t exp(-(t-s)/tau) gamma(s) ds`, or the recurrence `m_{n+1} = m_n e^(-dt/tau) + gamma_dot_n tau (1 - e^(-dt/tau))`, exact for piecewise-linear `gamma`.

For nonlinear memory use a feature inside the integral, `z_tau(t) = int_0^t exp(-(t-s)/tau) g(x(s)) ds`, which obeys `dz_tau/dt = (g(x) - z_tau)/tau`: an augmented state again. A non-decaying column (`tau -> infinity`, for example accumulated strain `int |gamma_dot| dt`) encodes irreversible training history.

**Conditioning.** For `tau` on a log grid spanning four decades with 120 log-spaced time points between 0.01 and 100, the condition number of the pure exponential dictionary `exp(-t/tau_j)` was 3.0e1 (1 `tau` per decade), 1.7e2 (2), 2.7e4 (4), 4.6e11 (8); for the memory-feature design matrix of the demonstration below it was 8e0, 8e1, 8.5e4 (1, 2, 4 per decade). Recovering a relaxation spectrum is the ill-posed inverse-Laplace problem: more columns do not give more information.

```python
import numpy as np
from scipy.optimize import nnls

rng = np.random.default_rng(0)
dt, T = 0.01, 60.0
t = np.arange(0, T + dt / 2, dt)
w = 2 * np.pi * np.logspace(-1.3, 1.3, 12)                              # multisine strain spanning the timescales
gam = 0.05 * sum(np.sin(wi * t + 2 * np.pi * rng.random()) for wi in w) / np.sqrt(w.size)
Ginf, g_true, tau_true = 0.5, np.array([1.0, 0.7]), np.array([0.3, 5.0])

def memory(gam, tau):                                                   # m' = gdot - m/tau, exact for piecewise-linear gam
    gd, m, e = np.diff(gam) / dt, np.zeros_like(gam), np.exp(-dt / tau)
    for n in range(gd.size): m[n + 1] = m[n] * e + gd[n] * tau * (1 - e)
    return m

sig = Ginf * gam + sum(g * memory(gam, tau) for g, tau in zip(g_true, tau_true))
sig = sig + 0.01 * sig.std() * rng.standard_normal(sig.size)           # 1 % noise on the stress
for per_dec in (1, 2, 4):
    grid = np.logspace(-2, 2, 4 * per_dec + 1)
    D = np.column_stack([gam] + [memory(gam, tg) for tg in grid])
    c, _ = nnls(D, sig)
    g = c[1:]
    print(per_dec, "per decade: cond %.1e  G_inf %.3f  sum(g) %.3f (true 1.700)  <log10 tau> %.3f (true %.3f)  active tau %s" % (
        np.linalg.cond(D / np.linalg.norm(D, axis=0)), c[0], g.sum(), (g * np.log10(grid)).sum() / g.sum(),
        (g_true * np.log10(tau_true)).sum() / g_true.sum(), np.round(grid[g > 1e-3 * g.sum()], 2)))
```

Observed when run (numpy 2.5, scipy 1.18, seed 0, untuned): condition number of the design matrix (unit-norm columns) 8e0, 8e1, 8.5e4; `G_inf` 0.533, 0.511, 0.502 and `sum(g)` 1.715, 1.695, 1.700 for 1, 2, 4 `tau` per decade; strength-weighted `<log10 tau>` -0.093, -0.029, -0.022 against a true -0.020; the active `tau` values (for example 0.18, 0.32, 3.16, 5.62 at 4 per decade, true 0.3 and 5) move with the grid. **Integrated functionals are recovered; individual `tau` values are not.** Report `G_inf`, `sum(g)`, mean log relaxation time and the spectrum's width, not a list of modes, unless the data resolve them (section 5).

## 4. Weak-form SINDy for noisy data

Multiply by a test function `phi_k(t)` supported on a window `[a_k, b_k]` with `phi_k(a_k) = phi_k(b_k) = 0` and integrate by parts:

`- int phi_k'(t) x(t) dt = sum_j Xi_j int phi_k(t) Theta_j(x(t), u(t)) dt`.

The derivative of the data never appears. Memory features are just more columns `Theta_j`. PySINDy provides weak-form libraries (see `pysindy-and-symbolic-regression.md`); the demonstration below is hand-rolled so it runs with numpy only.

**What the weak form does and does not fix.** It removes differentiation of noise. It does not remove noise inside `Theta(x)`: for a library linear in the noisy state, the window integral averages that noise (regressors become nearly noise free); for a nonlinear term such as `x^2` the noise adds a bias `sigma^2` that the weak form leaves in place. Test functions on overlapping windows give correlated residuals, so a likelihood that treats rows as independent is overconfident.

```python
import numpy as np
trap = getattr(np, "trapezoid", None) or np.trapz       # np.trapezoid needs numpy >= 2; np.trapz is gone in recent numpy

kb, kd, dt, T = 0.10, 0.20, 0.1, 300.0
t = np.arange(0, T + dt / 2, dt)

def simulate(seed, noise):                              # lam' = kb (1 - lam) - kd * gdot * lam, piecewise-constant gdot
    rng = np.random.default_rng(seed)
    gd = rng.choice([0.0, 0.5, 2.0, 6.0], size=int(T / 25) + 1)[np.minimum((t / 25).astype(int), int(T / 25))]
    lam = np.empty_like(t); lam[0] = 1.0
    for n in range(t.size - 1):                         # exact update: constant coefficients inside each dt
        r = kb + kd * gd[n]; lam[n + 1] = kb / r + (lam[n] - kb / r) * np.exp(-r * dt)
    return gd, lam + noise * rng.standard_normal(t.size)

theta = lambda l, g: np.column_stack([np.ones_like(l), l, g, g * l])      # library: 1, lam, gdot, gdot*lam

def stlsq(A, b, thr=0.02):
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    for _ in range(10):
        small = np.abs(c) < thr; c[small] = 0
        if (~small).any(): c[~small] = np.linalg.lstsq(A[:, ~small], b, rcond=None)[0]
    return c

def fit_fd(g, y):                                       # central differences of the noisy data
    return stlsq(theta(y[1:-1], g[1:-1]), (y[2:] - y[:-2]) / (2 * dt))

def fit_weak(g, y, W=20.0):                             # phi = (t-a)^2 (a+W-t)^2 on windows of width W, 50 % overlap
    A, b = [], []
    for a in np.arange(0, T - W, W / 2):
        m = (t >= a) & (t <= a + W); tt = t[m]
        ph = (tt - a) ** 2 * (a + W - tt) ** 2; dph = 2 * (tt - a) * (a + W - tt) ** 2 - 2 * (tt - a) ** 2 * (a + W - tt)
        A.append([trap(ph * col, tt) for col in theta(y[m], g[m]).T]); b.append(-trap(dph * y[m], tt))
    return stlsq(np.array(A), np.array(b))

for noise in (0.0, 0.03):
    est = {"finite diff": [], "weak form": []}
    for seed in range(30):
        g, y = simulate(seed, noise); est["finite diff"].append(fit_fd(g, y)); est["weak form"].append(fit_weak(g, y))
    for name, v in est.items():
        v = np.array(v); print("noise %.2f %-11s kd = %.3f +- %.3f (true 0.200)  kb = %.3f (true 0.100)" % (noise, name, -v[:, 3].mean(), v[:, 3].std(), v[:, 0].mean()))
```

Observed when run (30 seeds, untuned, numpy 2.5): noise 0: finite difference `kd` 0.188 +- 0.006, weak 0.194 +- 0.002. Noise 0.03 (about 3 % of the signal range): finite difference `kd` 0.159 +- 0.017 and `kb` 0.077, weak form `kd` 0.192 +- 0.004 and `kb` 0.096. Splitting the error sources (separate run, 30 seeds, noise 0.03 on one side only): noise on the derivative only gave `kd` = 0.187 +- 0.008, the same as the noise-free finite-difference value (0.188); noise on the regressors only gave 0.159 +- 0.015. In this example the finite-difference bias came from noise inside `Theta`, which the window integrals average out for a library linear in the state; differentiating the noise added little because the regression averages it over 3000 points.

## 5. Identifiability with a partly observed state

- **Gauge freedom.** If the hidden variable `z` is replaced by `a z + c` and `f`, `h` are rewritten accordingly, the input-output map is unchanged. Raw coefficients of a latent-variable law are identifiable only after fixing a normalisation (for example `lambda` in `[0, 1]`, or unit output gain). Report gauge-invariant quantities: relaxation rates (eigenvalues), steady-state gains, response amplitudes.
- **Steady state is not enough.** For `d lambda/dt = k_b(1 - lambda) - k_d |gamma_dot| lambda`, `lambda_ss = 1/(1 + (k_d/k_b)|gamma_dot|)`: a steady-state flow curve fixes only `k_d/k_b`. The rates need transients (rate steps, start-up, rest recovery).
- **Persistent excitation.** One oscillation frequency yields two numbers (`G'`, `G''` at that frequency). Identify memory with multi-sine, step sequences or ramps whose spectrum spans `[tau_min, tau_max]`; repeat at several amplitudes if the law is nonlinear. A waiting-time dependence needs several waiting times.
- **Number of modes.** Use the smallest number of modes whose predictions on a held-out protocol reach the noise floor (see the finite-window result in `nonlinear-dynamics/references/history-dependent-models.md`). Add a profile-likelihood or posterior-correlation check; flat directions mean unidentified combinations.
- **Delay embedding for a hidden state.** Embed output lags and input lags together. Forced-embedding theorems exist (Stark, 1999, deterministic forcing): for a response of dimension `n` driven by a forcing system of dimension `m`, a generic sufficient delay dimension is about `2(n+m)+1`, assuming noise-free data (formula from memory, not checked against the paper here). The autonomous-system theorem does not cover driven systems, and noise removes the guarantee, so choose dimension and lag by held-out prediction, not by a false-nearest-neighbour rule alone.

## 6. Workflow

1. List measured inputs, outputs and any proxy for the internal state. 2. Test linearity (amplitude scaling) and time-translation invariance (waiting-time series). 3. Pick the remedy in section 1. 4. Build the library with cross terms and, for rate independence, only degree-one terms in `u_dot`. 5. Fit in weak form with a sparse, sign-constrained solver (`nnls` for non-negative weights, STLSQ otherwise). 6. Sweep the threshold; inspect the Pareto front. 7. **Validate on a protocol you did not fit** (different ramp rate, amplitude or waiting time), not on a held-out segment of the same run. 8. Pass the surviving structure to `bayesian-sindy-workflow` or to `bayesian-inference` (relaxation and kinetics parameters) for uncertainty.

## 7. Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Library without `u * state` terms | Kinetics not found; large residual | Add cross terms |
| `u_dot^2` or other non-homogeneous terms for a rate-independent law | Loop area changes with rate | Degree-one terms only |
| Dense `tau` dictionary | Unstable individual modes | Coarser grid; report integrated functionals |
| Weak form on a quadratic library with noisy data | Constant offset bias | Debias or pre-smooth; keep terms linear in the noisy state where possible |
| Steady-state data only | Rates unidentified | Add transients |
| Validation on the same protocol | Memory effects not tested | Hold out a protocol |

See also: [memory-variable-dynamics](../../memory-variable-dynamics/SKILL.md) (memory models as first-order ODEs, Kovacs and stiffness checks, identifying protocols); [parameter-identifiability](../../parameter-identifiability/SKILL.md) (profile likelihood and Fisher information: whether the data determine the parameters).
