# Empirical Relaxation Forms: Kohlrausch, Havriliak–Negami, Fractional

Each form is a parametrisation of the relaxation or retardation spectrum with two to four parameters. None is a mechanism. Fit the form in the domain where the data were taken, check residuals for structure, and compare against a regularised spectrum (`spectrum-inversion-and-uncertainty.md`) before trusting a parameter.

## 1. Kohlrausch (stretched exponential, KWW)

```text
G(t) = G₀ exp[−(t/τ_K)^β],  0 < β ≤ 1          (add G_e if there is a plateau)
⟨τ⟩ = ∫₀^∞ exp[−(t/τ_K)^β] dt = (τ_K/β) Γ(1/β)  (checked by quadrature for β = 0.4 … 1)
```

- For 0 < β ≤ 1 the function is a positive mixture of exponentials (completely monotone), so a non-negative spectrum exists. For β = 1/2 it has a closed form: `exp(−√t) = ∫ p(s) e^(−st) ds`, `p(s) = exp(−1/(4s))/(2√π s^(3/2))` (checked numerically). For β > 1 (compressed) it is not a positive mixture of exponentials, which conflicts with the usual non-negative-spectrum assumption; treat β > 1 as a description of another observable (for example a correlation function) unless there is a reason to allow it for a modulus.
- A decay with β < 1 does not distinguish a distribution of single-exponential relaxers (heterogeneous: a spread of bond lifetimes or local environments) from intrinsically non-exponential relaxation of each region. Additional information (single-molecule or local probes, spatially resolved scattering) is needed.
- Use as a compact description of one broad, smooth, monotone decay spanning a few decades (segmental relaxation, dispersive sticker dissociation). It is a poor model for a spectrum with a plateau followed by terminal flow.
- Test: `ln(−ln(G/G₀))` against `ln t` is a straight line of slope β.
- Fit ln G or weight residuals by the noise; the noise floor of a relaxation test is usually absolute, so late-time data carry large relative error. τ_K and β are correlated; report ⟨τ⟩ with the joint interval.

Checked example (scipy only): synthetic data `G₀ = 10⁴ Pa, τ_K = 2 s, β = 0.6`, absolute noise 1 % of G₀, 60 log-spaced points, fit with bounds `β ∈ [0.2, 1]`, intervals for ⟨τ⟩ by drawing from the fit covariance:

```python
import numpy as np
from scipy.optimize import curve_fit
from scipy.special import gamma as Gam

rng = np.random.default_rng(5)
G0, tauK, beta, sig = 1e4, 2.0, 0.6, 1e2
kww = lambda t, G0, ltau, b: G0 * np.exp(-(t / np.exp(ltau)) ** b)     # parameters G0, ln tau_K, beta
mean_tau = lambda ltau, b: np.exp(ltau) * Gam(1 / b) / b

for tmax in (100.0, 6.0):                                              # window reaches G/G0 ~ 3e-5 vs ~ 0.15
    t = np.logspace(-2, np.log10(tmax), 60)
    y = kww(t, G0, np.log(tauK), beta) + rng.normal(0, sig, t.size)
    p, C = curve_fit(kww, t, y, p0=[8e3, 0.0, 0.8], sigma=np.full(t.size, sig), absolute_sigma=True,
                     bounds=([0, -5, 0.2], [1e5, 5, 1.0]))
    d = rng.multivariate_normal(p, C, 20000)
    d = d[(d[:, 2] > 0.2) & (d[:, 2] <= 1.0)]
    lo, hi = np.percentile(mean_tau(d[:, 1], d[:, 2]), [5, 95]); se = np.sqrt(np.diag(C))
    print(f"tmax {tmax:5.0f}: tau_K {np.exp(p[1]):.2f}  beta {p[2]:.3f}+-{se[2]:.3f}  corr(ln tau_K, beta) "
          f"{C[1, 2] / (se[1] * se[2]):.2f}  <tau> {mean_tau(p[1], p[2]):.2f} [{lo:.2f}, {hi:.2f}]  true {mean_tau(np.log(tauK), beta):.2f}")
```

Output: `tmax 100: tau_K 1.95 beta 0.603+-0.009 corr 0.46 <tau> 2.92 [2.84, 3.01]`; `tmax 6: tau_K 2.03 beta 0.607+-0.009 corr 0.31 <tau> 3.00 [2.91, 3.10]`; true ⟨τ⟩ = 3.01. These intervals are conditional on the form being exactly right and the noise model being correct; here both hold by construction. On real data fit a two-mode alternative and compare predictive scores before trusting ⟨τ⟩.

The same fit in JAX with Optimistix. Fit `ln G0` and `ln tau_K`, and map an unbounded variable into the range of `beta`:

```python
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(5)
t = jnp.asarray(np.logspace(-2, 2, 60))
G = 1e4 * jnp.exp(-(t / 2.0) ** 0.6) + jnp.asarray(rng.normal(0, 1e2, 60))
sig = 1e2

def unpack(u):                                   # ln G0, ln tau_K, beta in (0.2, 1.0)
    return jnp.stack([u[0], u[1], 0.2 + 0.8 * jax.nn.sigmoid(u[2])])

def residuals(p, args):
    ln_G0, ltau, beta = p
    return (G - jnp.exp(ln_G0 - (t / jnp.exp(ltau)) ** beta)) / sig

sol = optx.least_squares(lambda u, a: residuals(unpack(u), a), optx.LevenbergMarquardt(rtol=1e-10, atol=1e-10),
                         jnp.array([jnp.log(G[0]), 0.0, 0.5]), max_steps=500)
popt = unpack(sol.value)
J = jax.jacfwd(residuals)(popt, None)
pcov = jnp.linalg.inv(J.T @ J)                   # for (ln G0, ln tau_K, beta); sd(G0) = G0 * sd(ln G0)
```

## 2. Havriliak–Negami (and Cole–Cole, Cole–Davidson)

In the standard (dielectric) form, written here for the shear compliance with the `e^(iωt)` convention:

```text
J*(ω) = J_g + (J_e − J_g) / [1 + (iωτ)^α]^γ
```

Cole–Cole is γ = 1 (symmetric broadening), Cole–Davidson is α = 1 (asymmetric, Debye-like low-frequency side), α = γ = 1 is a single retardation time. The dispersive part scales as `ω^α` below the peak and `ω^(−αγ)` above it; the usual domain is `0 < α ≤ 1`, `0 < αγ ≤ 1`, where a non-negative relaxation spectrum exists for the form as written here (other exponent conventions move the bounds).

- The form is for a retardation (compliance, permittivity) function. Writing the same expression for G*(ω) is a different function; if G* is measured, either fit `1/G*` or define the modulus form explicitly and state it. Exponent conventions also differ between papers (`1−α` appears in some) [verify against the source before comparing values].
- Use it to interpolate smoothly a broad asymmetric dispersion and to get a few numbers per temperature; the exponents carry no molecular meaning without a model.
- Test: in a Cole–Cole plot (J'' against J') a pure Cole–Cole process is a symmetric circular arc with its centre below the axis; asymmetry points to γ ≠ 1.

## 3. Fractional models (springpot)

The springpot is the element with `σ = c ∂^α ε/∂t^α`, `0 ≤ α ≤ 1` (units Pa·s^α); α = 0 is a spring, α = 1 a dashpot.

```text
G*(ω) = c (iω)^α:    G' = c ω^α cos(πα/2),  G'' = c ω^α sin(πα/2),  tan δ = tan(πα/2)
G(t) = c t^(−α)/Γ(1−α)
H(τ) = (c sin πα / π) τ^(−α)                     (a power-law spectrum; checked against G', G'' by quadrature)
spring E + springpot in series:  G*(ω) = E/[1 + (iωτ)^(−α)],  τ = (c/E)^(1/α),  G(t) = E E_α(−(t/τ)^α)
```

(`E_α` is the Mittag-Leffler function; `E_1(−x) = e^(−x)`.) The spring-springpot element has a glassy plateau E at high frequency and a power law below, and no terminal exponential: `E_α(−(t/τ)^α)` decays as a power law, so a liquid with an exponential terminal regime is misfitted at long times.

- Justified: a power law in G' and G'' of the same exponent over at least two decades with frequency-independent tan δ. That is the critical-gel signature, `G' ∝ G'' ∝ ω^n` with `tan δ = tan(nπ/2)` at the gel point; it is also the lowest-order description of soft glassy rheology with weak exponents.
- Not justified: a G'' peak with a terminal slope, several distinct peaks, or data over less than about two decades (a Maxwell mode or KWW fits as well).
- Fractional derivatives are parsimonious: one pair (c, α) replaces a hierarchy of modes with `H ∝ τ^(−α)`. They do not remove non-uniqueness, and α is a fit exponent, not a mechanism. Fractional constitutive laws in time-domain FE need the history integral and memory storage; plan for it.
- Gel point by tan δ: measure tan δ(ω) across ω at several T (or reaction times); the state where it is flat across ω gives the gel point and n. In exchangeable networks, relate n and the crossover to the bond-lifetime spectrum rather than reading n as a mechanism.

## 4. Choosing and falsifying

1. Plot G', G'' on log axes and tan δ against ω. Slopes of 2 and 1 at low ω: terminal liquid (Maxwell-like); equal slopes: power law/gel; plateau G' with minimum G'': network.
2. Fit the simplest candidate in the domain of the data; inspect residuals against log ω. A systematic pattern kills the candidate.
3. Compare with a regularised spectrum: if H(τ) has a peak plus a shoulder or two peaks, no single form is right.
4. Compare candidates on held-out data or by ArviZ LOO, not on R².
5. Whatever the form, quote derived functionals (⟨τ⟩, η₀, G_e) with intervals.
