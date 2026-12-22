# Bond-lifetime extraction: tested example and decision table

Companion to `../SKILL.md`. The example is numpy/scipy only and was run with the seed shown.

## 1. Arrhenius extraction with uncertainty

Synthetic stress relaxation `G(t)/G_N = exp[−(t/τ*)^β]` (β = 0.8) at five temperatures with `τ(T) = τ_∞ exp(E_a/RT)`, `E_a = 80 kJ/mol`, additive Gaussian noise. Fit each curve, then regress `ln τ*` on `1/(RT)` with weights `1/var(ln τ*)`, check the reduced χ², and inflate the error when it exceeds 1. The same code verifies the mean-time identity `⟨τ⟩ = (τ*/β) Γ(1/β)`.

```python
import numpy as np
from scipy.optimize import curve_fit
from scipy.integrate import quad
from scipy.special import gamma

rng = np.random.default_rng(4)
R = 8.314462618                                          # J/(mol K)
Ea_true, ln_tau_inf, beta_true, sig = 80e3, -22.0, 0.8, 0.01
temps = np.array([380.0, 400.0, 420.0, 440.0, 460.0])    # K
t = np.logspace(-2, 3, 120)                              # s
kww = lambda t, a, tau, beta: a * np.exp(-(t / tau) ** beta)

res = []
for T in temps:
    tau = np.exp(ln_tau_inf + Ea_true / (R * T))
    y = kww(t, 1.0, tau, beta_true) + sig * rng.standard_normal(t.size)
    p, C = curve_fit(kww, t, y, p0=[1.0, tau * 2, 0.6], sigma=np.full(t.size, sig), absolute_sigma=True,
                     bounds=([0.5, 1e-3, 0.2], [1.5, 1e4, 1.5]))
    res.append((p[1], np.sqrt(C[1, 1]), p[2]))
tau_f, se, beta_f = np.array(res).T

# Arrhenius regression ln tau = ln tau_inf + Ea/(R T), weights 1/var(ln tau)
x = 1 / (R * temps); w = (tau_f / se) ** 2
X = np.column_stack([np.ones_like(x), x])
cov = np.linalg.inv(X.T @ (w[:, None] * X)); b = cov @ X.T @ (w * np.log(tau_f))
resid = np.log(tau_f) - X @ b
chi2_red = float(np.sum(w * resid ** 2) / (len(x) - 2))
scale = max(1.0, np.sqrt(chi2_red))                      # inflate errors if the line does not fit
print(f"Ea = {b[1]/1e3:.1f} +/- {scale*np.sqrt(cov[1,1])/1e3:.1f} kJ/mol (true {Ea_true/1e3:.0f}); chi2_red = {chi2_red:.2f}")
print("beta fits:", beta_f.round(2))
assert abs(b[1] - Ea_true) < 4 * scale * np.sqrt(cov[1, 1])

# mean relaxation time of a KWW decay: <tau> = (tau*/beta) Gamma(1/beta)
beta = 0.8
num = quad(lambda s: np.exp(-s ** beta), 0, np.inf)[0]
assert np.isclose(num, gamma(1 / beta) / beta, rtol=1e-6)
print(f"<tau>/tau* at beta=0.8: {num:.4f}")
```

Observed: `E_a = 79.7 ± 0.2 kJ/mol`, reduced χ² 0.82, fitted β between 0.79 and 0.81, `⟨τ⟩/τ* = 1.133`. The quoted error is statistical, from curve noise only. Real data add systematic error from thermal lag, time-temperature shift failure, and the choice of relaxation time. If β changes with T, `E_a` from τ* and from ⟨τ⟩ differ; report which.

For the Bayesian version, fit all temperatures jointly in NumPyro with shared `E_a` and `τ_∞` and a per-temperature β, and report R-hat, ESS, and BFMI from ArviZ (illustrative; build on `science-suite:numpyro-core-mastery`).

## 2. Reading ambiguous data

| Observation | Consistent with | Check before concluding |
|---|---|---|
| Single exponential, Arrhenius τ(T), constant `G_N/T` | associative exchange (vitrimer), or a dissociative network whose `K_eq` stays large | gel fraction at high T; stress relaxation vs creep agree; independent `K_eq(T)` or bond population |
| `G_N` drops sharply with T, τ falls steeply | dissociative bonds (crosslink loss) | swelling or gel fraction; compare with `G_N ∝ T` |
| `ω^{1/2}` window between plateau and terminal flow | sticky Rouse | `N_s` from synthesis; slope over ≥ 1 decade |
| `G' ∝ G'' ∝ ω^n`, `tan δ` flat | critical gel | frequency-independent `tan δ` over a wide range, not one point |
| Arrhenius at high T, curved near Tg | exchange crossing to segmental limit | extend to higher T; do not fit one line through the curve |
| Orientation time ≠ stress time | different processes (local vs terminal, or breakdown of stress-optic rule) | repeat at two strain amplitudes |
| XPCS `τ ∝ q⁻¹`, compressed decay | arrested or stress-driven dynamics, not diffusion | dose series; do not map directly to bond lifetime |

## 3. Pitfalls

- Treating `1/ω_c` as the bond lifetime: it equals τ only for a single Maxwell mode; for broad spectra it is a model-dependent measure of the terminal time.
- Fitting a Maxwell spectrum with more modes than the data support; the spectrum is then regularisation, not physics.
- Mixing relaxation times (τ*, ⟨τ⟩, 1/ω_c) between temperatures or samples.
- Comparing an activation energy from rheology with one from FTIR or NMR as if both were the same process: the rheological one is a network-level effective value.
