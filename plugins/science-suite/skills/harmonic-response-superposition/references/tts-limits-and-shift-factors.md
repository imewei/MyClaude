# TTS Limits and Shift Factors

## 1. Equations

With `τ(T) = a_T τ(T_ref)` and `G_red(ω a_T) = G*(ω, T)/b_T`:

```text
log10 a_T = −C1 (T − T_ref)/(C2 + T − T_ref)          WLF, segmental dynamics near Tg
ln a_T    = (E_a/R)(1/T − 1/T_ref)                       Arrhenius, activated processes
b_T       = ρ T /(ρ_ref T_ref)                           entropic (rubber-like) vertical shift
E_app(T)  = R d ln a_T/d(1/T) = R ln10 · C1 C2 T²/(C2 + T − T_ref)²     apparent E_a of a WLF process
```

`E_app` was checked against a numerical derivative (C1 = 17.44, C2 = 51.6 K, T_ref = 300 K: 282 kJ/mol at 330 K, 500 kJ/mol at 305 K). The WLF constants quoted are a starting guess; fit them. Arrhenius `a_T` is a straight line in `ln a_T` against `1/T`; WLF is curved there. Over a narrow T range the two are hard to tell apart: compare residuals and extrapolation, not the R² of a line.

## 2. Diagnostics

- **Same shift for G' and G''.** Fit `ln a_T` to G' alone and G'' alone. Different values mean the shape changes with T.
- **van Gurp–Palmen.** Plot the phase angle δ against |G*| for every T with no horizontal shift. Horizontal shifts leave this curve unchanged, so collapse tests superposition without assuming `a_T`. If a vertical shift `b_T` is applied, divide |G*| by it first. Fanning curves, or a family that shifts vertically, signal complexity or a changing network density.
- **Smoothness of `a_T(T)`.** A kink, or a change of curvature of `ln a_T` against `1/T`, usually marks a change of dominant process (for example segmental to exchange-limited) or a transition.
- **Domain consistency.** Shifts from stress relaxation and from frequency sweeps on the same sample should agree.
- **Reproducibility.** Return to the first temperature at the end. A changed G' is aging, damage, or chemistry, and then no `a_T` is valid because the sample is not the same one.

## 3. Two processes with different activation energies

The faster process is segmental (WLF), the slower one is exchange-limited (Arrhenius, E_a = 90 kJ/mol); each is one Maxwell mode (G = 10⁶ Pa and 10⁴ Pa). All curves are registered with the shift factor of the fast process and the lowest-frequency G'' maximum is located:

```python
import numpy as np
from scipy.signal import argrelmax

R, Tr, C1, C2, Ea = 8.314, 350.0, 17.44, 51.6, 90e3
tau1 = lambda T: 1e-3 * 10 ** (-C1 * (T - Tr) / (C2 + T - Tr))   # segmental/Rouse-like, WLF
tau2 = lambda T: 1.0 * np.exp(Ea / R * (1 / T - 1 / Tr))          # exchange-limited, Arrhenius
w = np.logspace(-8, 8, 4001)

def Gstar(T, Ga=1e6, Gb=1e4):
    a, b = 1j * w * tau1(T), 1j * w * tau2(T)
    return Ga * a / (1 + a) + Gb * b / (1 + b)

for T in (350, 360, 375, 390, 400):
    aT = tau1(T) / tau1(Tr)                                        # a_T < 1 above T_ref
    pk = argrelmax(Gstar(T).imag)[0][0]                            # slow-process G'' peak
    print(T, round(np.log10(tau2(T) / tau1(T)), 2), round(np.log10(w[pk] * aT), 2))
```

Output (`T`, `log10(τ₂/τ₁)`, `log10(ω a_T)` of the slow peak): `350 3.00 0.12`, `360 5.46 −2.46`, `375 7.80 −4.80`, `390 9.24 −6.24`, `400 9.90 −6.90`. The separation between the two processes widens by about 7 decades over 50 K, so no single horizontal shift superposes both. The synthetic parameters are chosen to make the effect visible; the real size depends on Tg, the exchange chemistry, and catalyst loading. A temperature-dependent width of the plateau between the processes is the signature (here it widens on heating because the fast process is the more strongly activated; the direction depends on which apparent activation energy is larger at that temperature); a master curve built on one process misplaces the other.

## 4. Global shift-factor fit with uncertainty

Model the master curve parametrically (here three Maxwell modes at `T_ref`), give every other temperature its own `ln a_T`, fit log residuals of G' and G'' for all temperatures together, take the covariance `s² (JᵀJ)⁻¹`, then regress `ln a_T` on `1/T` with the full covariance (generalised least squares). Synthetic Arrhenius data (E_a = 70 kJ/mol, 2 % noise, six temperatures), start deliberately wrong at 40 kJ/mol:

```python
import numpy as np
from scipy.optimize import least_squares

rng = np.random.default_rng(3)
R, Tref, Ea_true = 8.314, 320.0, 70e3
Ts = np.array([300., 310., 320., 330., 340., 350.])
ln_a = lambda T, Ea: Ea / R * (1 / T - 1 / Tref)
w = np.logspace(-1, 2, 25)
def Gstar(w, g, tau):
    x = 1j * np.outer(w, tau); return (g * x / (1 + x)).sum(axis=1)

g0, tau0 = np.array([1e5, 3e4, 1e4]), np.array([0.02, 0.3, 4.0])
data = {}
for T in Ts:
    G = Gstar(w, g0, tau0 * np.exp(ln_a(T, Ea_true)))
    data[T] = G.real * np.exp(rng.normal(0, .02, w.size)) + 1j * G.imag * np.exp(rng.normal(0, .02, w.size))

free = Ts != Tref
def resid(p):                                             # p = [log g (3), log tau (3), ln a_T (free T)]
    la = np.zeros(Ts.size); la[free] = p[6:]
    out = []
    for T, l in zip(Ts, la):
        G = Gstar(w, np.exp(p[:3]), np.exp(p[3:6]) * np.exp(l))
        out += [np.log(G.real / data[T].real), np.log(G.imag / data[T].imag)]
    return np.concatenate(out)

p0 = np.concatenate([np.log([8e4, 2e4, 2e4]), np.log([.05, .5, 2.]), ln_a(Ts[free], 40e3)])
sol = least_squares(resid, p0)
cov = np.linalg.inv(sol.jac.T @ sol.jac) * (sol.fun ** 2).sum() / (sol.fun.size - p0.size)
la, C = sol.x[6:], cov[6:, 6:]
x = 1 / Ts[free] - 1 / Tref; Ci = np.linalg.inv(C)
slope, se = (x @ Ci @ la) / (x @ Ci @ x), 1 / np.sqrt(x @ Ci @ x)
print(f"Ea = {slope * R / 1e3:.1f} +- {se * R / 1e3:.1f} kJ/mol (true {Ea_true / 1e3:.0f})")
```

Output: rms log residual 0.0199 (noise 0.02); `ln a_T` recovered to within about 0.012 of the true values; `Ea = 69.8 ± 0.1 kJ/mol`. Read the error bar for what it is: conditional on the master-curve model being correct, noise independent, and a single process. With a different master-curve model (spline, Havriliak–Negami, more modes) the shift factors move; refit with two or three model forms and report the spread alongside the Jacobian error. A Bayesian version puts a prior on the master-curve model (or a Gaussian process on log G*) and one parameter per `ln a_T` in NumPyro; check R-hat, ESS and BFMI and the posterior correlation between `ln a_T` and the slow-mode times (they trade off).

## 5. What to report

- The tests of §2 with their outcome, not only the final plot.
- `a_T(T)` with uncertainty, and which functional form was fitted (WLF, Arrhenius, or per-process).
- `T_ref`, the thermal history at each T, the strain amplitude used and the LVE limit at each T.
- Any vertical shift and its comparison with `ρT/(ρ_ref T_ref)`.
- If the tests fail: separate `a_T` per process or a global multi-process model, and which windows each covers.
