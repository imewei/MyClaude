# Hysteresis, Wavelength Selection and Phase Separation

Reference for **pattern-formation**. Patterns carry history in three ways: subcritical onset (bistability, hysteresis between the flat and patterned states), a band of stable wavelengths (the realised wavelength depends on how the pattern was reached), and conserved phase separation (coarsening, possibly arrested). Memory of training protocols in disordered solids belongs to `physical-learning-systems`; aging of glasses to `glass-and-collective-dynamics`.

## 1. Subcritical onset in Swift-Hohenberg (cubic-quintic form)

`u_t = r u - (1 + u_xx)^2 u + b3 u^3 - u^5` (1D; `b3 > 0` makes the cubic term destabilising).

With `u = A e^(ix) + c.c.` and a slowly varying amplitude, the resonant terms are `3 b3 |A|^2 A` (cubic) and `10 |A|^4 A` (quintic, from the binomial coefficient `C(5,3)`), giving the weakly nonlinear amplitude equation `A_T = r A + 4 A_XX + 3 b3 |A|^2 A - 10 |A|^4 A`. Uniform stripes (`A_XX = 0`, `s = |A|^2`) satisfy `r + 3 b3 s - 10 s^2 = 0`:

`s = [3 b3 +- sqrt(9 b3^2 + 40 r)] / 20`.

- The flat state is linearly stable for `r < 0` and unstable for `r > 0`.
- The stripe branch exists for `r > r_sn = -9 b3^2/40` (fold of the pattern branch). For `r_sn < r < 0` the flat state and a large-amplitude stripe state coexist: **bistability and hysteresis in `r`**.
- Peak amplitude of the pattern is `max|u| = 2 sqrt(s)` (larger root).
- Assumptions: 1D, small `b3` and `r` (weakly nonlinear). Localised patterned states and homoclinic snaking occur inside the bistable window in extended domains.

```python
import numpy as np

Lx, N, dt, b3 = 32 * np.pi, 512, 0.05, 0.5
x = np.arange(N) * Lx / N; k = 2 * np.pi * np.fft.rfftfreq(N, d=Lx / N)
def evolve(u, r, T=3000.0):                            # first-order IMEX Euler, linear part implicit
    lin = r - (1 - k**2) ** 2
    uh = np.fft.rfft(u)
    for _ in range(int(T / dt)):
        uh = (uh + dt * np.fft.rfft(b3 * np.fft.irfft(uh, n=N) ** 3 - np.fft.irfft(uh, n=N) ** 5)) / (1 - dt * lin)
    return np.fft.irfft(uh, n=N)
rng = np.random.default_rng(0)
print("r_sn = %.4f" % (-9 * b3**2 / 40))
for r in (0.02, -0.01, -0.03, -0.05, -0.08):
    s = (3 * b3 + np.sqrt(max(9 * b3**2 + 40 * r, 0))) / 20 if 9 * b3**2 + 40 * r >= 0 else np.nan
    print("r = %+.2f  predicted max|u| %.3f  from pattern %.3f  from noise %.3f" % (
        r, 2 * np.sqrt(s), np.abs(evolve(np.cos(x), r)).max(), np.abs(evolve(1e-3 * rng.standard_normal(N), r)).max()))
```

Observed when run (numpy 2.5, seed 0, `b3` = 0.5, so `r_sn = -0.0563`): predicted and simulated `max|u|` agree to within 0.001 at `r` = +0.02 (0.806), -0.01 (0.756), -0.03 (0.711) and -0.05 (0.632); at `r = -0.08`, below the fold, the predicted amplitude is undefined (`nan`) and the large initial pattern decays to 0. Started from small noise, the flat state stays flat for every `r < 0` and grows to the pattern at `r = +0.02`. This agreement is closer than the weakly nonlinear assumption guarantees; do not expect it for large `b3`.

**Protocol to measure the loop.** Ramp `r` up through 0 and back down at several ramp rates; record `max|u|` or the first Fourier amplitude. Seed the flat state with weak noise. Expect delayed onset above `r = 0` that shrinks as the ramp slows and a return branch ending near `r_sn`; the rate-independent limit is the loop from `r_sn` (fold of the pattern branch, reached on the down-ramp) to `r = 0` (loss of stability of the flat state, reached on the up-ramp; a bifurcation point, not a fold). The rate test is the same as in `nonlinear-dynamics/references/history-dependent-models.md`, section 3. Relaxation near both thresholds slows down, so equilibrate longer there.

## 2. Wavelength selection: the Eckhaus band

For the supercritical form `u_t = r u - (1 + u_xx)^2 u - u^3` near onset, stripes with wavenumber `k = 1 + q` have growth rate `r - (1 - k^2)^2`, which is `r - 4 q^2` to leading order, and amplitude `|A|^2 = (r - 4 q^2)/3` (amplitude equation `A_T = r A + 4 A_XX - 3 |A|^2 A`). They exist for `q^2 < r/4` and are stable against the Eckhaus (long-wave phase) instability for

`q^2 < r/12`,

a band one third as wide in `q^2` as the existence band (this 1/3 ratio holds for the real Ginzburg-Landau equation in general). Consequences:

- Inside the band every wavelength is stable: **the realised wavelength is not fixed by `r`**; it depends on the initial condition, the quench or ramp rate and the boundaries.
- Changing the wavelength of an existing pattern needs phase slips (creation and motion of dislocations), which are slow: the pattern remembers its history until defects move.
- In a periodic box of length `L` only `k = 2 pi n/L` exist, which discretises the band. Report `L` and the allowed `k`.
- Regime: 1D, supercritical, leading order in `q` and `r`. In two dimensions the zigzag instability removes `q < 0` (wavenumber below the critical one), so for Swift-Hohenberg near onset the stable band is `0 < q < sqrt(r/12)`; other instabilities (cross-roll, for example) limit it further from onset.

## 3. Phase separation: Cahn-Hilliard

For a conserved composition `c`: `c_t = M * laplacian( f'(c) - kappa * laplacian c )`, `M` mobility, `f` the homogeneous free-energy density, `kappa > 0` the gradient-energy coefficient. Linearising about the uniform state `c0`:

`sigma(k) = -M k^2 (f''(c0) + kappa k^2)`.

- Unstable for `f''(c0) < 0` (spinodal) and `k^2 < k_c^2 = -f''(c0)/kappa`.
- Fastest-growing wavenumber `k_m^2 = -f''(c0)/(2 kappa) = k_c^2/2`. A deeper quench (more negative `f''`) gives a larger `k_m` and a finer initial structure.
- Conservation gives `sigma(0) = 0`; the long-wavelength cutoff is a finite-size effect.
- Late-stage coarsening of a scalar conserved order parameter by diffusion follows a characteristic length `L ~ t^(1/3)` (Lifshitz-Slyozov scaling, no hydrodynamics, no elasticity). The memory of the initial `k_m` is erased by coarsening.
- **Arrest.** Cahn-Hilliard has no elasticity. Coarsening stops when the dense phase gels or vitrifies, or when network elasticity (crosslinking) opposes it, and the final structure then depends on the quench and cure protocol. A long-range stabilising term `-alpha (c - c_bar)` (Ohta-Kawasaki, block copolymers) arrests coarsening at a finite wavelength; its linear growth rate `-M k^2 (f'' + kappa k^2) - alpha` has the quartic form of the Swift-Hohenberg operator.
- Stiff time-stepping: use a semi-implicit pseudo-spectral scheme with the `kappa k^4` term implicit; test convergence by halving `dt`.

## 4. Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Single sweep rate across a subcritical onset | Delayed onset read as the threshold | Rate series; extrapolate to rate zero |
| No noise seed at `r > 0` | Flat state persists in simulation | Seed with weak noise; repeat with several seeds |
| Box size ignored | Band edges and wavelengths wrong | Report `L`; compare `k = 2 pi n/L` with the Eckhaus band |
| Weakly nonlinear formula used at large `b3` | Fold position off | Compare with simulation or continuation (`science-suite:bifurcation-analysis`) |
| Reading coarsening law from a short run | Wrong exponent | Fit over decades of `t` after the early stage; check finite-size saturation |
