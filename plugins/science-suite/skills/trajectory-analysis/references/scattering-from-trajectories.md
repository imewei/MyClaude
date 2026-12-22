# S(q), F(q,t), F_s(q,t) and XPCS/DLS g2 from a simulation trajectory

Open this file to compute scattering observables from a coarse-grained or atomistic trajectory so that they compare with
SAXS/SANS (static) and XPCS/DLS (dynamic). The experimental side (reduction, fitting, two-time analysis of data) is in
`correlation-experimental-data` and `correlation-analysis`.

## 1. Definitions

For `N` scatterers at `r_j(t)` with weights `b_j` (set `b_j = 1` for identical points), define the density mode
`ρ_q(t) = Σ_j b_j e^(−i q·r_j(t))`.

- Static structure factor (for `q ≠ 0`): `S(q) = ⟨|ρ_q|²⟩ / (N b²)` for a common weight `b`, so that an ideal gas has `S = 1`;
  with `b_j = 1` this is `⟨|ρ_q|²⟩ / N`, the form used in the code below and in `SKILL.md`. For unequal weights the divisor is a
  convention (`N⟨b²⟩` gives `S = 1` for an uncorrelated mixture): state it, and use the same divisor in `F`. Isotropic average over a
  shell of `|q|`. Equivalent Debye form for identical points: `S(q) = 1 + (1/N) Σ_{i≠j} ⟨sin(q r_ij)/(q r_ij)⟩`.
- Measured SAXS intensity is `I(q) ∝ ⟨|Σ_j b_j(q) e^(−i q·r_j)|²⟩` with `b_j(q)` the contrast times the bead form factor
  (homogeneous sphere of radius `R`: `3[sin qR − qR cos qR]/(qR)³`). A coarse-grained bead is not a point: apply a form
  factor or the high-`q` part of the curve is wrong.
- Intermediate scattering function (collective, coherent): `F(q,t) = ⟨ρ_q(t) ρ_q^*(0)⟩ / (N b²)` (`/N` for `b_j = 1`), `F(q,0) = S(q)`;
  normalised `f(q,t) = F(q,t)/F(q,0)`.
- Self part: `F_s(q,t) = (1/N) Σ_j ⟨e^(−i q·[r_j(t) − r_j(0)])⟩`. Gaussian approximation `F_s ≈ exp(−q²⟨Δr²(t)⟩/(2d))`
  (`d = 3`: divide by 6); it fails when displacements are non-Gaussian (glasses, gels, hopping) and at `q` near jump lengths.
- XPCS/DLS measure the collective `F`, not `F_s`, except at dilute or high `q`. Short-time decay of non-interacting
  Brownian particles (no hydrodynamic interactions): `Γ(q) = D₀ q² / S(q)` (de Gennes narrowing); a rate that deviates from
  `D₀ q²` at the `S(q)` peak is expected, not a sign of a bug.
- Intensity autocorrelation: `g₂(q,τ) = ⟨I(q,t) I(q,t+τ)⟩ / ⟨I(q)⟩²`.
  Siegert relation, fully dynamic (ergodic) sample, zero-mean circular Gaussian scattered field, ideal coherence:
  `g₂ − 1 = β |f(q,τ)|²`, with `β ≤ 1` the speckle contrast of the setup.
  Sample with a static component (frozen network structure, gel, glass): write the field as static plus dynamic, both circular
  Gaussian over pixels (or over the `q`-vectors of a shell), with static intensity fraction `X = ⟨I_s⟩/(⟨I_s⟩ + ⟨I_d⟩)`. The ensemble
  (pixel or shell) average, normalised by the pixel-averaged intensity, is
  `g₂ − 1 = β |X + (1−X) f_d(τ)|² = β [X² + (1−X)² |f_d|² + 2X(1−X) Re f_d]`, with `f_d` the normalised dynamic-field
  correlation and plateau `β X²` at long `τ` (standard partial-coherence form; `β` multiplies the whole bracket; checked numerically
  with a separate Gaussian-field simulation, not included here). A single speckle with a fixed static field, time-averaged in that pixel, has no `X²` term
  (`g₂ − 1 → 0` at long `τ`) and its `X` varies from pixel to pixel; the plateau appears only after averaging over pixels.
- Two-time XPCS function for non-stationary samples: `C(q; t₁, t₂) = ⟨I_p(t₁) I_p(t₂)⟩_p / (⟨I_p(t₁)⟩_p ⟨I_p(t₂)⟩_p)`, the
  average being over pixels `p` (speckles) of the same `|q|`, not over time origins. Its cuts at fixed `t₁` or along a
  fixed lag give aging functions `g₂(q, τ; t_age)`.

## 2. Recommended route for non-stationary or non-ergodic simulations

Mimic the experiment: compute the speckle intensities `I_q(t) = |ρ_q(t)|²/N` for every wave vector `q` of the shell (the simulation
analogue of the detector pixels), then build `C(q; t₁, t₂)` by averaging over the shell (and over replicas of equivalent
histories), never over time origins. Use the Siegert relation as a consistency check, not as an assumption. For stationary
equilibrium runs, averaging over time origins is fine and cheaper.

## 3. Practical rules

- Choose `q = 2π n/L` with integer `n` (cubic box): then `ρ_q` is unchanged by periodic wrapping, so wrapped coordinates are
  enough for `S(q)` and `F(q,t)`. `F_s` and any MSD need unwrapped coordinates.
- Smallest accessible `q` is `2π/L`; finite-size effects bias `S(q→0)`. Use shells `|n|² ∈ [n₀ − ½, n₀ + ½]` and count the
  independent vectors (`±q` are not independent); few vectors mean noisy shell averages.
- Do not obtain `S(q)` by Fourier-transforming a truncated `g(r) − 1`; compute `⟨|ρ_q|²⟩` directly (cost `O(N N_q)` per
  frame), or by a density mesh and FFT for large `N`.
- Normalise `f` by `F(q,0)` of the same data. Report `S(q)` from the same frames.
- Under shear the cell is triclinic and time dependent. For non-affine rearrangements use wave vectors that are integer
  combinations of the current reciprocal-lattice vectors (they move with the material, so `q` is convected). Lab-frame fixed `q` as
  in rheo-XPCS adds an advective decorrelation `q·Δr_affine`. For shear in `xy` (flow `x`, gradient `y`), a fixed `q` with
  `q_x = 0`, i.e. in the gradient-vorticity plane, stays commensurate with the deforming cell and has no affine decorrelation:
  use that plane to isolate non-affine dynamics.
- Units: report `q` in `σ⁻¹`. Converting to `nm⁻¹` needs a stated `σ` (from a Kuhn length or monomer volume). Overlap
  with experiment: simulated `q` (about 0.5-10 nm⁻¹ for `σ ≈ 1 nm`) covers SAXS/WAXS but only the high-`q` end of XPCS; simulated
  times (microseconds at most) rarely reach XPCS times (typically milliseconds to hours; below 1 μs only with fast pixel-array detectors). Compare dimensionless features: shape
  (stretching or compression exponent `p` of `f = exp[−(τ/τ_c)^p]`), the `q` dependence of the rate (`Γ ∝ q²` diffusive,
  `Γ ∝ q` ballistic or stress-driven), and the waiting-time scaling exponent, not absolute times.
- Wavelength, coherence and sample thickness fix `β` and the speckle size in the experiment; the simulation has `β = 1` by construction.

## 4. Run-checked example (numpy, seeded): Brownian points, one `q` shell

Ideal gas of Brownian points: `S(q) = 1`, `F = F_s = exp(−D q² t)`, and `g₂ − 1 = |f|²` (Gaussian field, `β = 1`). The two-time
function is built from the shell average only and compared with the stationary expectation on its diagonals.

```python
import numpy as np

rng = np.random.default_rng(0)
N, L, D, dt, n_fr = 500, 10.0, 1.0, 0.02, 300
steps = np.sqrt(2 * D * dt) * rng.standard_normal((n_fr, N, 3))
r_unw = np.cumsum(steps, axis=0) + rng.uniform(0, L, (1, N, 3))      # unwrapped (needed for F_s only)
r_wrap = np.mod(r_unw, L)                                            # wrapped (enough for rho_q)

n = np.array([(i, j, k) for i in range(-6, 7) for j in range(-6, 7) for k in range(-6, 7)])
n = n[(np.sum(n**2, 1) > 13.5) & (np.sum(n**2, 1) < 14.5)]           # shell |n|^2 = 14
q = 2 * np.pi * n / L
qmag = np.linalg.norm(q, axis=1).mean()

def rho_q(pos):                                                      # (n_fr, N, 3) -> (n_fr, n_q)
    return np.exp(-1j * np.einsum("fjd,qd->fjq", pos, q)).sum(axis=1)

rq = rho_q(r_wrap)                                                   # unchanged by wrapping: q is commensurate
S = np.mean(np.abs(rq) ** 2) / N
lags = np.arange(0, 60, 5)
F = np.array([np.mean(rq[l:] * np.conj(rq[: n_fr - l])).real / N for l in lags])
Fs = np.array([np.mean(np.exp(1j * np.einsum("fjd,qd->fjq", r_unw[l:] - r_unw[: n_fr - l], q)).real) for l in lags])
t = lags * dt
f = F / F[0]                                                         # normalise by F(q,0) of the same data
f_exact = np.exp(-D * qmag**2 * t)

I = np.abs(rq) ** 2 / N                                              # speckle intensities, one per q-vector of the shell
Ibar = I.mean(axis=1)                                                # shell-averaged intensity at each time
C2 = (I @ I.T / I.shape[1]) / np.outer(Ibar, Ibar)                   # two-time C(t1, t2): average over the shell only
g2_stat = np.array([np.mean(np.diag(C2, k=l)) for l in lags])        # stationary system: also average over t1
g2_age = np.array([C2[100, 100 + l] for l in lags])                  # one waiting time, no time-origin average

print("q = %.3f  S(q) = %.3f (ideal gas: 1 within sampling error)" % (qmag, S))
print("max |f - exp(-Dq^2 t)|          :", np.max(np.abs(f - f_exact)))
print("max |F_s - exp(-Dq^2 t)|        :", np.max(np.abs(Fs - f_exact)))
print("max |(g2_stat - 1) - f^2|       :", np.max(np.abs((g2_stat - 1) - f**2)), "  (Siegert, beta = 1)")
print("max |(g2_age - 1) - f_exact^2|  :", np.max(np.abs((g2_age - 1) - f_exact**2)), "  (one t1: noisier, %d vectors)" % len(q))
```

Expected output (seeded, numpy 2.x, seed 0, `t₁` = 100): `S` = 0.99; `f` within 0.023 and `F_s` within 0.005 of `exp(−D q² t)`;
the time-origin-averaged `g₂ − 1` within 0.10 of `f²`; the single-waiting-time cut within 0.33 of `exp(−2 D q² t)`. These are one seed.
Over 20 seeds and `t₁` in {50, 100, 150, 200}: `f` error mean 0.036 (max 0.07); time-averaged `g₂` error mean 0.075 (max 0.17);
single-`t₁` error typically 0.3-0.5 (mean 0.43, median 0.38) and occasionally above 1 (worst 1.4) at `M` = 24. The last two are limited by
the number of independent speckles: the shell holds 48 vectors but `±q` give the same intensity, so only `M` = 24 are independent, and
normalising each time slice by its own shell average biases the contrast low by `2/(M+1)` (about 0.08): the measured intercept
`g₂(0) − 1` is `(M−1)/(M+1)` = 0.92 (0.93 measured), not 1. This is the same statistics as the finite number of pixels in an
XPCS ring; widen the shell, add replicas, or average over more waiting times in a stationary system.

## 5. Pitfalls

- Averaging over time origins in an aging run makes the system look stationary and hides the waiting-time dependence.
- `F_s` compared with an XPCS curve: wrong observable except in the dilute limit.
- `S(q)` of coarse-grained beads without a form factor or contrast model, then compared with absolute SAXS intensity.
- A static contribution in a frozen network: the pixel-averaged `g₂ − 1` then does not go to zero at long `τ` but to `β X²`;
  interpret the baseline through `X`, not as an error.
- Shells with few `q` vectors, and `q` near `2π/L`, where finite-size effects dominate.
