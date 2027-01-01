# Generalized Langevin equation, memory kernels, Markovian embedding

Open this file when a coarse variable (tagged bead, crosslink, strand end, collective coordinate) shows
non-exponential velocity or force correlations, subdiffusion, or relaxation that depends on the observation lag.

## 1. Equations and assumptions

Mori-Zwanzig projection of an N-body system onto a tagged coordinate `x` (mass `m`, velocity `v`):

```text
m dv/dt = -W'(x) - ∫_0^t K(t-s) v(s) ds + F_R(t) + F_ext(t)          (1)
⟨F_R(t) F_R(s)⟩ = k_B T K(|t-s|),   ⟨F_R(t)⟩ = 0                    (2)  second fluctuation-dissipation theorem
```

- `W(x)` is the potential of mean force; `K(t)` is the memory (friction) kernel; `F_R` is the random force.
- Assumptions behind (1)-(2): the bath is stationary and canonical; `F_R(t)` is orthogonal to the retained variables
  at t = 0 (`⟨F_R(t) v(0)⟩ = 0`) and evolves under projected, not full, dynamics; `K` does not depend on `x`.
  The last holds exactly for linear coupling to a harmonic bath (Zwanzig) and is an approximation otherwise.
- Markov limit: `K(t) = 2γ δ(t)` (with `∫_0^t δ = 1/2`) gives `m v̇ = -W' - γ v + F_R`, `⟨F_R F_R⟩ = 2γ k_B T δ`.
  In general `γ = ∫_0^∞ K dt = K̃(0)` (Laplace transform `f̃(s) = ∫_0^∞ e^{-st} f dt`).
- Overdamped form (inertia dropped): `∫_0^t K(t-s) ẋ(s) ds = -W'(x) + F_R(t)`.
- Under steady shear, aging or any non-stationary protocol, (2) and the time-translation invariance of `K` are not
  guaranteed; the projection then gives a two-time kernel `K(t,s)` (open problem for aging networks). Do not apply
  the estimators of section 3 to non-stationary data without checking stationarity first.

Free particle (`W = 0`), `C_v(t) = ⟨v(t) v(0)⟩`, `C_v(0) = k_B T/m`:

```text
m dC_v/dt = -∫_0^t K(t-s) C_v(s) ds
C̃_v(s) = (k_B T/m) / (s + K̃(s)/m),     D = ∫_0^∞ C_v dt = k_B T / K̃(0)
⟨Δx²⟩~(s) = 2 k_B T / ( s² [ m s + K̃(s) ] )        (one dimension)
```

Power-law kernel (overdamped): `K(t) ∝ t^(-α)`, `0 < α < 1`, gives `⟨Δx²⟩ ∝ t^α` at long times. A tagged Rouse
bead (no entanglement, no hydrodynamics) has `α = 1/2`. Associative or bond-exchange networks add a slow tail to
`K(t)` set by the bond lifetime (qualitative; not a closed-form result).

## 2. Markovian embedding

An exponential kernel `K(t) = (γ₁/τ) e^(-t/τ)` is generated exactly by one auxiliary Ornstein-Uhlenbeck variable `z`:

```text
ẋ = v;   m v̇ = -W'(x) + z;   dz = -(z/τ) dt - (γ₁/τ) v dt + (√(2 k_B T γ₁)/τ) dW
```

The stationary variance `⟨z²⟩ = k_B T γ₁/τ = k_B T K(0)` reproduces (2). A Prony series `K(t) = Σ_k (γ_k/τ_k) e^(-t/τ_k)`
with `γ_k ≥ 0` needs one `z_k` per term (independent noises) and `m v̇ = -W' + Σ_k z_k`. Non-negative `γ_k` keep `K`
positive-definite, so the noise is valid. The extended state `(x, v, {z_k})` is Markovian, so any SDE solver
(Euler-Maruyama, Diffrax, StochasticDiffEq.jl) applies. Initialise `z_k` from its stationary Gaussian. Keep
`dt ≪ min τ_k`.

## 3. Estimating K(t) from a trajectory

Needs a stationary equilibrium trajectory with the total force `F(t)` on the tagged particle (available from MD).
For a particle with no mean force (`W' = 0`), differentiate `m Ċ_v = -K*C_v` once and use `F = m v̇`:

```text
k_B T K(t) = ⟨F(t) F(0)⟩ - ∫_0^t K(s) ⟨F(t-s) v(0)⟩ ds                 (3)  Volterra equation, second kind
```

March it forward on the sampling grid (trapezoid rule). With a mean force, use the first-kind equation
`m Ċ_v(t) = -⟨W'(x(t)) v(0)⟩ - ∫_0^t K(t-s) C_v(s) ds` (needs `W` and `K` independent of `x`; noisier because of `Ċ_v`),
or fit a Prony-series embedded model to `C_v(t)` and the MSD jointly (preferred when data are noisy).

Pitfalls:
- The raw force autocorrelation `⟨F(t) F(0)⟩ / k_B T` is not `K(t)`. For a free particle whose velocity decorrelates,
  `∫_0^∞ ⟨F(t) F(0)⟩ dt = 0` (the plateau problem). The convolution term in (3) is the projection correction.
- Noise grows with `t` while the signal decays: truncate where `C_v` is within a few standard errors of zero, coarse-grain
  the lag grid, use many independent particles or segments, and bootstrap over independent trajectories.
- Sampling interval must resolve the shortest kernel time; sampling that is too coarse aliases `K(0)`.
- (3) assumes stationarity; it fails during aging, shear start-up, or under driving.

## 4. Is a memory kernel needed?

- Markov-state-model test: discretise the coarse variable, estimate the transition matrix `T(τ_lag)` at several lags,
  and compute implied timescales `t_i = -τ_lag / ln λ_i(τ_lag)`. Timescales that keep drifting with `τ_lag` signal
  non-Markovian dynamics at those lags. Also check Chapman-Kolmogorov, `T(2τ_lag) ≈ T(τ_lag)²`.
- For a continuous variable, compare `C_v(t)` with the Markov form `(k_B T/m) e^(-γ t/m)` at the `γ` fixed by `D`.
- Heuristic: memory matters when the bath (sticker lifetime, strand relaxation) is not much faster than the
  observed variable. In bond-exchange networks that is the usual case near the terminal time.

## 5. Link to rheology (generalized Stokes-Einstein)

For a spherical tracer of radius `a` in a viscoelastic continuum (no-slip, incompressible, tracer larger than the mesh,
inertia negligible), write `G̃(s) ≡ s ∫_0^∞ G(t) e^{-st} dt` (s times the Laplace transform of the relaxation modulus
`G(t)`, the form used in microrheology). Then `K̃(s) = 6π a G̃(s)/s = 6π a ∫_0^∞ G(t) e^{-st} dt`, i.e. `K(t) = 6π a G(t)`,
and, dropping inertia in the free-tracer MSD `⟨Δr̃²(s)⟩ = 6 k_B T/(s² K̃(s))`, `G̃(s) = k_B T / (π a s ⟨Δr̃²(s)⟩)` for the 3D MSD. The bead kernel of a polymer network is a local quantity and
not the bulk modulus unless the tracer is larger than the mesh. The bulk route to the modulus is the stress
autocorrelation `G(t) = (V/k_B T) ⟨σ_xy(t) σ_xy(0)⟩` for a fluid (for a solid or permanent network use the connected
autocorrelation plus `G_eq`, see `non-equilibrium-theory`), not a tagged-particle kernel.

## 6. Worked check (numpy, seeded): embedded GLE and kernel recovery

```python
import numpy as np

kT, m, g1, tau = 1.0, 1.0, 1.0, 1.0                 # K(t) = (g1/tau) exp(-t/tau)
dt, n_steps, n_part = 0.005, 4000, 4000
rng = np.random.default_rng(1)

v = rng.normal(0.0, np.sqrt(kT / m), n_part)
z = rng.normal(0.0, np.sqrt(kT * g1 / tau), n_part)  # stationary variance of z
v0, z0, x = v.copy(), z.copy(), np.zeros(n_part)
sz = np.sqrt(2.0 * kT * g1) / tau
Cv, msd, Czz, Czv = (np.empty(n_steps + 1) for _ in range(4))
Cv[0], msd[0], Czz[0], Czv[0] = np.mean(v * v0), 0.0, np.mean(z * z0), np.mean(z * v0)
for i in range(1, n_steps + 1):
    v = v + dt * z / m                               # symplectic-Euler ordering
    x = x + dt * v
    z = z - dt * (z + g1 * v) / tau + np.sqrt(dt) * sz * rng.standard_normal(n_part)
    Cv[i], msd[i] = np.mean(v * v0), np.mean(x * x)
    Czz[i], Czv[i] = np.mean(z * z0), np.mean(z * v0)
t = dt * np.arange(n_steps + 1)

# exact C_v(t): d/dt (C_v, C_zv) = A (C_v, C_zv), C_v(0) = kT/m, C_zv(0) = 0
A = np.array([[0.0, 1.0 / m], [-g1 / tau, -1.0 / tau]])
w, V = np.linalg.eig(A)
c = np.linalg.solve(V, np.array([kT / m, 0.0]))
Cv_exact = np.real(np.array([(V @ (c * np.exp(w * ti)))[0] for ti in t]))
print("max |C_v - exact|:", np.max(np.abs(Cv - Cv_exact)))
D = np.polyfit(t[n_steps // 2:], msd[n_steps // 2:], 1)[0] / 2.0
print("D from MSD = %.3f (kT/g1 = %.3f)" % (D, kT / g1))

# kernel from force/velocity correlators, eq. (3), trapezoid marching on a coarser grid; F = z here
sub, nk = 10, 300
tc, Cff, Cfv = t[::sub], Czz[::sub], Czv[::sub]
h = tc[1] - tc[0]
K = np.zeros(nk)
K[0] = Cff[0] / kT
for i in range(1, nk):
    conv = h * (0.5 * K[0] * Cfv[i] + sum(K[j] * Cfv[i - j] for j in range(1, i)))
    K[i] = (Cff[i] - conv) / kT
for q in (0.0, 0.5, 1.0, 2.0):
    i = int(round(q / h))
    print("t=%.1f  K_rec=%.3f  K_true=%.3f  raw <FF>/kT=%.3f" % (q, K[i], (g1 / tau) * np.exp(-q / tau), Cff[i] / kT))
```

Expected output: `max |C_v - exact|` of order 0.03 (statistical), `D` near 1.0, `K_rec` within a few percent of
`K_true` for `t ≤ 2`, and a raw `⟨FF⟩/kT` that does not follow `K_true` (it turns negative).
