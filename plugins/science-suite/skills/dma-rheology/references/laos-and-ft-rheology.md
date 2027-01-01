# LAOS and FT Rheology: Definitions, Checks, Fitting

Strain-controlled oscillatory shear, steady periodic state, γ(t) = γ₀ sin ωt, γ̇ = γ̇₀ cos ωt with γ̇₀ = γ₀ω. Stress-controlled (LAOStress) analysis has the same structure with the roles of strain and stress exchanged; do not mix the two sets of definitions.

## 1. Fourier series

If σ(γ, γ̇) = −σ(−γ, −γ̇) holds in the steady state, only odd harmonics occur:

```text
σ(t) = γ₀ Σ_{n odd} [ G'ₙ sin(nωt) + G''ₙ cos(nωt) ]
```

- `G'₁, G''₁` coincide with the SAOS moduli as γ₀ → 0. At finite γ₀ they are first-harmonic moduli, not linear moduli.
- FT rheology reports `Iₙ/I₁`, with `Iₙ = γ₀ √(G'ₙ² + G''ₙ²)` the magnitude of the nth harmonic of the stress.
- Even harmonics violate the symmetry. Causes: wall slip, edge fracture or sample loss, drifting or aging sample (non-periodic), instrument offset, normal-force coupling into the torque. A strong even harmonic means the measurement is suspect, not that the material is exotic.
- Energy dissipated per cycle: `∮ σ dγ = π γ₀² G''₁`. Higher harmonics integrate to zero over a cycle.

## 2. MAOS scaling

At lowest order the nth harmonic scales as γ₀ⁿ, so `I₃/I₁ ∝ γ₀²` and `I₅/I₁ ∝ γ₀⁴`, and `G'₁(γ₀) − G'₁(0) ∝ γ₀²`. Define `Q(ω, γ₀) = (I₃/I₁)/γ₀²`; its γ₀ → 0 plateau `Q₀(ω)` is a frequency-dependent material function. Practical use:

1. Sweep γ₀ at fixed ω on a log grid. Plot `I₃/I₁` against γ₀ on log-log axes.
2. The MAOS window is where the slope is 2. Below it the data sit at the noise floor (slope < 2); above it higher harmonics and a changing slope mark LAOS.
3. Read `Q₀` from the plateau of Q. Repeat over ω to get `Q₀(ω)`, a curve a model must reproduce with the same parameters that fit G*(ω).

## 3. Chebyshev decomposition and intra-cycle measures

With `x = γ/γ₀`, `y = γ̇/γ̇₀`:

```text
σ'(x)  = γ₀  Σ eₙ Tₙ(x),   eₙ = (−1)^((n−1)/2) G'ₙ
σ''(y) = γ̇₀ Σ vₙ Tₙ(y),   vₙ = G''ₙ / ω            (n odd)
```

using `Tₙ(sin θ) = (−1)^((n−1)/2) sin nθ` and `Tₙ(cos θ) = cos nθ` for odd n. σ' = [σ(γ, γ̇) + σ(γ, −γ̇)]/2 is a single-valued function of strain; σ'' = [σ(γ, γ̇) + σ(−γ, γ̇)]/2 a single-valued function of rate.

```text
G'_M = Σ n G'ₙ                      (dσ'/dγ at γ = 0)
G'_L = Σ (−1)^((n−1)/2) G'ₙ         (σ'/γ at |γ| = γ₀)
η'_M = (1/ω) Σ (−1)^((n−1)/2) n G''ₙ   (dσ''/dγ̇ at γ̇ = 0)
η'_L = (1/ω) Σ G''ₙ                 (σ''/γ̇ at |γ̇| = γ̇₀)
S = (G'_L − G'_M)/G'_L,   T = (η'_L − η'_M)/η'_L
```

Keeping n = 1, 3 only: `S = 4e₃/(e₁ + e₃) ≈ 4e₃/e₁` and `T = 4v₃/(v₁ + v₃) ≈ 4v₃/v₁`. Signs: `e₃ > 0` (G'₃ < 0) is intra-cycle stiffening; `v₃ > 0` (G''₃ > 0) is intra-cycle thickening. A cubic elastic law σ = Gγ + bγ³ with b > 0 gives `G'₃ = −bγ₀²/4`, hence S > 0.

Limits of the decomposition:
- It is a re-expression of one waveform. σ' is not stored energy and σ'' is not dissipated energy (§1: only `G''₁` dissipates).
- With significant n ≥ 5 content, S and T no longer reduce to the 3rd-harmonic ratios; use the full sums.
- Everything depends on (ω, γ₀). One (S, T) pair at one frequency says nothing about another.
- No unique constitutive law follows. The informative step is a model whose predicted `Gₙ'`, `Gₙ''` (or `Q₀(ω)`) match all (ω, γ₀) at once.

## 4. Acquisition and artefact checklist

- Record the raw strain and torque (or stress) waveforms. Firmware harmonics hide windowing and filtering.
- Use an integer number of cycles in the FFT; otherwise spectral leakage puts the fundamental into neighbouring bins and inflates `I₃/I₁`.
- Discard start-up cycles; confirm stationarity by comparing the stress waveform of successive cycles. Per-cycle harmonics also give a noise estimate for every `G'ₙ`, `G''ₙ`.
- Measure the noise floor and instrument nonlinearity of `I₃/I₁` on a Newtonian oil: any apparent `I₃/I₁` there is the instrument.
- At high ω and low torque, fixture and sample inertia distort the waveform; correct the raw signal or limit ω.
- Check even harmonics (≈ noise) and, after the run, repeat one SAOS point: a changed G' means the run altered the sample.
- Fix thermal and shear history before every sweep; report it with the data.

## 5. Checked decomposition (numpy only; run with `python3 -I`)

Synthesises a stress with known harmonics, recovers them by FFT over whole cycles, and checks `G'_M`, `G'_L`, `η'_M`, `η'_L` and the cycle energy against slopes and values read directly off the waveform. Output: `G'_M=89.5 G'_L=104.3 S=+0.142 | eta'_M=16.50 eta'_L=20.90 T=+0.211 | E_cycle=31.416 (pi g0^2 G''_1 = 31.416)`.

```python
import numpy as np

omega, g0, N, ncyc = 2.0, 0.5, 4096, 4                       # N samples per cycle, whole cycles
t = np.arange(N * ncyc) / N * (2 * np.pi / omega)
gam, rate = g0 * np.sin(omega * t), g0 * omega * np.cos(omega * t)
Gp, Gpp = {1: 100.0, 3: -4.0, 5: 0.3}, {1: 40.0, 3: 2.0, 5: -0.2}
clean = g0 * sum(Gp[n] * np.sin(n * omega * t) + Gpp[n] * np.cos(n * omega * t) for n in Gp)
noisy = clean + np.random.default_rng(0).normal(0, 1e-3, t.size)

F = np.fft.rfft(noisy) / t.size * 2
def harm(n):                                                  # sin -> -i, cos -> +1
    c = F[n * ncyc]
    return -c.imag / g0, c.real / g0                          # (G'_n, G''_n)
for n in Gp:
    assert np.allclose(harm(n), (Gp[n], Gpp[n]), atol=1e-2)

s = lambda n: (-1) ** ((n - 1) // 2)
GM, GL = sum(n * Gp[n] for n in Gp), sum(s(n) * Gp[n] for n in Gp)
etaM, etaL = sum(s(n) * n * Gpp[n] for n in Gpp) / omega, sum(Gpp.values()) / omega

i = np.arange(t.size); idx = (N // 2 - i) % N + (i // N) * N  # same strain, opposite rate: t -> T/2 - t
sig_el = 0.5 * (clean + clean[idx]); sig_vi = clean - sig_el
x, y = gam / g0, rate / (g0 * omega)
slope = lambda u, v, w: np.polyfit(u[abs(u) < .05], v[abs(u) < .05], 1)[0] / w
checks = [(GM, slope(x, sig_el, g0)), (GL, sig_el[N // 4] / gam[N // 4]),
          (etaM, slope(y, sig_vi, g0 * omega)), (etaL, sig_vi[N] / rate[N])]
assert all(abs(a / b - 1) < 2e-3 for a, b in checks)
Ed = np.trapezoid(clean[:N + 1], gam[:N + 1])
assert abs(Ed / (np.pi * g0**2 * Gpp[1]) - 1) < 1e-3
print(f"G'_M={GM:.1f} G'_L={GL:.1f} S={(GL - GM) / GL:+.3f} | eta'_M={etaM:.2f} eta'_L={etaL:.2f} T={(etaL - etaM) / etaL:+.3f}"
      f" | E_cycle={Ed:.3f} (pi g0^2 G''_1 = {np.pi * g0**2 * Gpp[1]:.3f})")
```

## 6. Fitting a model to oscillatory harmonics

1. Choose targets with honest errors: per-cycle `G'ₙ`, `G''ₙ` for n = 1, 3 (and 5 if above noise) at each (ω, γ₀); the spread over stationary cycles is the measurement error. Fit the SAOS limit and MAOS/LAOS data with one parameter set.
2. Models with a structure variable (bound-fraction kinetics, strain-dependent breakage; see `science-suite:constitutive-equations`, `references/history-dependent-models.md`) have no closed-form harmonics. Integrate over start-up plus analysis cycles, discard the start-up, FFT the rest. In JAX this is Diffrax with an implicit solver (stiff when bond kinetics are fast) and a tight tolerance, since harmonic amplitudes of order 10⁻³ of the fundamental need a solver error far below that.
3. Point estimate with Optimistix least squares (`science-suite:jax-optimization-pro`); then sample with NumPyro and check R-hat, ESS and BFMI with ArviZ (`science-suite:numpyro-core-mastery`). Correlated parameters (rate constant and number density) are the norm: report the posterior of the derived quantities, not marginals of each.

```python
# illustrative, not run: simulate() is a user-supplied differentiable forward model
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

numpyro.enable_x64()                              # float64: harmonics near 1e-3 of the fundamental

def model(gamma0, omega, y_obs, y_sd, simulate):
    """y = [G'_1, G''_1, I3/I1 ...] per (gamma0, omega); theta = log-parameters."""
    theta = numpyro.sample("theta", dist.Normal(jnp.zeros(4), 3.0))
    numpyro.sample("y", dist.Normal(simulate(theta, gamma0, omega), y_sd), obs=y_obs)
```

Identifiability is checked by profiling or by the posterior. Heuristic: breakage and recovery rates are best constrained when the Deborah number De = ωτ_b and, for force-activated breakage, the Weissenberg number Wi = γ₀ωτ_b are of order 1 or larger. For ωτ_b ≪ 1 the data fix only the product G τ_b (the viscosity η₀), not G and τ_b separately.

## 7. Reading history with oscillatory protocols

- Up/down amplitude sweep: the difference between branches measures structural change per sweep; repeat the sweep to see whether it converges to a reproducible loop (steady training state) or keeps drifting (aging).
- LAOS then SAOS: a large-amplitude burst of fixed duration and γ₀, then a SAOS time sweep at γ₀ well inside LVE. The relaxation of G'(t) toward its pre-burst value, as a function of burst amplitude and waiting time, is the memory readout. Heuristic: a recovery time that tracks the bond lifetime (and its temperature dependence) points to reversible association; one that grows with waiting time and never returns to the pre-burst value points to aging or irreversible damage. Test it by repeating at two temperatures.
- Payne-type amplitude dependence of filled systems is dynamic and recovers with rest; Mullins-type softening depends on the maximum previous deformation and is largely not recovered at rest. A protocol that changes G'₁(γ₀) only after previous large strain is the latter.
