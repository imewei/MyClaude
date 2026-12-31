---
name: correlation-math-foundations
disable-model-invocation: true
description: Mathematical foundations of correlation functions including two-point C(r), higher-order χ₄(t), cumulants, Fourier/Laplace/wavelet transforms, Wiener-Khinchin theorem, Ornstein-Zernike equations, fluctuation-dissipation theorem, and Green's functions, plus intensity correlations for coherent scattering (Siegert relation g₂ = 1 + β|g₁|², speckle and photon-count statistics, intermediate scattering function, two-time C(t₁,t₂) and aging). Use when developing correlation theory or connecting microscopic correlations to macroscopic response; fitting measured g₂ goes to correlation-experimental-data.
---

# Mathematical Foundations of Correlation Functions

## Expert Agent

For theoretical derivations, Green's function analysis, and fluctuation-dissipation theorem applications, delegate to the expert agent:

- **`statistical-physicist`**: Unified specialist for Statistical Physics theory.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`
  - *Capabilities*: Linear response theory, Wiener-Khinchin theorem, and critical phenomena scaling.

## Two-Point Correlation

**Definition**: C(r) = ⟨φ(r)φ(0)⟩ - ⟨φ⟩²

| Property | Expression |
|----------|------------|
| Variance | C(0) = ⟨(δφ)²⟩ |
| Decay | C(r→∞) → 0 |
| Symmetry | C(r) = C(-r) |
| Time | C(t) = ⟨A(t)A(0)⟩ - ⟨A⟩² |

## Higher-Order

- **Three-point**: C³(r₁,r₂) = ⟨φ(0)φ(r₁)φ(r₂)⟩ - factorizable
- **Four-point**: χ₄(t) = N(⟨[C(0,t)]²⟩ - ⟨C(0,t)⟩²) with C the global overlap of N particles (dynamic heterogeneity)
- **Cumulants**: κ₂ (variance), κ₃ (skewness), κ₄ (non-Gaussian tails)

## Transforms

### Fourier
**Spatial**: C̃(k) = ∫ C(r) e^(ik·r) dr
**Temporal**: C̃(ω) = ∫ C(t) e^(iωt) dt

```python
def structure_factor(positions, box_size, k_max=10):
    bins = int(np.ceil(box_size * k_max / np.pi))  # Nyquist: the grid resolves up to pi * bins / box_size
    rho, _ = np.histogramdd(positions, bins=bins, range=[(0,box_size)]*3)
    return radial_average(np.abs(np.fft.fftn(rho - rho.mean()))**2 / len(positions))

def spectral_density(time_series, dt):
    C = np.correlate(time_series - time_series.mean(),
                     time_series - time_series.mean(), mode='full')
    C = C[len(C)//2:] / len(time_series)  # biased estimator, lags 0..N-1
    C_sym = np.concatenate([C, C[:0:-1]])  # even extension in FFT order (lags 0..N-1, -(N-1)..-1)
    return np.fft.rfftfreq(len(C_sym), dt), dt * np.fft.rfft(C_sym).real  # two-sided S(f) at f >= 0 (integrates to half the variance); for a one-sided PSD double every bin except f = 0
```

### Laplace & Wavelet
- **Laplace**: C̃(s) = ∫₀^∞ C(t) e^(-st) dt (relaxation spectra)
- **Wavelet**: W(a,b) = ∫ C(t) ψ*((t-b)/a) dt / √a (multi-scale)

## Wiener-Khinchin

S(ω) = ∫₋∞^∞ C(t) e^(-iωt) dt

| Application | Observable |
|-------------|------------|
| DLS | S(ω) from g₂(τ) |
| Johnson-Nyquist | Voltage correlations |

## Ornstein-Zernike

**Fourier**: h̃(k) = c̃(k) / [1 - ρc̃(k)]

| Closure | Use |
|---------|-----|
| Percus-Yevick | Hard spheres |
| HNC | Charged systems |

## Intensity Correlations (Coherent Scattering)

**Siegert**: g₂(τ) = ⟨I(0)I(τ)⟩/⟨I⟩² = 1 + β|g₁(τ)|², with g₁ = F(q,τ)/S(q) (intermediate scattering function) and β the speckle contrast (≈ 1/M for M averaged speckle modes). Exact for a zero-mean circular Gaussian field; fourth moments factorize (Isserlis).

| Field | g₂ - 1 |
|-------|--------|
| Gaussian, ergodic (homodyne) | β\|g₁\|² |
| Static speckle plus dynamic fraction f, pixel-ensemble average | β\|(1-f) + f g₁,d\|² |
| Deterministic reference field, dynamic fraction f (heterodyne) | β[2f(1-f) Re g₁,d + f²\|g₁,d\|²] |

Counts: var(k) = k̄ + βk̄²; g₂(0) - 1 = β + 1/k̄ (shot noise, exclude τ = 0). Two-time: C(t₁,t₂) reduces to g₂(τ) by band average only if it depends on t₂ - t₁ alone; aging gives τ_c ∝ t_w^μ. Finite exposure T multiplies β by 2(e^(-x) - 1 + x)/x², x = 2ΓT, for exponential g₁. Derivations, assumptions and a numerical check: `references/intensity-correlations.md`.

## Fluctuation-Dissipation

**FDT**: χ_AB(t) = -β d/dt ⟨A(t)B(0)⟩_eq (t > 0, perturbation H → H - hB; equivalently β ∂C/∂t' for C(t-t'))

| Response | Correlation |
|----------|-------------|
| σ (conductivity) | ⟨j(t)j(0)⟩ |
| χ (susceptibility) | ⟨M(t)M(0)⟩ |
| ε(ω) (dielectric) | Dipole |

**Non-equilibrium** (effective-temperature convention, e.g. aging glasses): χ(t,t') = ∂C/∂t' / (k_B T_eff), with T_eff defined from the response-vs-correlation slope (no universal inequality between T_eff and T); not a universal law

## Green's Functions

G(r,t) = ⟨φ(r,t)φ(0,0)⟩

| System | G(r,t) |
|--------|--------|
| Diffusion | (4πDt)^(-d/2) exp(-r²/4Dt) |
| DOS | ρ(ω) ∝ Im G(ω) |

## Finite-Size

| Regime | Behavior |
|--------|----------|
| ξ << L | Minimal effects |
| ξ ~ L | ξ(L) ~ L^ν |
| ξ >> L | Extrapolate L→∞ |

**Critical**: T_c(L) = T_c(∞) + aL^(-1/ν)

## Sum Rules

| Rule | Expression |
|------|------------|
| Compressibility | S(k→0) = ρkTκ_T |
| Number conservation | ρ∫[g(r)-1]dr = -1 at fixed N (S(k=0) = 0 zero mode); grand canonical: = ρkTκ_T - 1 |
| Moments | ⟨ω^n⟩ = i^n d^n/dt^n C(t)|_{t=0} |

**Constraints**: C(0) ≥ |C(t)|, χ(t<0) = 0, Kramers-Kronig

## Implementation

```python
class CorrelationAnalyzer:
    def two_point(self, data, max_lag=None):
        data = data - data.mean()
        C = np.correlate(data, data, mode='full')
        C = C[len(C)//2:] / C[len(C)//2]
        return C[:max_lag] if max_lag else C

    def cumulant(self, data, order):
        if order == 2: return np.var(data)
        elif order == 3: return np.mean((data - data.mean())**3)
        elif order == 4:
            return np.mean((data - data.mean())**4) - 3*np.var(data)**2
```

**Outcome**: Transform methods, FDT, Ornstein-Zernike, finite-size scaling, sum rules

---

## Python / JAX ecosystem

Correlation-function theory is ecosystem-agnostic once the formalism is fixed, but the convenience layer differs significantly between Julia and Python for symbolic derivations, FFT conventions, and moment-integral validation:

| Role | Package | Key API |
|---|---|---|
| Symbolic correlation algebra (derivations, character functions, sum rules) | **`sympy.stats`** | `Variance`, `Covariance`, `correlation`, `density`, `moment`, `cumulant`, `characteristic_function`, `mgf` |
| Wiener-Khinchin via FFT | **`scipy.signal`**, **`numpy.fft`**, **`pyfftw`** | `correlate`, `fftconvolve`, `welch`, `csd`, `coherence`; `rfft` / `irfft` for real signals |
| Cumulants and generating functions | **`mpmath`**, **`sympy`** | `bell_polynomial`, `cumulants_to_moments`, `partial_bell`, `hermite` |
| FDT response from equilibrium correlations | hand-rolled **`jax.grad`** of equilibrium correlator | derivative-of-correlator → response function; composes with `stochastic-dynamics` JAX ensemble pattern |
| Sum-rule / moment-integral validation | **`scipy.integrate`** | `quad`, `simpson`, `trapezoid` for moment integrals on fitted correlators |
| Ornstein-Zernike closure solvers | **`PyOZ`** (community), **`pyOZ-integrate`** | numerical PY / HNC / RY closures for pair correlation functions |

### Minimal pattern — Wiener-Khinchin in numpy + sympy

```python
import numpy as np
from scipy.signal import welch
from sympy.stats import Normal, cmoment

# Numerical Wiener-Khinchin: C(t) ↔ S(ω) via FFT
f, S = welch(signal, fs=fs, nperseg=2048, return_onesided=False)
C_t  = np.fft.ifft(S).real * fs               # S is a density per Hz: without fs, C(0) is not the variance

# Symbolic sanity check: cumulants of a sympy.stats variable
x = Normal("x", 0, 1)
print(cmoment(x, 4) - 3 * cmoment(x, 2) ** 2)  # Gaussian: kappa_4 = 0
```

> **Stay in symbolic Julia / DynamicalSystems** when the goal is closed-form Wiener-Khinchin, Ornstein-Zernike closures, or Green's-function algebra where MTK / Symbolics gives cleaner derivations. **Drop to `sympy.stats` + `scipy.signal`** when the formalism is well-defined and you need a numerical baseline or sum-rule validation against measured data. The JAX path is the right call only when the correlator itself is a `jit`-compiled callable downstream of a simulation (see `correlation-computational-methods` for the GPU pattern).

## Checklist

- [ ] Verify C(r) normalization: C(0) = variance and C(r -> inf) -> 0
- [ ] Confirm symmetry property C(r) = C(-r) holds in computed correlation functions
- [ ] Check Fourier transform conventions (sign, prefactor) match the physics domain
- [ ] Validate Wiener-Khinchin relation: S(omega) matches |FT[signal]|^2
- [ ] Ensure Ornstein-Zernike closure (PY, HNC) is appropriate for the pair interaction
- [ ] Verify fluctuation-dissipation theorem connects measured response to equilibrium correlations
- [ ] Check finite-size corrections when correlation length xi approaches system size L
- [ ] Confirm sum rules (compressibility, conservation) are satisfied within numerical tolerance
- [ ] Validate cumulant calculations: kappa_4 = <(delta phi)^4> - 3*var^2 (excess kurtosis)
- [ ] Before using g₂ = 1 + β|g₁|²: Gaussian field, no static or reference field, stationarity, ensemble = time average

## Further reading in this skill

- `references/intensity-correlations.md`: open for the Siegert derivation, static and heterodyne variants, speckle and photon-count statistics, exposure averaging, two-time functions and a runnable numerical check. Applied fitting and notation: `correlation-experimental-data/references/xpcs-analysis.md`.
