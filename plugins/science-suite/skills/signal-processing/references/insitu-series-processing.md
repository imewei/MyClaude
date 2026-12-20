# Signal processing for in situ scattering series

Processing of intensity series and 1D profiles taken during a stimulus: lock-in (harmonic) demodulation for oscillatory drives, irregular time stamps, baselines and peak finding, truncated-SVD display. The physics of what to extract (kinetics, invariants, memory read-outs) is in [correlation-experimental-data](../../correlation-experimental-data/references/insitu-series.md); correlations (g₂, two-time) are in [correlation-computational-methods](../../correlation-computational-methods/references/xpcs-correlators.md).

The block below ran (numpy, scipy, seeded synthetic data).

## Contents
- Lock-in demodulation of a modulated series
- Irregular time stamps
- Baseline and peak position
- Truncated SVD for display
- Spectral checks on an intensity trace
- Pitfalls

## Lock-in demodulation of a modulated series

When the stimulus is periodic at frequency f (oscillatory shear or strain, temperature or light modulation), a structural quantity y(t) (intensity in a q-window, peak position, invariant) responds as y = y₀ + Σ_n A_n cos(2π n f t + φ_n). The harmonic amplitudes and phases are the in situ analogues of a linear and nonlinear response: A₁ and φ₁ give the in-phase and out-of-phase (lagging) structural response, higher harmonics give nonlinearity. Estimate them by linear least squares on cos and sin terms: with y = A cos(ωt + φ), the coefficients are c = A cos φ and s = −A sin φ, so φ = atan2(−s, c).

- Time stamps are mid-exposure. A frame that averages over an exposure T multiplies harmonic n by sinc(n f T) = sin(π n f T)/(π n f T); divide it out (the phase is unchanged for mid-exposure stamps).
- Aliasing: harmonics need n f < f_frame/2 (a frame rate that is an integer multiple of f, as in the code below, is fine). The degenerate case is a frame period equal to a whole number of drive periods: every frame then lands on the same phase and the waveform within a cycle is not sampled. Keep the frame period away from integer multiples of 1/f when the within-cycle waveform matters, or bin by phase over many cycles.
- Phase-binning instead of fitting: bin frames by (t f mod 1) and average within bins; the bin width sets a smearing equal to the exposure effect above.
- The stimulus phase must come from the instrument log, not from nominal settings; report phases relative to the measured stimulus (strain or stress) signal, which can itself be nonsinusoidal at large amplitude. Demodulate the stimulus with the same code and subtract its phase.
- Uncertainty: the covariance of the least-squares fit (residual variance times (AᵀA)⁻¹) gives the amplitude error for A ≫ σ; with Poisson data use weights.
- Transients: discard the first cycles after a start or amplitude change, or fit them separately; the demodulation assumes steady periodic response.

## Irregular time stamps

Lomb-Scargle (`scipy.signal.lombscargle`, which takes angular frequencies) estimates a periodogram of unevenly sampled data without resampling. Resampling by interpolation smooths the signal and shifts phases. For detector frames at a fixed rate with occasional dropped frames, the least-squares demodulation above already handles missing points.

## Baseline and peak position

- Asymmetric least squares baseline: minimize Σ wᵢ(yᵢ − zᵢ)² + λ Σ (Δ²zᵢ)² with weights p above the baseline and 1 − p below (p about 0.001-0.1, λ about 10²-10⁹; both are tuned by eye on a few frames and then frozen for the series).
- Smooth only for detection: a Savitzky-Golay filter is fine for `find_peaks`, but smoothing before fitting correlates the points and biases widths and areas. Quote peak parameters from a fit to the unsmoothed data with Poisson weights, using the peak found here as the starting guess.
- Parabolic refinement of the maximum gives sub-bin positions for tracking and screening; the precision is limited by noise and bin width, and a fit is more reliable for weak peaks.
- Use identical baseline and peak settings for every frame of a series; changing them changes the result.

## Truncated SVD for display

Reconstruct a curve series from the first k components of D/σ (k from the noise-edge rule in the in situ series reference) for plotting and for locating features. It suppresses noise but also smooths real small features and correlates frames; error bars and fits use the raw data.

## Spectral checks on an intensity trace

Compute a Welch PSD of the ROI-mean intensity versus frame (see the parent skill's `welch`). Narrow lines at the mains frequency or at mechanical vibration frequencies add oscillations to g₂; a decaying 1/f trend means slow beam drift. Two-time normalization by the frame mean removes common multiplicative fluctuations (see the xpcs-analysis reference), but not oscillations in the sample position.

## Code

```python
import numpy as np
from scipy.signal import find_peaks, savgol_filter, lombscargle
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

def demodulate(t, y, f_drive, harmonics=(1, 2, 3), t_exp=0.0):
    """Mean, and amplitude/phase/uncertainty at n*f_drive, by least squares on cos and sin terms.
    t = mid-exposure times (uniform or not). y = A cos(2 pi n f t + phi): c = A cos(phi), s = -A sin(phi).
    A boxcar exposure t_exp multiplies harmonic n by sinc(n f t_exp); divided out here."""
    cols = [np.ones_like(t)]
    for n in harmonics:
        cols += [np.cos(2 * np.pi * n * f_drive * t), np.sin(2 * np.pi * n * f_drive * t)]
    A = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    s2 = np.sum((y - A @ coef) ** 2) / (len(y) - A.shape[1])
    cov = s2 * np.linalg.inv(A.T @ A)
    out = {}
    for i, n in enumerate(harmonics):
        c, s = coef[1 + 2 * i], coef[2 + 2 * i]
        att = np.sinc(n * f_drive * t_exp)
        out[n] = dict(amp=np.hypot(c, s) / att, phase=np.arctan2(-s, c), amp_err=np.sqrt(cov[1 + 2 * i, 1 + 2 * i]) / att)
    return coef[0], out

def als_baseline(y, lam=1e5, p=0.01, n_iter=10):
    """Asymmetric least squares baseline: weights p above the baseline, 1-p below; lam sets stiffness."""
    L = len(y)
    D = diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(L, L - 2))
    P = lam * (D @ D.T)
    w = np.ones(L)
    for _ in range(n_iter):
        z = spsolve((diags(w) + P).tocsc(), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z

# drive 0.5 Hz, frames every 0.25 s with 0.2 s exposure, harmonics 1 and 2 (Nyquist 2 Hz)
rng = np.random.default_rng(6)
f, dt, t_exp = 0.5, 0.25, 0.2
t = (np.arange(400) + 0.5) * dt
sub = np.linspace(-t_exp / 2, t_exp / 2, 41)                      # fine grid inside each exposure
sig = lambda tt: 1000 + 60 * np.cos(2 * np.pi * f * tt + 0.7) + 15 * np.cos(2 * np.pi * 2 * f * tt - 1.2)
y = rng.poisson(sig(t[:, None] + sub[None, :]).mean(axis=1)).astype(float)
I0, res = demodulate(t, y, f, harmonics=(1, 2), t_exp=t_exp)
print("mean %.1f; harmonic 1: A = %.1f +- %.1f (true 60), phi = %.2f (0.70); harmonic 2: A = %.1f +- %.1f (true 15), phi = %.2f (-1.20)" %
      (I0, res[1]["amp"], res[1]["amp_err"], res[1]["phase"], res[2]["amp"], res[2]["amp_err"], res[2]["phase"]))
assert abs(res[1]["amp"] - 60) < 4 * res[1]["amp_err"] and abs(res[2]["amp"] - 15) < 4 * res[2]["amp_err"]
raw1 = demodulate(t, y, f, harmonics=(1, 2), t_exp=0.0)[1]
print("without exposure correction: harmonic 1 %.1f, harmonic 2 %.1f" % (raw1[1]["amp"], raw1[2]["amp"]))

# irregular time stamps: Lomb-Scargle finds the drive without resampling
ti = np.sort(rng.uniform(0, 100, 300))
yi = 1000 + 60 * np.cos(2 * np.pi * f * ti + 0.7) + rng.normal(0, 20, ti.size)
freqs = np.linspace(0.05, 2.0, 2000)
power = lombscargle(ti, yi - yi.mean(), 2 * np.pi * freqs)        # takes angular frequencies
print("Lomb-Scargle peak at %.3f Hz (true %.2f)" % (freqs[np.argmax(power)], f))
assert abs(freqs[np.argmax(power)] - f) < 0.02

# baseline and peak position on a noisy profile (finding peaks only; fit before quoting numbers)
q = np.linspace(0.05, 0.5, 450)
prof = 200 * np.exp(-q * 6) + 80 * np.exp(-0.5 * ((q - 0.30) / 0.012) ** 2) + rng.normal(0, 1.5, q.size)
base = als_baseline(prof)
sm = savgol_filter(prof - base, 15, 3)                            # smoothing for detection only
pk, props = find_peaks(sm, prominence=20)
i = pk[np.argmax(props["prominences"])]
y0, y1, y2 = sm[i - 1], sm[i], sm[i + 1]
q_star = q[i] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (q[1] - q[0])   # parabolic refinement
print("peak at q* = %.4f (true 0.3000), found %d peak(s)" % (q_star, len(pk)))
assert abs(q_star - 0.30) < 0.003 and len(pk) == 1

# truncated-SVD denoising of a curve series (display and peak finding only; never feed it to a fit)
def svd_denoise(D, sigma, k):
    """Rank-k reconstruction of D (n_q, n_t) computed on D/sigma; sigma has the shape of D."""
    U, s, Vt = np.linalg.svd(D / sigma, full_matrices=False)
    return sigma * ((U[:, :k] * s[:k]) @ Vt[:k])

qq = np.linspace(0.01, 0.3, 100); tt = np.linspace(0, 1, 60)
clean = 500 * np.exp(-0.5 * ((qq[:, None] - (0.10 + 0.05 * tt[None, :])) / 0.02) ** 2) + 50       # moving peak
noisy = rng.poisson(clean).astype(float)
den = svd_denoise(noisy, np.sqrt(clean), 4)
e0, e1 = np.sqrt(np.mean((noisy - clean) ** 2)), np.sqrt(np.mean((den - clean) ** 2))
print("rms error vs truth: raw %.2f, rank-4 %.2f" % (e0, e1))
assert e1 < 0.6 * e0
```

Result of the run: harmonic 1 A = 58.4 ± 2.3 (true 60) and φ = 0.69 (0.70); harmonic 2 A = 17.7 ± 2.4 (true 15) and φ = −1.19 (−1.20); without the exposure correction 57.4 and 16.6; Lomb-Scargle peak at 0.500 Hz; q* = 0.2999 against 0.3000; rank-4 reconstruction rms error 4.7 against 11.7 for the raw counts.

## Pitfalls

- Reading harmonic amplitudes without checking aliasing and exposure attenuation.
- Fitting smoothed or baseline-subtracted profiles with a model that includes its own baseline: the baseline is counted twice.
- Phase referenced to the nominal drive rather than the measured stimulus.
- Treating the SVD-denoised series as data.
- Interpolating unevenly sampled data to a grid before spectral analysis.
