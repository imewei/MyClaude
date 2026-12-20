# Time-resolved in situ series: kinetics, SVD, peaks, invariants, history

For a series of reduced curves I(q, t_k) recorded while a stimulus (temperature, strain, stress, shear, light, solvent) is applied. Reduction: [saxs-waxs-gisaxs-reduction.md](saxs-waxs-gisaxs-reduction.md). Models: [scattering-models-diagnostics.md](scattering-models-diagnostics.md). Dynamics from the same frames: [xpcs-analysis.md](xpcs-analysis.md). Oscillatory stimulus (phase-resolved analysis): [signal-processing](../../signal-processing/references/insitu-series-processing.md).

Labels: **established**, **heuristic**, **[verify]**. The code below ran (numpy, scipy, seeded, synthetic data).

## Contents
- Set up the data matrix and the stimulus axis
- First look: distance map
- How many components: SVD with a noise threshold
- Kinetics from a two-state series (worked example)
- Beyond two states
- Tracking peaks and invariants
- History and memory read-outs
- Pitfalls

## Set up the data matrix and the stimulus axis

- Matrix D (n_q × n_t) on one q-grid, with σ for every element. Reduce every frame with the same calibration, mask and normalization; interpolate onto a common q-grid only after reduction, and keep the σ interpolated in quadrature.
- Time stamp each frame at mid-exposure. Interpolate the stimulus log (strain, stress, temperature, torque) at those times with `np.interp`; synchronize the instrument clocks first (a constant offset between detector and rheometer or stage clocks shifts every correlation with the stimulus).
- Exposure smearing: a frame integrates the structure over T_e. Require |dS/dt|·T_e small compared with the stimulus change that alters the structure, or the curve mixes states. Normalize each frame by its monitor and transmission.
- Frame variance is counting variance: a q-bin holding n counts has relative noise ~1/√n; summing M frames improves it by √M at the cost of time resolution. With a history-dependent response, bin by stimulus value, not by time.

## First look: distance map

The distance between frames i and j in units of noise, D_ij = ⟨(I_i − I_j)²/(σ_i² + σ_j²)⟩_q, is about 1 for statistically identical frames when σ is correct (Gaussian approximation, high counts). Plotting D as a matrix is the structural analog of a two-time map: blocks near 1 are stationary structure, bands show transitions, and a distant frame returning to near 1 against an earlier one is a return to a previous structure. A visible off-diagonal return is the first quick test for structural memory (see below).

## How many components: SVD with a noise threshold

Scale each element by its σ (after removing the mean curve per q, or not, as below). For an n_q × n_t matrix of independent unit-variance noise the largest singular value is about √n_q + √n_t (random-matrix edge, established). Singular values clearly above that edge are signal; those at or below it are noise. Also inspect the autocorrelation of the right singular vectors: a signal component varies smoothly in time, a noise component does not (heuristic).

Limits: the threshold assumes known, accurate σ; a wrong σ moves the edge. SVD is unweighted per element, so heteroscedastic data need the explicit scaling; with strongly varying σ prefer a weighted low-rank fit. The rank counts independent curve shapes, not species: nonlinear changes (a peak that shifts or broadens continuously) need several components.

## Kinetics from a two-state series (worked example)

Linear mixing, I(q,t) = Σ_k c_k(t) I_k(q), holds when scattering from the states adds incoherently: dilute, or states with no cross-interference. It fails when the states interact (a changing S(q) multiplies, not adds) or when particle size changes continuously. For a two-state conversion with known end members and constant total absolute scale (closure c_A + c_B = 1), each frame gives a one-parameter weighted least-squares fraction x with σ_x = 1/√(Σ_q w dI²), w = 1/(model variance). The fraction is then fit with a kinetic law, here JMAK (Avrami) x = 1 − exp[−(kt)^n], valid for nucleation and growth under constant conditions (established, isothermal); first-order kinetics is n = 1.

```python
import numpy as np
from scipy.optimize import curve_fit

rng = np.random.default_rng(0)
q = np.linspace(0.01, 0.30, 120)                      # 1/Angstrom
t = np.linspace(0, 200, 100)                          # s
def sphere(q, R):
    x = q * R
    return (3 * (np.sin(x) - x * np.cos(x)) / x**3) ** 2
I_A = 800 / (1 + (25 * q) ** 2) + 5                   # expected counts per frame and q-bin, state A
I_B = 300 * sphere(q, 40.0) + 5                       # state B
k_true, n_true = 0.02, 2.0
x_true = 1 - np.exp(-(k_true * t) ** n_true)          # JMAK conversion
D_exp = (1 - x_true)[None, :] * I_A[:, None] + x_true[None, :] * I_B[:, None]
N = rng.poisson(D_exp).astype(float)                  # (n_q, n_t) Poisson counts

# 1. rank: scale entries by sigma, compare singular values with the noise edge sqrt(n_q) + sqrt(n_t)
sig = np.sqrt(np.maximum(D_exp, 1.0))                 # model sigma; with real data use a smoothed estimate
Z = (N - N.mean(1, keepdims=True)) / sig              # remove the mean curve, keep fluctuations
s = np.linalg.svd(Z, compute_uv=False)
edge = np.sqrt(Z.shape[0]) + np.sqrt(Z.shape[1])
print("top singular values", np.round(s[:4], 1), " noise edge", round(edge, 1))
assert s[0] > 3 * edge and s[1] > 3 * edge and s[2] < 1.1 * edge   # two components

# 2. projection onto known end members (closure c_A + c_B = 1), Poisson weights from the current model
dI = I_B - I_A
x_hat = np.full(t.size, 0.5)
for _ in range(2):
    xc = np.clip(x_hat, 0, 1)                         # clip only inside the variance model
    var = (1 - xc)[None, :] * I_A[:, None] + xc[None, :] * I_B[:, None]
    w = 1 / var
    den = np.sum(w * dI[:, None] ** 2, axis=0)
    x_hat = np.sum(w * (N - I_A[:, None]) * dI[:, None], axis=0) / den
sx = 1 / np.sqrt(den)                                 # per-frame standard error of x_hat

# 3. kinetics: JMAK x(t) = 1 - exp(-(k t)^n)
jmak = lambda t, k, n: 1 - np.exp(-(k * t) ** n)
p, C = curve_fit(jmak, t[1:], x_hat[1:], p0=[0.03, 1.5], sigma=sx[1:], absolute_sigma=True,
                 bounds=([1e-4, 0.3], [1.0, 6.0]))
chi2r = np.sum(((x_hat[1:] - jmak(t[1:], *p)) / sx[1:]) ** 2) / (t.size - 1 - 2)
print("k = %.5f +- %.5f (true %.3f), n = %.2f +- %.2f (true %.1f), chi2_red = %.2f, corr(k,n) = %.2f" %
      (p[0], np.sqrt(C[0, 0]), k_true, p[1], np.sqrt(C[1, 1]), n_true, chi2r, C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])))
assert abs(p[0] - k_true) < 5 * np.sqrt(C[0, 0]) and abs(p[1] - n_true) < 5 * np.sqrt(C[1, 1])

# 4. frame-frame distance in units of noise: about 1 for statistically identical frames
def frame_distance(N, sigma):
    """D[i, j] = mean_q (N_i - N_j)^2 / (sigma_i^2 + sigma_j^2); N, sigma have shape (n_q, n_t)."""
    n_t = N.shape[1]
    D = np.empty((n_t, n_t))
    for i in range(n_t):
        D[i] = np.mean((N[:, [i]] - N) ** 2 / (sigma[:, [i]] ** 2 + sigma**2), axis=0)
    return D
dm = frame_distance(N, np.sqrt(D_exp))
off = ~np.eye(5, dtype=bool)
print("distance map: early-early", round(dm[:5, :5][off].mean(), 2), " early-late", round(dm[:5, -5:].mean(), 1))
```

Result of the run: singular values 451 and 77 above an edge of 21.0 (third value 20.9), k = 0.02004 ± 0.00005 (true 0.020), n = 1.98 ± 0.01 (true 2.0), χ²_red = 0.96, correlation of (k, n) −0.37, distance 0.97 between early frames and 54 between early and late. With real data the end members are themselves measured and carry error; propagate that or fit them jointly. Hand-off for a full posterior: NumPyro with a Poisson likelihood ([data-analysis](../../data-analysis/references/uncertainty-and-bayesian-fits.md)); for kinetic ODE models, a Diffrax solve inside the model [illustrative, not run].

## Beyond two states

- Multivariate curve resolution by alternating least squares (MCR-ALS) or non-negative matrix factorization gives component curves I_k(q) and weights c_k(t) with non-negativity and optional closure constraints. The factorization has rotational ambiguity: any invertible mixing of components that stays non-negative fits equally well. Anchor with measured end members, known compositions, or smoothness, and report the range of admissible solutions, not one.
- Evolving factor analysis (singular values of growing sub-series) shows when a component appears or disappears.
- If component curves must be physical models (spheres, chains, peaks), fit a global model to all frames with shared parameters and time-dependent amplitudes instead of factorizing.

## Tracking peaks and invariants

- Peak model per frame: peak (Gaussian, Lorentzian or pseudo-Voigt) on a baseline, fit in the same q-window with the same constraints. Record q*, FWHM, area and the covariance. Spacing d = 2π/q*.
- Weak or noisy peaks: per-frame fits bias width and position. Fit all frames together with parameters that vary smoothly in time (or share the width), or sum frames in windows before fitting.
- Warm-start each fit from the previous frame and also run the series in reverse; disagreement means a local minimum or path dependence of the fitting procedure.
- Invariant Q(t) = ∫q²I dq on absolute scale (with the extrapolations in [scattering-models-diagnostics.md](scattering-models-diagnostics.md)) follows phase fraction or contrast independent of morphology; the Porod constant K_P follows interface area. A change in the measured peak area with constant Q is a rearrangement; a change in both is a change in contrast or fraction.
- Integrated intensity in a narrow q-window is a quick proxy but conflates peak shift with growth; use it only for screening.
- Crystallinity growth from WAXS peak area follows JMAK-like laws under constant conditions; under a changing stimulus use the stimulus-resolved quantity, not the Avrami form.

## History and memory read-outs

- Resample structure parameters onto the stimulus axis (strain, stress, temperature) with arrows for the sweep direction. An open loop in q*(stimulus) or Q(stimulus) is hysteresis; its area ∮ q* dS is a scalar to compare across histories.
- Return-point test: reach the same stimulus value by different histories. The distance D between the curves (above) near 1 means no structural difference within noise; D significantly above 1, consistently over q, is a structural memory signal. A scale mismatch from transmission or monitor drift also raises D, so check Q and the high-q background first.
- Reproducibility control: repeat one history and compute D between repeats. A difference between histories counts only if it exceeds the repeat-to-repeat distance.
- Writing and reading a memory: define the training (amplitude, number of cycles, rest), record the response, then probe with a small stimulus that does not itself change the structure (a probe that leaves D to the unprobed state near 1) and read out q*, Q or the low-q slope. Dose per spot must stay fixed across the protocol.
- For memory signatures in the dynamics (XPCS), compare g₂ and two-time maps across the same stages ([xpcs-analysis.md](xpcs-analysis.md)).

## Pitfalls

- Beam damage and drift look like kinetics. Run a control series with no stimulus, and one on a fresh spot.
- Normalization errors (transmission changing as the sample swells, monitor missing) mimic changes of I(0) and Q.
- Treating unweighted SVD rank as species count.
- Fitting a smooth monotonic kinetic law to x(t) that has an induction time or two stages: inspect residuals against time.
- Averaging frames across a transition: the average is a mixture, not an intermediate state.

See also: [rheo-xpcs](../../rheo-xpcs/SKILL.md) (XPCS under shear or flow: advective envelope and protocols); [gisaxs-dwba-fitting](../../gisaxs-dwba-fitting/SKILL.md) (GISAXS Born versus DWBA modelling and fitting); [parameter-identifiability](../../parameter-identifiability/SKILL.md) (profile likelihood and Fisher information: whether the data determine the parameters).
