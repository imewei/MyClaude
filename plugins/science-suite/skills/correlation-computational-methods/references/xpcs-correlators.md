# XPCS correlators: normalization, multi-tau, two-time, errors, masked frames

Estimators for g₂ and two-time functions on a stack of detector frames restricted to one q-bin: `frames` has shape (n_t, n_pix). Notation and fit practice: [correlation-experimental-data](../../correlation-experimental-data/references/xpcs-analysis.md). Theory of the normalization and of finite statistics: [correlation-math-foundations](../../correlation-math-foundations/references/intensity-correlations.md). Frames stored as chunked arrays: [zarr-cloud-arrays](../../zarr-cloud-arrays/references/detector-frames.md).

All code below ran with numpy 2.x; the JAX variant is marked illustrative.

## Contents
- Why the plain autocorrelation is not g₂
- Reference implementation
- Checks that were run
- Choosing multi-tau or two-time
- Scaling to large stacks (JAX, illustrative)
- Pitfalls

## Why the plain autocorrelation is not g₂

`MultiTauCorrelator` and `fft_autocorrelation` in the parent skill return ⟨x(t)x(t+lag)⟩ for one signal, with the mean removed or not. XPCS needs, for each lag, the ensemble over the pixels of a q-bin and a **symmetric normalization**:

    g₂(k) = ⟨I_p(t) I_p(t+k)⟩_{p,t} / (⟨I_p(t)⟩_{p,t∈first} · ⟨I_p(t+k)⟩_{p,t∈second})

where the first and second averages run over the frames that appear as the first and second factor of that lag. Dividing by the global mean intensity squared instead biases g₂ when the mean drifts. Dividing each pixel by its own time average removes static speckle and the non-ergodic plateau (see the xpcs-analysis reference). Dropping the τ = 0 term avoids the shot-noise peak.

## Reference implementation

```python
import numpy as np
from scipy.signal import lfilter

def multitau_g2(frames, m=16):
    """Multi-tau g2 for a q-bin; frames (n_t, n_pix), m channels per level (even).
    Level l averages 2**l consecutive frames; lags are k * 2**l (frame units), k in 1..m-1 at l = 0 and
    m/2..m-1 above. Symmetric normalization: <I_t I_{t+k}> / (<I_t> <I_{t+k}>) over pixels and the frames used.
    Coarse levels correlate block averages of B = 2**l frames, so the value at lag k*B is a triangular-weighted average of g2 over +-(B-1) frames around that lag; for a convex decay it lies slightly above g2 (relative bias about (Gamma*B)**2/3 for exp(-2*Gamma*tau), 0.2 % at Gamma*B = 0.08), negligible unless the decay time is comparable to the block duration."""
    X = np.asarray(frames, float)
    lags, g2 = [], []
    level = 0
    while X.shape[0] > m:
        for k in range(1 if level == 0 else m // 2, m):
            a, b = X[:-k], X[k:]
            lags.append(k * 2**level)
            g2.append((a * b).mean() / (a.mean() * b.mean()))
        n = X.shape[0] // 2 * 2
        X = 0.5 * (X[:n:2] + X[1:n:2])
        level += 1
    return np.array(lags), np.array(g2)

def g2_group_errors(frames, lags, n_groups=8, seed=0):
    """g2(lag) and its standard error from independent pixel groups (random split, seeded)."""
    idx = np.random.default_rng(seed).permutation(frames.shape[1])
    G = np.array([[(frames[:-k, g] * frames[k:, g]).mean() / (frames[:-k, g].mean() * frames[k:, g].mean())
                   for k in lags] for g in np.array_split(idx, n_groups)])
    return G.mean(0), G.std(0, ddof=1) / np.sqrt(n_groups)

def two_time(frames):
    """C(t1,t2) = <I_p(t1) I_p(t2)>_p / (<I_p(t1)>_p <I_p(t2)>_p); frames (n_t, n_pix). Exclude the diagonal."""
    m = frames.mean(axis=1)
    return (frames @ frames.T / frames.shape[1]) / np.outer(m, m)

def g2_from_two_time(C, lags, t_slice=slice(None)):
    """Band average of C at fixed delay, optionally restricted to origins t_slice (age window)."""
    return np.array([np.diagonal(C, offset=k)[t_slice].mean() for k in lags])

def masked_autocorr(x, w, lags):
    """<x_t x_{t+k}> with frame weights w in {0,1}: masked frames drop out of numerator and pair count,
    lags keep their meaning (deleting frames would shift them)."""
    out = []
    for k in lags:
        ww = w[:-k] * w[k:]
        out.append(np.sum(ww * x[:-k] * x[k:]) / np.sum(ww))
    return np.array(out)

# check against the exact AR(1) speckle model: g2 - 1 = exp(-2 Gamma tau), Gamma dt = 0.01
rng = np.random.default_rng(5)
n_pix, n_t, G_dt, burn = 600, 2048, 0.01, 600
a = np.exp(-G_dt)
z = (rng.standard_normal((n_t + burn, n_pix)) + 1j * rng.standard_normal((n_t + burn, n_pix))) / np.sqrt(2)
I = np.abs(lfilter([np.sqrt(1 - a**2)], [1, -a], z, axis=0)[burn:]) ** 2
lags, g2 = multitau_g2(I, m=16)
dev = g2 - 1 - np.exp(-2 * G_dt * lags)
print("multi-tau: mean deviation %.3f, rms %.3f over %d lags" % (dev.mean(), dev.std(), lags.size))
assert abs(dev.mean()) < 0.02
l2 = np.array([1, 5, 20, 60])
gm, ge = g2_group_errors(I, l2)
print("group standard errors:", np.round(ge, 4))
C = two_time(I)
band = g2_from_two_time(C, [1, 20]) - 1
print("two-time band:", np.round(band, 3), "exact", np.round(np.exp(-2 * G_dt * np.array([1, 20])), 3))
assert np.allclose(band, np.exp(-2 * G_dt * np.array([1, 20])), atol=0.06)
x = rng.standard_normal(500); w = np.ones(500); w[100:120] = 0
assert np.isfinite(masked_autocorr(x, w, [1, 5, 50])).all()
```

## Checks that were run

- Averaged over 20 independent realizations (600 pixels, 2048 frames, Γ·dt = 0.01), the multi-tau estimator matched exp(−2Γτ) within 0.6 standard errors at lags 1, 8, 15, 20, 30, 40, 60 and 96 frames (differences −0.002 to +0.001, standard errors about 0.003). So the estimator and the symmetric normalization are unbiased in this setting, including the coarse levels, where block averaging only matters at lags comparable to the block duration.
- A single realization deviates from the exact curve by a common offset at all lags, because one intensity series enters every lag: +0.010 for the script above, +0.026 for another seed, against pixel-group standard errors of about 0.011. Treat the group error as a lower bound for a single dataset [heuristic]; average over scans or enlarge the ROI when precision matters.
- The two-time band average at delays 1 and 20 gave 1.000 and 0.688 against the exact 0.980 and 0.670, the same offset as the multi-tau curve.

## Choosing multi-tau or two-time

| Situation | Choice |
|-----------|--------|
| Stationary run, wide dynamic range, many q-bins | `multitau_g2` per q-bin (memory O(n_t·n_pix) once) |
| Aging, protocol steps, stimulus during acquisition | `two_time`, then `g2_from_two_time` with `t_slice` windows |
| n_t large (10⁴ or more) | bin frames in time first (state the factor), or compute only the band |τ| ≤ τ_max rather than the full matrix |

Two-time memory is n_t² float64 values per q-bin; at n_t = 10⁴ it is 800 MB. The matrix product frames @ frames.T dominates the cost.

## Scaling to large stacks (JAX, illustrative)

```python
# illustrative, not run
import jax, jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

@jax.jit
def two_time_jax(frames):                      # frames (n_t, n_pix), float64 (widen detector counts on read)
    m = frames.mean(axis=1)
    return (frames @ frames.T / frames.shape[1]) / jnp.outer(m, m)

def two_time_chunked(frames_iter, n_pix_total):  # accumulate over pixel chunks
    acc, msum = 0.0, 0.0
    for F in frames_iter:                      # each F (n_t, n_pix_chunk)
        acc = acc + F @ F.T
        msum = msum + F.sum(axis=1)
    m = msum / n_pix_total
    return acc / n_pix_total / jnp.outer(m, m)
```

Accumulate in float64, because a float32 sum over 10⁶ pixels loses digits; use pairwise sums when contrast is small, and check against a reference on one q-bin. Batch over q-bins with `jax.vmap` only when all bins have equal pixel counts (pad and mask otherwise).

## Pitfalls

- Using global-mean normalization, or removing the mean per pixel, for g₂.
- Deleting bad frames (shutter, beam dump) from the series: lags shift. Mask with weights as in `masked_autocorr`; mask pixels spatially instead (hot pixels act as static scatterers).
- Reporting the first point of a coarse level when the decay time is comparable to the block duration: block averaging raises the value slightly (triangular average of g₂ over ±B frames, see the docstring of `multitau_g2`).
- Treating group standard errors as covering drifts and beam fluctuations common to all pixels.
- Fitting a stationary multi-tau curve to data whose two-time map shows aging.
