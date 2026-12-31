---
name: correlation-computational-methods
disable-model-invocation: true
description: Implement efficient correlation algorithms including FFT-based O(N log N) autocorrelation (50,000× speedup), multi-tau correlators for wide dynamic ranges, KD-tree spatial correlations, JAX-accelerated GPU computation (200× speedup), and statistical validation (bootstrap, convergence). Includes XPCS g₂ estimators on detector-frame stacks (symmetric normalization, two-time maps, pixel-group error bars, masked frames). Use when optimizing calculations for MD trajectories, DLS, XPCS, or large experimental datasets; interpreting the result goes to correlation-experimental-data.
---

# Computational Methods & Algorithms

Efficient, scalable algorithms for correlation function calculation.

## Expert Agent

For high-performance correlation analysis, GPU acceleration, and efficient algorithms, delegate to the expert agent:

- **`statistical-physicist`**: Unified specialist for Statistical Physics and Correlation Analysis.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`
  - *Capabilities*: FFT-based correlations, multi-tau algorithms, and JAX/GPU acceleration.

## Algorithm Selection

| Data Size | Algorithm | Complexity |
|-----------|-----------|------------|
| N < 1000 | Direct | O(N²) |
| 1000 < N < 10⁶ | FFT-based | O(N log N) |
| N > 10⁶ | Block averaging + FFT | O(N log N) |
| Wide dynamic range | Multi-tau correlator | O(m log N) |
| XPCS pixel stack (n_t, n_pix) | Multi-tau g₂ or two-time matrix product, symmetric normalization | O(m n_t n_pix) / O(n_t² n_pix) |

## FFT-Based Correlation

### O(N log N) Autocorrelation
```python
import numpy as np
from scipy import fft

def fft_autocorrelation(data):
    N = len(data)
    padded = np.concatenate([data - data.mean(), np.zeros(N)])

    F = fft.fft(padded)
    S = np.abs(F)**2
    C = fft.ifft(S).real[:N]

    C /= (N - np.arange(N))
    C /= C[0]
    return C

def fft_cross_correlation(x, y):
    N = len(x)
    x_pad = np.concatenate([x - x.mean(), np.zeros(N)])
    y_pad = np.concatenate([y - y.mean(), np.zeros(N)])

    return fft.ifft(fft.fft(x_pad) * np.conj(fft.fft(y_pad))).real[:N] / (N - np.arange(N))
```

**Speedup**: 50,000× for N = 10⁶

## Multi-Tau Correlator

For wide dynamic range (10⁻⁶ to 10³ s):

```python
class MultiTauCorrelator:
    """Streaming <x(t) x(t+lag)>: level 0 lags k < m, level l lags k * 2**l for m/2 <= k < m.
    Levels l >= 1 correlate block-averaged samples (blocks of 2**l), so coarse values are not exact raw-signal correlations at those lags."""
    def __init__(self, num_levels=16, channels_per_level=8):  # channels_per_level must be even
        self.L, self.m = num_levels, channels_per_level
        self.buf = [np.zeros(self.m) for _ in range(self.L)]   # newest value first
        self.fill = [0] * self.L
        self.pending = [None] * self.L                         # first half of a pair awaiting its partner
        self.sums = np.zeros((self.L, self.m))
        self.counts = np.zeros((self.L, self.m))

    def add_point(self, value, level=0):
        if level >= self.L:
            return
        b = self.buf[level]
        b[:] = np.roll(b, 1)
        b[0] = value
        self.fill[level] = min(self.fill[level] + 1, self.m)
        for k in range(0 if level == 0 else self.m // 2, self.fill[level]):
            self.sums[level, k] += value * b[k]
            self.counts[level, k] += 1
        if self.pending[level] is None:
            self.pending[level] = value
        else:  # every second sample, promote the pair average to the next (coarser) level
            avg = 0.5 * (self.pending[level] + value)
            self.pending[level] = None
            self.add_point(avg, level + 1)

    def result(self):
        """Return (lags in base samples, correlation estimates)."""
        lags, g = [], []
        for l in range(self.L):
            for k in range(0 if l == 0 else self.m // 2, self.m):
                if self.counts[l, k] > 0:
                    lags.append(k * 2**l)
                    g.append(self.sums[l, k] / self.counts[l, k])
        return np.array(lags), np.array(g)
```

**Memory**: O(m log N) instead of O(N)

This class returns the raw ⟨x(t)x(t+lag)⟩ of one signal. g₂ for XPCS needs ensemble averaging over the pixels of a q-bin and symmetric normalization: use the XPCS section below.

## Spatial Correlation (KD-Tree)

```python
from scipy.spatial import cKDTree

def efficient_rdf(positions, box_size, rmax, dr, pbc=True):
    if not pbc:
        raise ValueError("pbc=False needs an edge correction for truncated shells (not implemented)")
    positions = np.asarray(positions, dtype=float)      # cast first: integer (esp. unsigned) coordinates would wrap on subtraction
    N = len(positions)
    tree = cKDTree(positions, boxsize=box_size if pbc else None)
    pairs = tree.query_pairs(rmax, output_type='ndarray')

    d = positions[pairs[:,0]] - positions[pairs[:,1]]
    if pbc:
        d = d - box_size * np.round(d / box_size)       # minimum image (rmax < box_size/2)
    distances = np.linalg.norm(d, axis=1)

    nbins = int(rmax / dr + 1e-9)                       # last shell ends at or below rmax; pairs beyond it fall outside the histogram range
    assert nbins >= 1, "rmax must be at least dr"
    hist, edges = np.histogram(distances, bins=nbins, range=(0, nbins * dr))
    r = 0.5 * (edges[1:] + edges[:-1])
    rho = N / box_size**3
    shell = 4*np.pi/3 * (edges[1:]**3 - edges[:-1]**3)
    return r, 2 * hist / (N * rho * shell)              # query_pairs lists each pair once; g(r) counts ordered pairs
```

**Complexity**: O(N log N) vs O(N²) brute force

## Block Averaging

For long MD trajectories (10⁶ - 10⁹ frames):

```python
def block_averaged_correlation(trajectory, block_size=10000, max_lag=1000):
    N = len(trajectory)
    num_blocks = N // block_size

    C_blocks = []
    for i in range(num_blocks):
        block = trajectory[i*block_size:(i+1)*block_size]
        C_blocks.append(fft_autocorrelation(block)[:max_lag])

    return np.mean(C_blocks, axis=0), np.std(C_blocks, axis=0, ddof=1) / np.sqrt(num_blocks)
```

## JAX GPU Acceleration

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

@jax.jit
def jax_autocorrelation(data):
    N = len(data)
    padded = jnp.concatenate([data - jnp.mean(data), jnp.zeros(N)])
    F = jnp.fft.fft(padded)
    C = jnp.fft.ifft(jnp.abs(F)**2).real[:N]
    C = C / (N - jnp.arange(N))   # unbiased: divide by number of pairs at each lag
    C = C / C[0]                  # then normalize so C(0) = 1
    return C

# Batch processing
jax_correlation_batch = jax.vmap(jax_autocorrelation)
C_batch = jax_correlation_batch(data_batch)  # Parallel on GPU
```

**Speedup**: 200× for N = 10⁶, batch of 100

## Statistical Validation

### Bootstrap Error
```python
def bootstrap_correlation(data, max_lag, num_bootstrap=1000, block_size=None, seed=0):
    """Resample per-block sums of x(t) x(t+k). Joining shuffled blocks first would break the long lags."""
    x = np.asarray(data, float)
    x = x - x.mean()
    n0 = len(x) - max_lag
    if block_size is None:  # 10 correlation times
        below = np.flatnonzero(fft_autocorrelation(x) < 1/np.e)
        block_size = 10 * max(1, below[0]) if below.size else n0 // 10
    num_blocks = n0 // block_size
    if num_blocks < 2:
        raise ValueError("series too short for this block size")
    sums = np.array([[x[s:s+block_size] @ x[s+k:s+k+block_size] for k in range(max_lag)]
                     for s in range(0, num_blocks * block_size, block_size)])
    picks = np.random.default_rng(seed).integers(num_blocks, size=(num_bootstrap, num_blocks))
    C = sums[picks].sum(axis=1)
    C /= C[:, :1]
    return C.mean(axis=0), C.std(axis=0, ddof=1)
```

### Convergence Test
```python
def convergence_test(data, fractions=[0.25, 0.5, 0.75, 1.0]):
    return {frac: fft_autocorrelation(data[:int(len(data)*frac)]) for frac in fractions}
```

### Robust Statistics
```python
def robust_correlation(data):
    # shortcut: deleting samples shifts the lags; for series with gaps use frame weights (references/xpcs-correlators.md)
    median = np.median(data)
    mad = np.median(np.abs(data - median))
    mask = np.abs(data - median) < 3*mad
    return fft_autocorrelation(data[mask])
```

## Performance Benchmarks

| Method | Relative Speed |
|--------|----------------|
| NumPy direct | 1× (baseline) |
| NumPy FFT | 50× |
| JAX GPU | 200× |
| Multi-GPU | 1000× |

## Best Practices

| Practice | Implementation |
|----------|----------------|
| Algorithm selection | Match to data size |
| Memory management | Block averaging for N > 10⁶ |
| Validation | Bootstrap N=1000 for error bars |
| Convergence | Compare N/2 vs N results |
| Physical constraints | Check sum rules, positivity |

## XPCS: g₂ and two-time estimators

For a q-bin with frames F of shape (n_t, n_pix): `g₂(k) = ⟨I_p(t)I_p(t+k)⟩_{p,t} / (⟨I_p(t)⟩ ⟨I_p(t+k)⟩)`, each mean over the frames entering that factor (symmetric normalization); two-time `C = (F @ F.T / n_pix) / outer(m, m)`, `m = F.mean(axis=1)`; the stationary g₂ is its band average. Drop τ = 0 (shot noise), weight masked frames instead of deleting them, and take error bars from independent pixel groups, not √counts. Code run against an exact model: `references/xpcs-correlators.md`. Interpretation: `correlation-experimental-data/references/xpcs-analysis.md`.

## `freud` — algorithmic notes

`freud` is the production tool for trajectory RDF, S(q) and Steinhardt analyses: build the neighbor list once per frame (`freud.locality.AABBQuery`), reuse it across analyzers, accumulate RDFs with `reset=False`, read frames with `MDAnalysis` or `MDTraj`. Details and tool comparison: `references/freud.md`; what to compute: `correlation-physical-systems`.

## Checklist

- [ ] Appropriate algorithm for data size
- [ ] Memory-efficient for large datasets
- [ ] Bootstrap error estimation
- [ ] Convergence verified
- [ ] Outliers removed (3-MAD)
- [ ] Physical constraints validated
- [ ] XPCS: symmetric normalization, τ = 0 excluded, masked frames weighted (not deleted), error bars from pixel groups

## Further reading in this skill

- `references/xpcs-correlators.md`: open when computing g₂ or two-time maps from detector frames (code, checks, JAX variant).
- `references/freud.md`: open for neighbor-list reuse, multi-frame averaging and tool comparison in trajectory analysis.
