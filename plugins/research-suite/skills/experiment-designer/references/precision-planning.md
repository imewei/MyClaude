# Precision planning for relaxation times and exponents

`scripts/power_analysis.py` covers hypothesis tests (two-sample, ANOVA, regression). A relaxation time `tau` or a stretching exponent `alpha` is an estimate with an interval, so plan for the width of that interval. Two sources set it:

1. **Within a specimen.** Noise and sampling of the decay set the interval of a single fit. Control it with the time window, the points per decade and the signal-to-noise ratio.
2. **Between specimens.** Specimen-to-specimen spread usually dominates, and only more specimens reduce it.

## Within a specimen: simulate and refit

Simulate the planned time grid with the expected noise, refit many times with a fixed seed and read the spread. Analyse `tau` on a log scale (it is positive and varies multiplicatively; a heuristic, not a law). Amplitude and baseline are free in real data, so leave them free here. Tested with numpy 2 and scipy 1.18.

```python
import numpy as np
from scipy import stats
from scipy.optimize import curve_fit


def kww(t, ln_tau, alpha, amp, base):
    """base + amp * exp[-(t/tau)^alpha]; ln(tau) keeps tau > 0 and makes errors symmetric on a log scale."""
    return base + amp * np.exp(-((t / np.exp(ln_tau)) ** alpha))


def spread(t, tau=1.0, alpha=0.6, sigma=0.02, n_rep=300, seed=0):
    """95% range of fitted (tau, alpha) over simulated datasets sampled at delays t (amp and base free)."""
    rng = np.random.default_rng(seed)
    fits = []
    for _ in range(n_rep):
        y = kww(t, np.log(tau), alpha, 1.0, 0.0) + sigma * rng.standard_normal(t.size)
        try:
            p, _ = curve_fit(kww, t, y, p0=[np.log(tau), 1.0, 1.0, 0.0],
                             bounds=([-10, 0.2, 0.2, -0.5], [10, 2.5, 2.0, 0.5]))
        except RuntimeError:  # count non-converged fits instead of hiding them
            continue
        fits.append(p)
    lo, hi = np.percentile(fits, [2.5, 97.5], axis=0)
    return {"tau_ratio": float(np.exp(hi[0] - lo[0])), "alpha_range": (float(lo[1]), float(hi[1])), "n_ok": len(fits)}


def n_specimens(s_ln_tau, half_width, conf=0.95):
    """Smallest n for which the t-interval on a mean ln(tau) has the requested half-width."""
    n = 2
    while stats.t.ppf(0.5 + conf / 2, n - 1) * s_ln_tau / np.sqrt(n) > half_width:
        n += 1
    return n


if __name__ == "__main__":
    for lo_d, hi_d in [(-2, 1), (-1, 0)]:  # sampled window in decades relative to tau, 19 delays each
        print(f"10^{lo_d}..10^{hi_d} tau:", spread(np.logspace(lo_d, hi_d, 19)))
    print("specimens for a +-10% tau interval at 15% specimen spread:", n_specimens(0.15, 0.10))
    print("sigma bounds from a 3-specimen pilot, in units of s:", np.sqrt(2 / stats.chi2.ppf([0.975, 0.025], 2)).round(2))
```

Result with these seeds (additive noise of 0.02 on a decay of unit amplitude, `tau = 1`, `alpha = 0.6`, 19 delays):

| Sampled window | 95% range of fitted `tau` (max/min) | 95% range of fitted `alpha` |
|---|---|---|
| 0.01 to 10 times `tau` | 1.4 | 0.52 to 0.69 |
| 0.1 to 1 times `tau` | 8.9 | 0.26 to 1.43 |

With the same number of points, a window that stops at `tau` leaves `tau` and `alpha` nearly degenerate once amplitude and baseline float. Fixing amplitude and baseline from independent measurements (a static-scatterer contrast, a long-delay baseline) narrows this, and that choice belongs in the pre-registered analysis plan. The numbers depend on the assumed noise and model: rerun with your noise level, delay grid and model, and replace `sigma` with an estimate from a pilot.

## Between specimens

For `n` specimens with spread `s` in `ln(tau)`, the 95% half-width of the mean is `t(0.975, n-1) * s / sqrt(n)`; `n_specimens` solves for `n`. At 15% specimen spread (`s = 0.15`), a plus or minus 10% interval needs 12 specimens. A pilot of three specimens fixes `s` only to between 0.52 and 6.3 times its estimate (95% range of the standard deviation from 2 degrees of freedom), so plan on an upper bound of `s`, or treat the first specimens as part of the pilot and re-plan.

For a comparison between two protocols, plan for the difference of mean `ln(tau)` (a ratio of relaxation times) and its interval, with the minimum meaningful ratio from the claim-to-evidence matrix. `power_analysis.py` two-sample is a rough check on specimen-level values only, and is low at small `n` (see `SKILL.md`).

## What to record

Assumed noise, grid, model, free and fixed parameters, specimen spread and its source (pilot or literature), seed, software versions. Without them the plan cannot be re-run.
