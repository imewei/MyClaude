"""Engine-independent bookkeeping checks for exchangeable-bond networks (numpy only, seeded, a few seconds).

1. Poisson exchange log -> stress relaxation G(t) and bond-lifetime estimators (censoring bias shown).
2. Metropolis acceptance versus temperature -> effective activation energy of a barrier-free swap move.
3. Reaction-site temperature noise inside a per-attempt Arrhenius probability.

Scope: this validates bookkeeping and estimators. It does NOT model a real swap, which moves a strand end by less than the
cutoff, so tau_stress/tau_ex of a real network must be measured. Run: python3 -B exchange_bookkeeping_check.py
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


# ---------------------------------------------------------------- part 1: log -> G(t) and lifetimes
def exchange_log(rng: np.random.Generator, n_end: int, k_end: float, t_end: float) -> tuple[NDArray[np.int64], Array]:
    """Event log an engine would write: (end index, time) of Poisson exchange events in [0, t_end], sorted by end then time."""
    counts = rng.poisson(k_end * t_end, n_end)
    times = rng.uniform(0.0, t_end, int(counts.sum()))
    owner = np.repeat(np.arange(n_end), counts)
    order = np.lexsort((times, owner))
    return owner[order], times[order]


def first_passage(owner: NDArray[np.int64], times: Array, n_end: int, t_end: float) -> tuple[Array, NDArray[np.bool_]]:
    """Time to the first event of every end from t = 0; ends with no event are right-censored at t_end."""
    first = np.full(n_end, t_end)
    seen = np.zeros(n_end, bool)
    np.minimum.at(first, owner, times)
    seen[owner] = True
    return first, seen


def km_fit_rate(dur: Array, obs: NDArray[np.bool_], s_min: float = 0.05, n_min: int = 10) -> float:
    """Kaplan-Meier survival curve, then weighted least squares of -ln S = k t through the origin (Greenwood weights)."""
    o = np.argsort(dur)
    d, e = dur[o], obs[o].astype(float)
    at_risk = d.size - np.arange(d.size)
    surv = np.cumprod(1.0 - e / at_risk)
    var = np.cumsum(e / (at_risk * np.maximum(at_risk - e, 1.0)))
    keep = obs[o] & (surv > s_min) & (at_risk >= n_min)
    x, y, w = d[keep], -np.log(surv[keep]), 1.0 / var[keep]
    return float(np.sum(w * x * y) / np.sum(w * x * x))


def part1() -> None:
    rng = np.random.default_rng(4)
    n_strand, n_per, k, t_end = 3000, 2, 0.02, 100.0          # two exchangeable ends per strand, rate k per end
    n_end = n_strand * n_per
    owner, times = exchange_log(rng, n_end, k, t_end)
    first, seen = first_passage(owner, times, n_end, t_end)

    # Green-Tobolsky bookkeeping: a strand keeps unit stress until its first exchange at either end, then it is stress free.
    strand_first = first.reshape(n_strand, n_per).min(axis=1)
    t = np.linspace(0.0, 60.0, 31)
    g = np.array([(strand_first > ti).mean() for ti in t])
    p = np.exp(-n_per * k * t)
    z = np.abs(g - p) / np.sqrt(np.maximum(p * (1 - p), 1e-12) / n_strand)
    assert z[1:].max() < 4.5, f"G(t) deviates from exp(-n k t): max z = {z[1:].max():.2f}"
    ok = g > 0.08
    k_stress = float(-np.sum(t[ok] * np.log(g[ok])) / np.sum(t[ok] ** 2))     # slope of -ln G through the origin

    # Lifetime estimators for the cohort of bonds present at t = 0 (exponential: memoryless, so unknown age is harmless).
    n_ev = int(seen.sum())
    k_naive = 1.0 / first[seen].mean()                         # ignores bonds still intact at the end of the run
    k_mle = n_ev / first.sum()                                 # censored maximum likelihood
    k_km = km_fit_rate(first, seen)                            # survival-curve fit
    m_closed = 1.0 / k - t_end * np.exp(-k * t_end) / (1.0 - np.exp(-k * t_end))   # mean of completed lifetimes, window t_end
    tol = 4.0 / np.sqrt(n_ev)
    print(f"G(t): max z = {z[1:].max():.2f}; stress rate {k_stress:.4f} (n_end*k = {n_per * k:.4f})")
    print(f"k true {k:.4f} | MLE {k_mle:.4f} | KM fit {k_km:.4f} | naive {k_naive:.4f} (closed form {1 / m_closed:.4f}); events {n_ev}/{n_end}")
    assert abs(k_mle / k - 1) < tol and abs(k_km / k - 1) < tol, "censored estimators must recover the true rate"
    assert abs(k_km / k_mle - 1) < tol, "survival fit and censored MLE must agree"
    assert k_naive > 1.3 * k, "ignoring censoring must bias the rate high"
    assert abs(k_naive * m_closed - 1) < 0.04, "naive bias must match the closed-form truncated mean"
    assert abs(k_stress / (n_per * k_km) - 1) < 0.06, "tau_stress = tau_ex / n_ends when every exchange resets the strand"


# ---------------------------------------------------------------- part 2: Metropolis-limited rate
def accepted(rng: np.random.Generator, de: Array, beta: float, n: int) -> tuple[float, float]:
    """Attempt n swaps with energy changes drawn from the frozen set de; return acceptance and mean max(dE, 0) of accepted ones."""
    d = rng.choice(de, n)
    acc = rng.random(n) < np.exp(-beta * np.maximum(d, 0.0))
    return float(acc.mean()), float(np.maximum(d, 0.0)[acc].mean())


def e_eff_exact(de: Array, beta: float) -> float:
    """-d ln A / d beta for A = <min(1, exp(-beta dE))>, evaluated as the acceptance-weighted mean of max(dE, 0)."""
    up = np.maximum(de, 0.0)
    w = np.exp(-beta * up)
    return float(np.sum(up * w) / np.sum(w))


def acceptance(de: Array, beta: float) -> float:
    """Exact mean Metropolis acceptance A(beta) of the frozen set de."""
    return float(np.mean(np.exp(-beta * np.maximum(de, 0.0))))


def part2() -> None:
    rng = np.random.default_rng(7)
    m, n_att = 200_000, 2_000_000
    gap, scale = 1.0, 1.0
    cases = {
        "single value dE = 1.5": np.full(m, 1.5),
        "gap 1 + Exp(1), mean 2": gap + rng.exponential(scale, m),
        "10% downhill + gap 1 + Exp(1)": np.r_[-rng.random(m // 10), gap + rng.exponential(scale, m - m // 10)],
    }
    for name, de in cases.items():
        mean = float(de.mean())
        # identity: finite-difference slope of ln A equals the acceptance-weighted mean of max(dE, 0), exactly
        h, b0 = 1e-4, 3.0
        slope = -(np.log(acceptance(de, b0 + h)) - np.log(acceptance(de, b0 - h))) / (2 * h)
        assert abs(slope - e_eff_exact(de, b0)) < 1e-6, "E_eff identity fails"
        # stochastic measurement, as a simulation would give it: rate at beta +/- 0.5 and mean dE of accepted swaps
        (r1, _), (r2, _), (_, acc_mean) = accepted(rng, de, b0 + 0.5, n_att), accepted(rng, de, b0 - 0.5, n_att), accepted(rng, de, b0, n_att)
        e_fd = -(np.log(r1) - np.log(r2)) / 1.0
        e_th = e_eff_exact(de, b0)
        print(f"{name:32s} mean dE {mean:5.2f} | E_eff(T=1/3) exact {e_th:5.3f}, from rates {e_fd:5.3f}, accepted mean {acc_mean:5.3f}"
              f" | A(T=0.05) {acceptance(de, 20.0):.4f}, A(T=10) {acceptance(de, 0.1):.3f}")
        scale_e = max(e_th, 1.0)                                  # absolute tolerance when E_eff is near 0
        assert abs(acc_mean - e_th) < 0.05 * scale_e and abs(e_fd - e_th) < 0.08 * scale_e, "measured slope must equal the accepted mean"
        if name.startswith("single"):
            assert abs(e_th / mean - 1) < 1e-6, "only a single-valued dE gives E_eff = mean dE"
        elif name.startswith("gap"):
            assert e_th < 0.7 * mean, "low-T slope must sit well below the mean dE"
            assert e_eff_exact(de, 0.1) > 0.9 * mean, "high-T slope must approach the mean dE"
            assert abs(e_th - (gap + scale / (1 + scale * b0))) < 0.03, "closed form gap + s/(1 + s beta)"
        else:
            assert abs(acceptance(de, 20.0) - 0.1) < 0.005 and e_th < 0.2 * gap, "downhill moves: rate saturates at the downhill fraction, no Arrhenius"


# ---------------------------------------------------------------- part 3: noisy site temperature in an Arrhenius probability
def mean_arrhenius(x: Array, k: float, ea: float, temp: float) -> float:
    """Mean of exp(-ea / T_inst) with T_inst = temp * x / k, x ~ Gamma(k) (equipartition for a site of 2k/3 atoms)."""
    return float(np.mean(np.exp(-ea / (temp * x / k))))


def part3() -> None:
    rng = np.random.default_rng(11)
    n_atoms, ea, t0, h = 8, 3.0, 0.5, 0.05
    k = 1.5 * n_atoms                                          # 3N degrees of freedom; compute temp/chunk dof convention [verify]
    x = rng.gamma(k, 1.0, 1_000_000)                           # one sample reused at every temperature: common random numbers
    rel_var = float(x.var() / x.mean() ** 2)
    bt = 1.0 / t0
    e_eff = -(np.log(mean_arrhenius(x, k, ea, 1 / (bt + h))) - np.log(mean_arrhenius(x, k, ea, 1 / (bt - h)))) / (2 * h)
    gain = mean_arrhenius(x, k, ea, t0) / np.exp(-ea / t0)
    print(f"site T: rel. variance {rel_var:.4f} (2/3N = {2 / (3 * n_atoms):.4f}); <p>/p(T) = {gain:.2f}; E_eff = {e_eff:.2f} (Ea = {ea})")
    assert abs(rel_var / (2 / (3 * n_atoms)) - 1) < 0.02, "equipartition variance of a small-site temperature"
    assert gain > 1.0 and e_eff < 0.9 * ea, "noisy site temperature raises the rate and lowers the apparent Ea"


if __name__ == "__main__":
    part1()
    part2()
    part3()
    print("all checks passed")
