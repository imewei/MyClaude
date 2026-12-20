"""Relaxation-spectrum inference core check: regularised spectrum, mode count, Kramers-Kronig cross-check.

numpy + scipy only, seeded. A liquid with two Maxwell modes is measured as G'(w) and G''(w) with
log-normal noise (relative sd SIGMA on every value). The claims quoted in SKILL.md and the references are
asserted, so a wrong number fails loudly; a few printed numbers (one-draw rms, eta0 sd) are illustrative only. Run: python3 -B spectrum_inference_check.py  (about 1 minute).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.optimize import least_squares, nnls
from scipy.signal import find_peaks
from scipy.stats import chi2

Arr = NDArray[np.float64]
Idx = NDArray[np.intp]
SIGMA = 0.05  # relative noise on each G' and G'' value
W = np.logspace(-2, 2, 40)  # rad/s, four decades; data vector = [G'(W), G''(W)]
N = W.size
TG = 10 ** np.arange(-3, 3 + 1e-9, 0.1)  # tau grid: 10 per decade, one decade past the window each side
STRENGTH = np.array([8e3, 4e3])  # Pa
D2 = np.diff(np.eye(TG.size), 2, axis=0)  # second-difference operator on the uniform ln(tau) grid


def kernel(w: Arr, tau: Arr) -> Arr:
    """G' rows over G'' rows, per unit strength: x^2/(1+x^2) and x/(1+x^2), x = w tau."""
    x = np.outer(w, tau)
    return np.vstack([x**2 / (1 + x**2), x / (1 + x**2)])


def two_modes(ratio: float) -> tuple[Arr, Arr]:
    tau = 0.3 * np.array([ratio**-0.5, ratio**0.5])  # geometric centre 0.3 s, adjacent-time ratio `ratio`
    return tau, kernel(W, tau) @ STRENGTH


def tikhonov(lam: float, d: Arr, rows: Idx) -> Arr:
    """min over g >= 0 of |(K g - d)/d|^2 + lam^2 |D2 g|^2 on the rows `rows`; g is in units of max(d), so lam has no units."""
    scale = float(d.max())
    a = kernel(W, TG)[rows] * scale / d[rows, None]
    g, _ = nnls(np.vstack([a, lam * D2]), np.concatenate([np.ones(rows.size), np.zeros(D2.shape[0])]))
    return g * scale


def choose_lambda(d: Arr, rows: Idx, safety: float = 1.2) -> float:
    """Discrepancy principle (Morozov, safety factor): the largest lam with relative-residual rms <= safety * SIGMA."""
    best = None
    for lam in np.logspace(-3, 3, 25):
        g = tikhonov(lam, d, rows)
        if np.sqrt(np.mean(((kernel(W, TG)[rows] @ g - d[rows]) / d[rows]) ** 2)) > safety * SIGMA:
            break
        best = lam
    if best is None:
        raise ValueError("no lam reaches the discrepancy: the data are not fitted to the noise level (model or error bars wrong)")
    return float(best)


def moments(g: Arr, tau: Arr = TG) -> tuple[float, float]:
    """Plateau strength sum g and zero-shear viscosity eta0 = sum g tau (liquid, spectrum per ln tau cell)."""
    return float(g.sum()), float((g * tau).sum())


def free_fit(d: Arr, m: int, rng: np.random.Generator, rows: Idx | None = None, nstart: int = 8) -> tuple[float, Arr, Arr]:
    """Free-time Maxwell fit with m modes on log residuals; best of `nstart` random starts. Returns (rms, g, tau), tau sorted."""
    rows = np.arange(2 * N) if rows is None else rows
    lo = np.r_[np.zeros(m), np.full(m, np.log(1e-3))]
    hi = np.r_[np.full(m, np.log(1e6)), np.full(m, np.log(1e3))]

    def resid(p: Arr) -> Arr:
        return np.log(kernel(W, np.exp(p[m:]))[rows] @ np.exp(p[:m])) - np.log(d[rows])

    best = None
    for _ in range(nstart):
        p0 = np.r_[np.log(rng.uniform(2e3, 1e4, m)), rng.uniform(np.log(0.03), np.log(3.0), m)]
        sol = least_squares(resid, p0, bounds=(lo, hi))
        best = sol if best is None or sol.cost < best.cost else best
    assert best is not None
    order = np.argsort(best.x[m:])
    return float(np.sqrt(2 * best.cost / rows.size)), np.exp(best.x[:m])[order], np.exp(best.x[m:])[order]


NSTART1, NSTART2 = 3, 8  # random starts of the M=1 and M=2 fits: the same for the data, the bootstrap and the size check
def delta_chi2_12(d: Arr, rng: np.random.Generator) -> float:
    """Delta chi2 for M = 1 -> 2 with the one fit procedure that is applied to data and to every bootstrap draw."""
    return float(d.size * (free_fit(d, 1, rng, nstart=NSTART1)[0] ** 2 - free_fit(d, 2, rng, nstart=NSTART2)[0] ** 2) / SIGMA**2)
def replicates(ratio: float, rng: np.random.Generator, n_rep: int = 30) -> dict[str, Arr]:
    """Refit M=1, 2, 3 on fresh noise: ln tau and eta0 error of M=2, chi2 p-value of M=1, delta chi2 for 1 -> 2 and 2 -> 3."""
    tau_t, clean = two_modes(ratio)
    out: dict[str, list[Arr | float]] = {"ln_tau": [], "eta_err": [], "p1": [], "d12": [], "d23": []}
    for _ in range(n_rep):
        d = clean * np.exp(rng.normal(0, SIGMA, clean.size))
        r2, g2, t2 = free_fit(d, 2, rng, nstart=NSTART2)
        r1 = free_fit(d, 1, rng, nstart=NSTART1)[0]
        r3 = free_fit(d, 3, rng, nstart=6)[0]
        out["ln_tau"].append(np.log(t2))
        out["eta_err"].append(float(g2 @ t2) / float(STRENGTH @ tau_t) - 1)
        out["p1"].append(chi2.sf(clean.size * r1**2 / SIGMA**2, clean.size - 2))  # M=1: 2 parameters
        out["d12"].append(clean.size * (r1**2 - r2**2) / SIGMA**2)
        out["d23"].append(clean.size * (r2**2 - r3**2) / SIGMA**2)
    return {k: np.array(v) for k, v in out.items()}


def block_cv(d: Arr, m: int, rng: np.random.Generator, nblock: int = 5) -> tuple[float, float]:
    """Held-out contiguous frequency blocks (both moduli): mean and standard error of the squared log error."""
    scores = []
    for idx in np.array_split(np.arange(N), nblock):
        test = np.r_[idx, N + idx]
        train = np.setdiff1d(np.arange(2 * N), test)
        _, g, t = free_fit(d, m, rng, rows=train, nstart=6)
        scores.append(np.mean((np.log(kernel(W, t)[test] @ g) - np.log(d[test])) ** 2))
    return float(np.mean(scores)), float(np.std(scores, ddof=1) / np.sqrt(nblock))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    allrows = np.arange(2 * N)
    ln_tg = np.log(TG)

    def shape(g: Arr) -> tuple[int, float]:
        """Peak count (prominence > 5 % of the maximum) and strength-weighted sd of ln tau of a recovered spectrum."""
        peaks, _ = find_peaks(np.r_[0.0, g, 0.0], prominence=0.05 * g.max())
        mu = (g * ln_tg).sum() / g.sum()
        return len(peaks), float(np.sqrt((g * (ln_tg - mu) ** 2).sum() / g.sum()))

    # 1. Width of the G'' kernel x/(1+x^2): FWHM 2 ln(2 + sqrt 3) = 2.63 in ln tau (1.14 decades).
    lx = np.linspace(-8, 8, 400001)
    above = lx[np.exp(lx) / (1 + np.exp(2 * lx)) >= 0.25]
    fwhm = 2 * np.log(2 + np.sqrt(3))
    assert abs((above[-1] - above[0]) - fwhm) < 1e-3
    print(f"G'' kernel FWHM {fwhm:.3f} in ln tau = {fwhm / np.log(10):.2f} decades")

    # 2. Regularised spectrum of two modes, adjacent-time ratio 1.5 and 4 (ln 1.5 = 0.41, ln 4 = 1.39).
    for ratio in (1.5, 4.0):
        tau_t, clean = two_modes(ratio)
        d = clean * np.exp(rng.normal(0, SIGMA, clean.size))
        strength_t, eta_t = moments(STRENGTH, tau_t)
        lam = choose_lambda(d, allrows)
        s_hat, e_hat = moments(tikhonov(lam, d, allrows))
        w_t = STRENGTH / STRENGTH.sum()
        sd_t = float(np.sqrt((w_t * (np.log(tau_t) - (w_t * np.log(tau_t)).sum()) ** 2).sum()))
        print(f"ratio {ratio}: lam {lam:.1e}  strength {s_hat / strength_t:.3f}  eta0 {e_hat / eta_t:.3f} (relative to truth); "
              f"true sd ln tau {sd_t:.2f}")
        assert abs(s_hat / strength_t - 1) < 0.05 and abs(e_hat / eta_t - 1) < 0.05
        for f, tol in ((0.1, 0.05), (0.3, 0.05), (3.0, 0.10), (10.0, 0.25)):  # over-smoothing biases eta0 low, more with lam
            assert abs(moments(tikhonov(lam * f, d, allrows))[1] / eta_t - 1) < tol, f
        for f in (0.3, 1.0, 3.0):
            npk, sd = shape(tikhonov(lam * f, d, allrows))
            print(f"   lam x {f}: {npk} peak(s), sd ln tau {sd:.2f} ({sd / sd_t:.2f} x true)")
            assert npk == 1  # two modes, one recovered hump: peaks are not modes
            assert (sd / sd_t > 1.05) if ratio == 1.5 else (0.9 < sd / sd_t < 1.4)  # width recovered only when resolved

    # 3. Mode count and mode times at ratio 1.5, conditional on the model (free-time Maxwell fits, 30 noise draws).
    tau_t, clean = two_modes(1.5)
    d = clean * np.exp(rng.normal(0, SIGMA, clean.size))
    r1, g1, t1 = free_fit(d, 1, rng)
    r2, g2, t2 = free_fit(d, 2, rng)
    print(f"one draw: M=1 rms {r1 / SIGMA:.2f} sigma, M=2 rms {r2 / SIGMA:.2f} sigma; eta0 M=1 {g1 @ t1 / (STRENGTH @ tau_t):.3f}, "
          f"M=2 {g2 @ t2 / (STRENGTH @ tau_t):.3f}")
    assert abs(g1 @ t1 / (STRENGTH @ tau_t) - 1) < 0.05 and abs(g2 @ t2 / (STRENGTH @ tau_t) - 1) < 0.05
    rep = replicates(1.5, rng)
    span = np.ptp(np.percentile(rep["ln_tau"], [5, 95], axis=0), axis=0)  # 90 % range of each fitted mode time, in ln
    print(f"30 draws: M=2 90% range of ln tau {span.round(2)} (ln ratio {np.log(1.5):.2f}); eta0 error sd {rep['eta_err'].std():.3f}; "
          f"M=1 not rejected by chi2 in {np.mean(rep['p1'] > 0.05):.0%}; median delta chi2 1->2 {np.median(rep['d12']):.0f}, "
          f"2->3 {np.median(rep['d23']):.1f}")
    assert span.min() > 2 * np.log(1.5)  # given M = 2, each time is uncertain by far more than the separation
    assert rep["eta_err"].std() < 0.02  # while eta0 is fixed to 2 %
    assert np.mean(rep["p1"] > 0.05) > 0.6  # one mode is usually not rejected by the chi2 goodness of fit ...
    assert np.median(rep["d12"]) > 6  # ... although the likelihood gain of the second mode is usually large
    assert np.median(rep["d23"]) < 4  # a third mode buys nothing: M=2 and M=3 fit equally well
    picks = []  # block-CV mode count (one-standard-error rule) on 12 fresh draws of the same two-mode truth
    for _ in range(12):
        dd = clean * np.exp(rng.normal(0, SIGMA, clean.size))
        cv = {m: block_cv(dd, m, rng) for m in (1, 2, 3)}
        best = min(cv, key=lambda m: cv[m][0])
        picks.append(min(m for m in cv if cv[m][0] <= cv[best][0] + cv[best][1]))
    print("block-CV mode count over 12 draws (true 2):", {m: picks.count(m) for m in (1, 2, 3)})
    assert 0 < picks.count(1) < 12 and 0 < picks.count(2) < 12  # the answer depends on the noise draw

    # 3a. Calibrate delta chi2 (1 -> 2) by parametric bootstrap from the M=1 fit of the single draw above (own generator, so
    #     the later sections keep their random stream). The critical value is applied to the 30 draws of `rep`.
    brng = np.random.default_rng(7)
    fit1 = kernel(W, t1) @ g1
    null = [delta_chi2_12(fit1 * np.exp(brng.normal(0, SIGMA, fit1.size)), brng) for _ in range(300)]
    crit = float(np.percentile(null, 95))
    srng = np.random.default_rng(11)  # size: fresh M=1 draws, same procedure, must be rejected about 5 % of the time
    size = float(np.mean([delta_chi2_12(fit1 * np.exp(srng.normal(0, SIGMA, fit1.size)), srng) > crit for _ in range(60)]))
    detect, gof_reject = float(np.mean(rep["d12"] > crit)), float(np.mean(rep["p1"] < 0.05))
    print(f"bootstrap 95% point of delta chi2 (1 -> 2): {crit:.2f} (chi2(2): 5.99); second mode detected in {detect:.0%} of 30 draws "
          f"(chi2 goodness of fit: {gof_reject:.0%}); false rejections on 60 fresh one-mode draws {size:.0%}")
    assert 2.5 < crit < 12.0  # the naive chi2(2) value is not guaranteed, but here it is close
    assert size <= 0.2  # nominal 5 % (binomial sd 2.8 % on 60 draws; 10 % seen); a cutoff from a much weaker fit than the data's would fail here
    assert detect > 0.8 and detect > 2 * gof_reject  # a calibrated difference test sees the second mode that chi2 misses

    # 3b. Ratio 4: given M = 2 the times are tight (a conditional statement), M = 1 is rejected, M = 3 adds nothing.
    rep = replicates(4.0, rng)
    span = np.ptp(np.percentile(rep["ln_tau"], [5, 95], axis=0), axis=0)
    print(f"ratio 4: 90% range of ln tau {span.round(2)}, M=1 rejected in {np.mean(rep['p1'] < 0.05):.0%}, "
          f"median delta chi2 2->3 {np.median(rep['d23']):.1f}, eta0 error sd {rep['eta_err'].std():.3f}")
    assert span.max() < 0.2 and np.mean(rep["p1"] < 0.05) > 0.95 and np.median(rep["d23"]) < 4  # 0.14 seen; a quarter of ln 4 would be 0.35

    # 3c. The window decides which moments exist: cut the data below 3 rad/s (terminal regime lost) at ratio 4.
    tau_t, clean = two_modes(4.0)
    eta_t = float(STRENGTH @ tau_t)
    spread = {}
    for cut in (0.0, 3.0):
        idx = np.where(W >= cut)[0]
        rows = np.r_[idx, N + idx]
        vals = []
        for seed in range(4):
            dd = clean * np.exp(np.random.default_rng(100 + seed).normal(0, SIGMA, clean.size))
            lam = choose_lambda(dd, rows)
            vals += [moments(tikhonov(lam * f, dd, rows))[1] / eta_t for f in (0.3, 1.0, 3.0)]
        spread[cut] = max(vals) / min(vals)
    print(f"eta0 max/min over 4 draws x 3 lam: full window {spread[0.0]:.2f}, data above 3 rad/s {spread[3.0]:.1f}")
    assert spread[0.0] < 1.1 and spread[3.0] > 3  # fitted eta0 is not determined without the terminal regime
    # What the truncated data do give: G''(w)/w = sum g tau/(1 + w^2 tau^2) <= eta0 for a non-negative spectrum.
    lb = (kernel(W, tau_t) @ STRENGTH)[N + np.where(W >= 3.0)[0][0]] / W[W >= 3.0][0]
    print(f"bound G''(w_min)/w_min from the data above 3 rad/s: {lb / eta_t:.2f} of eta0")
    assert 0.2 * eta_t < lb < eta_t

    # 4. Causality / linearity check: a non-negative Maxwell spectrum is Kramers-Kronig consistent by construction, so
    #    the nearly unregularised joint fit of G' and G'' must reach the noise level. Corrupt G' above 1 rad/s by 25 %.
    def joint_rms(data: Arr) -> float:
        r = (kernel(W, TG) @ tikhonov(1e-3, data, allrows) - data) / data
        return float(np.sqrt(np.mean(r**2))) / SIGMA

    d = clean * np.exp(rng.normal(0, SIGMA, clean.size))
    d_bad = d * np.r_[np.where(W > 1, 1.25, 1.0), np.ones(N)]
    good, bad, scaled = joint_rms(d), joint_rms(d_bad), joint_rms(1.25 * d)
    print(f"joint-fit rms: clean {good:.2f} sigma, G' corrupted {bad:.2f} sigma, uniform x1.25 scale {scaled:.2f} sigma")
    assert good < 1.2 and bad > 1.5 and scaled < 1.2  # a uniform scale error is invisible to this test
    try:
        choose_lambda(d_bad, allrows)
        raise AssertionError("corrupted data must not reach the discrepancy")
    except ValueError:
        pass

    # 5. Cole-Cole as a spectrum: g(s) = sin(pi a)/(2 pi (cosh(a s) + cos(pi a))), s = ln(tau/tau0), reproduces
    #    G*/G_inf = (i w tau0)^a / (1 + (i w tau0)^a), whose spectrum tail H ~ tau^-a has no finite eta0.
    a, s = 0.6, np.linspace(-80, 80, 160001)
    h = np.sin(np.pi * a) / (2 * np.pi * (np.cosh(a * s) + np.cos(np.pi * a)))
    z = 0.7j  # i w tau0 with w tau0 = 0.7
    lhs = np.trapezoid(h * z * np.exp(s) / (1 + z * np.exp(s)), s)
    assert abs(np.trapezoid(h, s) - 1) < 1e-6 and abs(lhs - z**a / (1 + z**a)) < 1e-6
    print("Cole-Cole spectrum reproduces the modulus: ok")

    # 5b. Kramers-Kronig for one Maxwell mode: G' = (2 w^2 / pi) PV int_0^inf [G''(x)/x] / (w^2 - x^2) dx (liquid, G_e = 0).
    #     The principal value is taken by subtracting f(w): the subtracted term has a zero principal-value integral.
    t0, om = 0.7, 1.3
    gx = lambda x: t0 / (1 + (x * t0) ** 2)  # G''(x)/x for a unit-strength mode
    integrand = lambda x: (gx(x) - gx(om)) / (om**2 - x**2)
    kk = 2 * om**2 / np.pi * (quad(integrand, 0, om)[0] + quad(integrand, om, np.inf)[0])
    assert abs(kk - (om * t0) ** 2 / (1 + (om * t0) ** 2)) < 1e-6
    print("Kramers-Kronig integral for one Maxwell mode: ok")

    # 6. Consecutive kinetics A -> B -> C: with free response factors (a, b, c) the two rates are exchangeable.
    t = np.linspace(0, 10, 50)

    def signal(k1: float, k2: float, a_: float, b_: float, c_: float) -> Arr:
        pa = np.exp(-k1 * t)
        pb = k1 / (k2 - k1) * (np.exp(-k1 * t) - np.exp(-k2 * t))
        return a_ * pa + b_ * pb + c_ * (1 - pa - pb)

    k1, k2, a_, b_, c_ = 1.0, 0.3, 1.0, 0.4, 0.0
    b_swapped = c_ + ((a_ - c_) * (k2 - k1) + (b_ - c_) * k1) / k2
    assert np.allclose(signal(k1, k2, a_, b_, c_), signal(k2, k1, a_, b_swapped, c_))  # same curve, rates swapped
    assert not np.allclose(signal(k1, k2, 1.0, 0.0, 0.0), signal(k2, k1, 1.0, 0.0, 0.0))  # known responses break it
    print("A->B->C rate exchange: exact with free responses, broken by a known intermediate response")
    print("all checks passed")
