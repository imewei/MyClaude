"""Identifiability of y = A exp(-(t/tau)^beta): FIM, profile likelihood, window, reparameterisation, prior.

numpy + scipy only, seeded. Known additive Gaussian noise sd SIG, so chi2 = sum r^2 and F = J^T J with
J = S / SIG. theta = (A, ln tau, beta); times are in units of the true tau (= 1). Every printed claim is
asserted, so a wrong number fails loudly (the tables quoted in the references come from this output). Run: python3 stretched_exp_identifiability.py  (about 40 s).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq, least_squares
from scipy.special import digamma, gammaln
from scipy.stats import chi2

Arr = NDArray[np.float64]
SIG, N = 0.01, 40
TRUE = np.array([1.0, 0.0, 0.6])  # (A, ln tau, beta); tau = 1
LO, HI = np.array([0.0, -12.0, 0.1]), np.array([5.0, 12.0, 2.0])  # box bounds; they also truncate profiles
C1, C3 = chi2.ppf(0.95, 1), chi2.ppf(0.95, 3)  # 3.84 pointwise; 7.81 simultaneous for 3 parameters
WIN = {"wide": (0.01, 100.0), "short": (0.01, 0.05), "late": (1.0, 10.0), "mid": (0.01, 1.0)}  # t range in units of tau
STEP = np.array([0.005, 0.03, 0.01])  # first profile step per parameter; grows by 2x


def kww(t: Arr, th: Arr) -> Arr:
    A, lt, b = th
    return A * np.exp(-np.exp(b * (np.log(t) - lt)))


def sens(t: Arr, th: Arr) -> Arr:
    """Sensitivity matrix S[i, j] = d f(t_i) / d theta_j (analytic)."""
    A, lt, b = th
    z = np.log(t) - lt
    u = np.exp(b * z)
    e = np.exp(-u)
    return np.column_stack([e, A * b * u * e, -A * z * u * e])


def fisher(t: Arr, th: Arr, sig: float = SIG) -> Arr:
    J = sens(t, th) / sig
    return J.T @ J


def mle(t: Arr, y: Arr, sig: float = SIG) -> tuple[Arr, float]:
    """Least squares from three starts, best kept; returns (theta_hat, chi2_min)."""
    fits = [
        least_squares(lambda th: (kww(t, th) - y) / sig, x0, bounds=(LO, HI), x_scale=[1, 1, 0.3])
        for x0 in ([1.0, 0.0, 0.7], [1.0, -1.0, 1.2], [1.0, 1.0, 0.4])
    ]
    best = min(fits, key=lambda s: s.cost)
    return best.x, 2 * best.cost


def to_phi(th: Arr, kind: str, tc: float) -> Arr:
    """Time parameter s = phi[1] in place of ln tau. 'mean': ln<tau> = ln tau + ln Gamma(1 + 1/beta).
    'rate': ln of the local time T_c = 1/(-d ln y/dt) at t = tc, ln T_c = ln tc - ln beta - beta (ln tc - ln tau)."""
    A, lt, b = th
    s = {"tau": lt, "mean": lt + gammaln(1 + 1 / b), "rate": np.log(tc) - np.log(b) - b * (np.log(tc) - lt)}[kind]
    return np.array([A, s, b])


def to_theta(phi: Arr, kind: str, tc: float) -> Arr:
    A, s, b = phi
    lt = {"tau": s, "mean": s - gammaln(1 + 1 / b), "rate": np.log(tc) - (np.log(tc) - np.log(b) - s) / b}[kind]
    return np.array([A, lt, b])


def profile_edge(t: Arr, y: Arr, kind: str, tc: float, phi: Arr, c2min: float, k: int, c: float, sign: int) -> tuple[float, Arr]:
    """One edge of {v : chi2_prof(v) - chi2_min <= c}, v = phi[k], and the nuisance parameters there;
    (+-inf, nuisance at the bound) if the box bound is reached first. Continuation from the MLE outward
    (warm starts), then brentq inside the bracket.
    shortcut: assumes a unimodal profile; check by plotting it (Delta chi2 against v) before trusting an edge."""

    def at(v: float, q0: Arr) -> tuple[float, Arr]:
        res = least_squares(
            lambda q: (kww(t, to_theta(np.insert(q, k, v), kind, tc)) - y) / SIG,
            q0, bounds=(np.delete(LO, k), np.delete(HI, k)), x_scale="jac",
        )
        return 2 * res.cost - c2min, res.x

    bound = HI[k] if sign > 0 else LO[k]
    v0, q0, step = float(phi[k]), np.delete(phi, k), float(STEP[k])
    while True:
        v1 = v0 + sign * step
        if sign * (v1 - bound) >= 0:
            v1 = float(bound)
        d, q1 = at(v1, q0)
        if d > c:
            edge = float(brentq(lambda v, q=q0: at(v, q)[0] - c, min(v0, v1), max(v0, v1)))
            return edge, at(edge, q0)[1]
        if v1 == bound:
            return sign * np.inf, q1
        v0, q0, step = v1, q1, step * 2.0


def interval(t: Arr, y: Arr, th: Arr, c2min: float, k: int, c: float, kind: str = "tau", tc: float = 1.0) -> tuple[float, float, Arr, Arr]:
    """(lower edge, upper edge, nuisance at the lower edge, nuisance at the upper edge) of the profile interval."""
    phi = to_phi(th, kind, tc)
    (lo, q_lo), (hi, q_hi) = (profile_edge(t, y, kind, tc, phi, c2min, k, c, sg) for sg in (-1, +1))
    return lo, hi, q_lo, q_hi


def interior(q: Arr, k: int) -> bool:
    """True if no nuisance parameter (all but index k) sits on a box bound."""
    return bool(np.all((q > np.delete(LO, k) + 0.02) & (q < np.delete(HI, k) - 0.02)))


def grid_posterior(t: Arr, y: Arr, lt0: float, half: float, m0: float, s0: float) -> tuple[float, float]:
    """Posterior mean and sd of ln tau on a (ln tau, beta) grid. Prior ln tau ~ N(m0, s0^2), beta ~ U(0.2, 1),
    A flat and integrated out analytically (Gaussian in A)."""
    lt, b = lt0 + np.linspace(-half, half, 401), np.linspace(0.2, 1.0, 321)
    LT, B = np.meshgrid(lt, b, indexing="ij")
    g = np.exp(-np.exp(B[..., None] * (np.log(t) - LT[..., None])))
    gg, gy = (g * g).sum(-1), (g * y).sum(-1)
    logp = gy**2 / gg / (2 * SIG**2) - 0.5 * np.log(gg) - 0.5 * ((LT - m0) / s0) ** 2
    p = np.exp(logp - logp.max())
    pl = p.sum(1) / p.sum()
    mean = float((pl * lt).sum())
    return mean, float(np.sqrt((pl * (lt - mean) ** 2).sum()))


def main() -> None:
    # 0. structural: y = a*b*exp(-k t) depends on (a, b) only through a*b -> S is rank 2 for ANY data
    t = np.geomspace(0.01, 100, N)
    a, b, k = 0.7, 0.5, 2.0
    S = np.column_stack([b * np.exp(-k * t), a * np.exp(-k * t), -a * b * t * np.exp(-k * t)])
    sv = np.linalg.svd(S, compute_uv=False)
    assert sv[-1] < 1e-12 * sv[0], sv
    assert np.linalg.svd(sens(t, TRUE), compute_uv=False)[-1] > 1e-3  # the stretched exponential is locally identifiable
    print(f"structural: singular values of S for y = a b exp(-kt): {sv}")

    # 1. FIM spectrum and condition number, wide vs short window, one seeded data set each
    rng = np.random.default_rng(11)
    ts, ys, ths, c2s, cond = {}, {}, {}, {}, {}
    for name in ("wide", "short"):
        ts[name] = np.geomspace(*WIN[name], N)
        ys[name] = kww(ts[name], TRUE) + SIG * rng.standard_normal(N)
        ths[name], c2s[name] = mle(ts[name], ys[name])
        F = fisher(ts[name], ths[name])
        d = np.sqrt(np.diag(F))
        w, V = np.linalg.eigh(F)
        cond[name] = (w[-1] / w[0], np.linalg.cond(F / np.outer(d, d)))
        print(f"{name:5s} theta_hat {np.round(ths[name], 3)}  eig(F) {w}  cond(F) {cond[name][0]:.3g}  "
              f"cond(unit-diagonal F) {cond[name][1]:.3g}  sloppiest direction (A, ln tau, beta) {np.round(V[:, 0], 2)}")
        Ci = np.linalg.inv(F)
        sds, fixed = np.sqrt(np.diag(Ci)), np.sqrt(np.linalg.inv(F[1:, 1:])[0, 0])  # fixed: sd(ln tau) if A is known
        print(f"      sd (A, ln tau, beta) {np.round(sds, 4)}; corr(A, ln tau) {Ci[0, 1] / sds[0] / sds[1]:+.2f}, "
              f"corr(A, beta) {Ci[0, 2] / sds[0] / sds[2]:+.2f}, corr(ln tau, beta) {Ci[1, 2] / sds[1] / sds[2]:+.2f}; "
              f"sd(ln tau) with A fixed {fixed:.4f}")
        assert fixed < sds[1]
    assert cond["short"][0] > 100 * cond["wide"][0] and cond["short"][1] > 10 * cond["wide"][1]

    # 2. profile intervals: pointwise (chi2_1) and simultaneous (chi2_3), against Wald
    width = {}
    for name in ("wide", "short"):
        Ci = np.linalg.inv(fisher(ts[name], ths[name]))
        for k, label in ((1, "ln tau"), (2, "beta")):
            *pw, q_lo, q_hi = interval(ts[name], ys[name], ths[name], c2s[name], k, C1)
            si = interval(ts[name], ys[name], ths[name], c2s[name], k, C3)[:2]
            wd = ths[name][k] + 1.96 * np.sqrt(Ci[k, k]) * np.array([-1.0, 1.0])
            width[name, label] = pw[1] - pw[0]
            print(f"{name:5s} {label:6s} MLE {ths[name][k]:7.3f}  profile 95% pointwise [{pw[0]:7.3f}, {pw[1]:7.3f}]  "
                  f"simultaneous [{si[0]:7.3f}, {si[1]:7.3f}]  Wald [{wd[0]:7.3f}, {wd[1]:7.3f}]")
            assert si[0] <= pw[0] + 1e-9 and si[1] >= pw[1] - 1e-9  # simultaneous contains pointwise
            if name == "wide":
                assert pw[0] <= TRUE[k] <= pw[1] and si[0] <= TRUE[k] <= si[1]
            if k == 1:  # upper arm / lower arm of the profile interval: symmetric (Wald-like) only in the wide window
                arms = (pw[1] - ths[name][k]) / (ths[name][k] - pw[0])
                assert (0.8 < arms < 1.25) if name == "wide" else arms > 1.5
                print(f"      nuisance (A, beta) at the lower edge {np.round(q_lo, 3)}, at the upper edge {np.round(q_hi, 3)}")
                assert interior(q_lo, k) and interior(q_hi, k)  # both edges are set by the data, not by a box bound
    lo, hi, q_lo, q_hi = interval(ts["short"], ys["short"], ths["short"], c2s["short"], 1, C1, "mean")
    print(f"short ln<tau> MLE {to_phi(ths['short'], 'mean', 1.0)[1]:7.3f}  profile 95% pointwise [{lo:7.3f}, {hi:7.3f}]; "
          f"nuisance (A, beta) at the edges {np.round(q_lo, 3)} {np.round(q_hi, 3)}")
    assert np.isinf(hi) or np.isinf(lo)  # the mean time is open on at least one side when the window stops at 0.05 tau
    assert width["short", "ln tau"] > 5 * width["wide", "ln tau"] and width["short", "beta"] > 5 * width["wide", "beta"]

    # 3. Monte Carlo (200 data sets each): profile versus Wald coverage of ln tau and spread against the Cramer-Rao bound,
    #    then the bound against the noise level
    for name in ("wide", "short"):
        t, rng, cov_p, cov_w, est = np.geomspace(*WIN[name], N), np.random.default_rng(21), 0, 0, []
        for _ in range(200):
            y = kww(t, TRUE) + SIG * rng.standard_normal(N)
            th, c2 = mle(t, y)
            lo, hi, *_ = interval(t, y, th, c2, 1, C1)
            cov_p += bool(lo <= TRUE[1] <= hi)
            cov_w += abs(th[1] - TRUE[1]) <= 1.96 * np.sqrt(np.linalg.inv(fisher(t, th))[1, 1])
            est.append(th[1])
        crb = np.sqrt(np.linalg.inv(fisher(t, TRUE))[1, 1])
        q1, q3 = np.percentile(est, [25, 75])
        print(f"{name:5s} coverage of the nominal 95% interval for ln tau: profile {cov_p / 200:.3f}, Wald {cov_w / 200:.3f}; "
              f"sd of the MLE / Cramer-Rao sd {np.std(est) / crb:.2f}, interquartile-based {(q3 - q1) / 1.349 / crb:.2f}")
        assert cov_p / 200 >= 0.92  # nominal 0.95, binomial sd 0.015 on 200 draws: an interval built at the 90 % level (about 0.90) fails
        assert cov_w / 200 > 0.92 if name == "wide" else cov_w / 200 < cov_p / 200 - 0.03
        assert 0.8 < (q3 - q1) / 1.349 / crb < 1.3  # the spread is of the order of the bound in both windows
    t = np.geomspace(*WIN["wide"], N)
    for sig in (0.01, 0.1, 0.4):  # wide window, noise from 1% to 40% of A
        rng, est = np.random.default_rng(22), []
        for _ in range(150):
            est.append(mle(t, kww(t, TRUE) + sig * rng.standard_normal(N), sig)[0][1])
        crb, sd = np.sqrt(np.linalg.inv(fisher(t, TRUE, sig))[1, 1]), np.std(est)
        q1, q3 = np.percentile(est, [25, 75])
        print(f"wide  sigma {sig:4.2f}: Cramer-Rao sd of ln tau {crb:.3f}, sd of the MLE {sd:.3f} (ratio {sd / crb:.2f}), "
              f"interquartile-based ratio {(q3 - q1) / 1.349 / crb:.2f}")
        assert 0.85 < sd / crb < (1.2 if sig == 0.01 else 1.35) if sig < 0.4 else sd / crb > 1.5  # attained, then not
        assert 0.8 < (q3 - q1) / 1.349 / crb < 1.25  # the robust spread stays near the bound; outliers inflate the sd

    # 4. which time is best determined depends on the window and on A: width of the 95% profile interval of ln(time)
    #    for tau, the mean time <tau> and the local time T_c at the window centre; 30 data sets per window, A free
    kinds, w4, frac = ("tau", "mean", "rate"), {}, {}
    rng = np.random.default_rng(31)
    for name in ("short", "wide", "late"):
        t, tc, ws = np.geomspace(*WIN[name], N), np.sqrt(WIN[name][0] * WIN[name][1]), []
        for _ in range(30):
            y = kww(t, TRUE) + SIG * rng.standard_normal(N)
            th, c2 = mle(t, y)
            ws.append([np.subtract(*interval(t, y, th, c2, 1, C1, kind, tc)[1::-1]) for kind in kinds])
        w4[name], frac[name] = dict(zip(kinds, np.median(ws, axis=0))), float(np.mean(np.array(ws)[:, 1] < np.array(ws)[:, 0]))
        print(f"{name:5s} median width of the 95% profile interval of ln(time): " + "  ".join(f"{kd} {w4[name][kd]:.3f}" for kd in kinds)
              + f"; mean time narrower than tau in {frac[name]:.0%} of the data sets")
    assert w4["late"]["mean"] < 0.75 * w4["late"]["tau"] and frac["late"] > 0.8  # early decay missing: the mean time is better
    assert w4["short"]["mean"] > w4["short"]["tau"] and frac["short"] < 0.2  # window ends before tau: worse
    assert w4["short"]["rate"] < 0.5 * w4["short"]["tau"]  # a time defined where the data are is determined
    assert 0.8 < w4["wide"]["mean"] / w4["wide"]["tau"] < 1.25 and frac["wide"] < 0.35  # wide window: no gain from the mean time

    # 4b. the same comparison from Fisher information at the true values (delta method), A free and A fixed, and a
    #     0.01 to 1 tau window: sd of ln tau, ln <tau>, ln T_c with d ln T_c = (beta, -1/beta - (ln t_c - ln tau)) in (ln tau, beta)
    fs: dict[tuple[str, bool], dict[str, float]] = {}
    for name in ("short", "wide", "late", "mid"):
        a_, b_ = WIN[name]
        F = fisher(np.geomspace(a_, b_, N), TRUE)
        beta = TRUE[2]
        grad = {"tau": [0.0, 1.0, 0.0], "mean": [0.0, 1.0, -digamma(1 + 1 / beta) / beta**2],
                "rate": [0.0, beta, -1 / beta - (np.log(np.sqrt(a_ * b_)) - TRUE[1])]}
        for fix_a in (False, True):
            sl = slice(1, 3) if fix_a else slice(0, 3)
            Ci = np.linalg.inv(F[sl, sl])
            fs[name, fix_a] = {k: float(np.sqrt(np.array(g)[sl] @ Ci @ np.array(g)[sl])) for k, g in grad.items()}
            print(f"{name:5s} Fisher sd of ln(time), A {'fixed' if fix_a else 'free '}: " + "  ".join(f"{k} {v:.3f}" for k, v in fs[name, fix_a].items()))
    for name in ("short", "wide", "late"):
        assert fs[name, False]["rate"] < min(fs[name, False]["tau"], fs[name, False]["mean"])  # A free: T_c best everywhere
    assert fs["late", False]["mean"] < 0.6 * fs["late", False]["tau"] and fs["mid", False]["mean"] > 2 * fs["mid", False]["tau"]
    assert 0.9 < fs["wide", False]["mean"] / fs["wide", False]["tau"] < 1.25  # A free: equal in the wide window
    assert all(fs[n, True]["mean"] > 0.75 * fs[n, True]["tau"] for n in WIN)  # A fixed: the mean time is never clearly better
    assert fs["wide", True]["mean"] > 1.3 * fs["wide", True]["tau"] and fs["late", True]["rate"] > fs["late", True]["tau"]  # T_c not best, late

    # 5. window sweep and sampling density (Fisher information at the true values)
    for tmax in (0.05, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0):
        t = np.geomspace(0.01, tmax, N)
        Ci, F = np.linalg.inv(fisher(t, TRUE)), fisher(t, TRUE)
        print(f"t_max/tau {tmax:6.2f}: sd(ln tau) {np.sqrt(Ci[1, 1]):.3f}  sd(beta) {np.sqrt(Ci[2, 2]):.3f}  cond(F) {np.linalg.cond(F):.3g}")
    sd_ln = {tm: np.sqrt(np.linalg.inv(fisher(np.geomspace(0.01, tm, N), TRUE))[1, 1]) for tm in (0.05, 1.0, 100.0)}
    assert sd_ln[0.05] > 20 * sd_ln[1.0] and sd_ln[1.0] < 1.2 * sd_ln[100.0]  # the window must reach about one tau; more adds little
    sd = [np.sqrt(np.linalg.inv(fisher(np.geomspace(0.01, 100, n), TRUE))[1, 1]) for n in (20, 40, 80)]
    assert abs(sd[0] / sd[1] - np.sqrt(2)) < 0.15 and abs(sd[1] / sd[2] - np.sqrt(2)) < 0.15  # sd ~ 1/sqrt(points)

    # 6. sloppiness of a 3-mode Maxwell sum G = sum g_i exp(-t/tau_i), parameters (ln g_i, ln tau_i): finite-difference
    #    FIM spectrum, then the expected (noise-free) profile chi2 when the middle ln tau is moved by -0.3 and +0.3 (-26% and +35% in tau)
    #    and the other five parameters are refitted from 5 jittered starts. Any parameter set found with small chi2 proves non-uniqueness.
    def maxwell(t: Arr, th: Arr) -> Arr:
        return (np.exp(th[0::2]) * np.exp(-t[:, None] / np.exp(th[1::2]))).sum(1)

    def refit(t: Arr, th: Arr, y0: Arr, dv: float, rng: np.random.Generator) -> float:
        """chi2 after moving th[3] by dv and refitting the other five from a start jittered by 0.1 (seeded rng)."""
        q0 = np.delete(th, 3) + 0.1 * rng.standard_normal(5)
        return float(2 * least_squares(lambda q: (maxwell(t, np.insert(q, 3, th[3] + dv)) - y0) / SIG, q0).cost)

    t, rng, d6 = np.geomspace(0.01, 100, N), np.random.default_rng(51), {}
    for ratio in (10.0, 2.0):
        th = np.log(np.ravel([[g, tau] for g, tau in zip((0.3, 0.4, 0.3), (1 / ratio, 1.0, ratio))]))
        y0 = maxwell(t, th)
        S = np.column_stack([(maxwell(t, th + 1e-6 * e) - maxwell(t, th - 1e-6 * e)) / 2e-6 for e in np.eye(6)]) / SIG
        lw = np.log10(np.linalg.eigvalsh(S.T @ S))
        d6[ratio] = [min(refit(t, th, y0, dv, rng) for _ in range(5)) for dv in (-0.3, +0.3)]
        print(f"Maxwell, adjacent tau ratio {ratio:4.1f}: log10 eig(F) {np.round(lw, 1)} (spread {lw[-1] - lw[0]:.1f} decades); "
              f"expected profile chi2 for ln tau of the middle mode moved by -0.3 / +0.3: {np.round(d6[ratio], 2)}")
        d6[ratio].append(lw[-1] - lw[0])
    assert max(d6[2.0][:2]) < C1 < min(d6[10.0][:2])  # ratio 2: a shift of 0.3 in ln tau is inside the 95% profile; ratio 10: excluded
    assert d6[2.0][2] > 6 and d6[10.0][2] < 4  # eigenvalue spread: many decades (sloppy) against a few

    # 7. Bayesian counterpart: prior sensitivity (prior centred 1 below / 1 above ln tau_true, sd 1) and contraction
    for name, half in (("wide", 0.3), ("short", 6.0)):
        res = [grid_posterior(ts[name], ys[name], ths[name][1], half, m0, 1.0) for m0 in (-1.0, 1.0)]
        shift_mean, contr = abs(res[0][0] - res[1][0]), 1 - np.mean([r[1] ** 2 for r in res])
        print(f"{name:5s} posterior ln tau: mean/sd {np.round(res[0], 3)} vs {np.round(res[1], 3)}; "
              f"mean shift {shift_mean:.3f}, contraction 1 - var_post/var_prior {contr:.3f}")
        assert (shift_mean < 0.05 and contr > 0.99) if name == "wide" else (shift_mean > 0.3 and contr < 0.6)

    # 8. design: ONE added point chosen to shrink var(ln tau) most (c-optimal, Sherman-Morrison), linearised at the
    #    short-window fit, which is itself poorly determined: so add the point, refit, and check the profile shrinks.
    th, t, y = ths["short"], ts["short"], ys["short"]
    Fi = np.linalg.inv(fisher(t, th))
    cand = np.geomspace(1e-3, 1e3, 400)
    s_c = sens(cand, th) / SIG
    gain = (s_c @ Fi[:, 1]) ** 2 / (1 + np.einsum("ij,jk,ik->i", s_c, Fi, s_c))
    i = int(np.argmax(gain))
    t2, y2 = np.append(t, cand[i]), np.append(y, kww(cand[i : i + 1], TRUE) + SIG * np.random.default_rng(41).standard_normal(1))
    th2, c22 = mle(t2, y2)
    lo2, hi2, *_ = interval(t2, y2, th2, c22, 1, C1)
    w_before, w_after = width["short", "ln tau"], hi2 - lo2
    print(f"design: best added time {cand[i]:.3g} tau-units (window ends at {WIN['short'][1]}); linearised sd(ln tau) "
          f"{np.sqrt(Fi[1, 1]):.3f} -> {np.sqrt(Fi[1, 1] - gain[i]):.3f}; profile width of ln tau after refit: {w_before:.2f} -> {w_after:.2f}")
    assert cand[i] > WIN["short"][1] and w_after < w_before / 3
    # 9. boundary: a normal mean constrained to mu >= 0 and tested at mu = 0 has Delta = max(z, 0)^2, z ~ N(0, 1): a
    #    half-half mixture of a point mass at 0 and chi2_1 (Chernoff 1954; Self and Liang 1987), so its 95% quantile is the
    #    90% point of chi2_1, 2.71, not the 95% point 3.84. Valid with the other parameters interior and identified.
    z = np.random.default_rng(2024).standard_normal(2_000_000)
    delta = np.maximum(z, 0.0) ** 2
    q95, p0 = float(np.quantile(delta, 0.95)), float(np.mean(delta == 0))
    print(f"boundary: P(Delta = 0) {p0:.3f}, 95% quantile {q95:.3f} (chi2_1 90% point {chi2.ppf(0.9, 1):.3f}, 95% point {C1:.2f})")
    assert abs(p0 - 0.5) < 2e-3 and abs(q95 - chi2.ppf(0.9, 1)) < 0.05
    print("all self-checks passed")


if __name__ == "__main__":
    main()
