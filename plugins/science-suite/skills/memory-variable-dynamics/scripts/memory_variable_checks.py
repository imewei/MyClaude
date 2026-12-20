"""Memory-variable checks: Prony vs internal-variable ODEs, Kovacs hump, structure-dependent tau, stiffness, springpot modes.

numpy + scipy only, seeded. Every claim quoted in SKILL.md is asserted here, so a wrong number fails loudly.
Run: python3 -B memory_variable_checks.py  (a few seconds)

Units are arbitrary and dimensionless. The two sides of each comparison are computed independently:
quadrature of the hereditary integral against ODE integration; closed-form modes against ODE integration.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, least_squares
from scipy.special import gamma as gamma_fn

Arr = NDArray[np.float64]


def check_prony_equals_odes() -> None:
    """Boltzmann integral with an N-term Prony kernel == N linear ODEs, for a smooth history plus a strain step."""
    rng = np.random.default_rng(0)
    tau = np.logspace(-2, 2, 5)
    g, g_inf = rng.uniform(0.2, 1.0, tau.size), 0.4
    amp, ph = rng.uniform(0.1, 0.5, 6), rng.uniform(0.0, 2 * np.pi, 6)
    om = np.exp(rng.uniform(np.log(0.05), np.log(20.0), 6))
    t_s, d_s, t_end = 3.0, 0.3, 12.0  # strain step of size d_s at t_s
    t_eval = np.linspace(0.1, t_end, 60)
    assert t_s not in t_eval

    def smooth(t: float) -> float:  # gamma_s(0) = 0
        return float(np.sum(amp * np.sin(om * t + ph)) - np.sum(amp * np.sin(ph)))

    def rate(t: float) -> float:
        return float(np.sum(amp * om * np.cos(om * t + ph)))

    def strain(t: float) -> float:
        return smooth(t) + (d_s if t >= t_s else 0.0)

    def modulus(t: float) -> float:
        return g_inf + float(np.sum(g * np.exp(-t / tau)))

    def hereditary(t: float) -> float:  # int G(t-s) d gamma(s): smooth part by quadrature, step analytically
        val = quad(lambda s: modulus(t - s) * rate(s), 0.0, t, epsabs=1e-12, epsrel=1e-12, limit=500)[0]
        return val + (d_s * modulus(t - t_s) if t >= t_s else 0.0)

    def integrate(rhs: object, y0: Arr, jump: Arr) -> Arr:  # restart at the step; returns states at t_eval
        pre, post = t_eval[t_eval < t_s], t_eval[t_eval > t_s]
        kw = {"method": "DOP853", "rtol": 1e-11, "atol": 1e-13}
        a = solve_ivp(rhs, (0.0, t_s), y0, t_eval=np.append(pre, t_s), **kw)  # type: ignore[call-overload]
        b = solve_ivp(rhs, (t_s, t_end), a.y[:, -1] + jump, t_eval=post, **kw)  # type: ignore[call-overload]
        return np.hstack([a.y[:, :-1], b.y])

    ref = np.array([hereditary(t) for t in t_eval])
    gam = np.array([strain(t) for t in t_eval])
    scale = float(np.max(np.abs(ref)))

    # Form 1: sigma_i' = g_i * gamma' - sigma_i / tau_i; a strain step is an impulse: sigma_i += g_i * d_s.
    def rhs_sig(t: float, s: Arr) -> Arr:
        return g * rate(t) - s / tau

    sig = g_inf * gam + integrate(rhs_sig, np.zeros(tau.size), g * d_s).sum(0)
    no_jump = g_inf * gam + integrate(rhs_sig, np.zeros(tau.size), np.zeros(tau.size)).sum(0)

    # Form 2 (takes measured strain, no derivative, no jump rule): q_i' = (gamma - q_i)/tau_i, sigma_i = g_i (gamma - q_i).
    def rhs_q(t: float, q: Arr) -> Arr:
        return (strain(t) - q) / tau

    q = integrate(rhs_q, np.zeros(tau.size), np.zeros(tau.size))  # q(0) = gamma(0) = 0: rest state
    sig_q = g_inf * gam + (g[:, None] * (gam[None, :] - q)).sum(0)

    e1, e2 = np.max(np.abs(sig - ref)) / scale, np.max(np.abs(sig_q - ref)) / scale
    e_nj = np.max(np.abs(no_jump - ref)) / scale
    print(f"(a) max |ODE - integral| / max|sigma|: sigma-form {e1:.1e}, q-form {e2:.1e}; dropping the step jump {e_nj:.1e}")
    assert e1 < 1e-11 and e2 < 1e-11
    assert e_nj > 1e-2  # the test is sensitive to the impulse term


def _grid(s_end: float) -> Arr:
    s = np.concatenate([[0.0], np.logspace(-2, np.log10(s_end), 600)])
    s[-1] = s_end  # logspace can overshoot the last point by one ulp
    return s


def kovacs(
    tau: Arr,
    w: Arr,
    temps: tuple[float, float, float],
    a: float = 0.0,
    x: float = 0.5,
    mode_wise: bool = False,
    s_end: float = 2000.0,
    ramp: float = 0.0,
) -> tuple[float, float, Arr, Arr, Arr]:
    """Two-step history T0 -> T1 (hold until the total deviation equals its T2 equilibrium) -> T2.

    Mode i: d_i' = -(d_i - w_i T) / (tau_i * shift), total d = sum d_i, equilibrium d_eq(T) = T (sum w = 1).
    shift = exp(-a [x (T - T2) + (1 - x) (T_f - T2)]), T_f = fictive temperature: the total d (one clock common
    to all modes, TNM-type) or the mode's own d_i / w_i (mode_wise). a = 0 is the linear model.
    ramp > 0 makes the quench T0 -> T1 a linear ramp of that duration (finite cooling rate) instead of a jump.
    Returns (t1, reduced hold time, s, reduced time xi(s), response d(t1 + s) - T2); xi = int dt / shift is a
    clock only for a common shift.
    """
    t0, t_1, t_2 = temps

    def rhs(temp: float, ramp_t: float = 0.0):  # type: ignore[no-untyped-def]
        def f(t: float, y: Arr) -> Arr:
            d = y[:-1]
            temp_t = temp if ramp_t == 0.0 else t0 + (temp - t0) * min(t / ramp_t, 1.0)
            t_f = d / w if mode_wise else d.sum()
            shift = np.exp(-a * (x * (temp_t - t_2) + (1.0 - x) * (t_f - t_2)))
            return np.concatenate([-(d - w * temp_t) / (tau * shift), [np.mean(1.0 / shift)]])

        return f

    kw = {"method": "Radau", "rtol": 1e-9, "atol": 1e-12}
    hold = solve_ivp(rhs(t_1, ramp), (0.0, 20.0 * tau.max()), np.append(w * t0, 0.0), dense_output=True, **kw)  # type: ignore[call-overload]
    t1 = brentq(lambda t: float(hold.sol(t)[:-1].sum()) - t_2, 0.0, 20.0 * tau.max(), xtol=1e-14)
    y1 = hold.sol(t1)
    xi1, y1[-1] = float(y1[-1]), 0.0
    s = _grid(s_end)
    rec = solve_ivp(rhs(t_2), (0.0, s_end), y1, t_eval=s, **kw)  # type: ignore[call-overload]
    return t1, xi1, s, rec.y[-1], rec.y[:-1].sum(0) - t_2


def kovacs_linear(tau: Arr, w: Arr, temps: tuple[float, float, float], s: Arr) -> tuple[float, Arr]:
    """Closed form, no ODE: response = (T0 - T1) phi(t1 + s) - (T2 - T1) phi(s), phi(t) = sum w_i exp(-t/tau_i)."""
    t0, t_1, t_2 = temps

    def phi(t: Arr | float) -> Arr:
        return (w * np.exp(-np.atleast_1d(t)[:, None] / tau)).sum(1)

    t1 = brentq(lambda t: (t0 - t_1) * float(phi(t)[0]) - (t_2 - t_1), 0.0, 20.0 * tau.max(), xtol=1e-14)
    return t1, (t0 - t_1) * phi(t1 + s) - (t_2 - t_1) * phi(s)


def check_kovacs() -> None:
    temps = (1.0, -1.0, 0.0)
    mirror = (-1.0, 1.0, 0.0)
    two_tau, two_w = np.array([1.0, 100.0]), np.array([0.5, 0.5])

    # linear, two modes: ODE integration against the closed form; hump present, non-negative, returns to zero
    t1, _, s, _, r = kovacs(two_tau, two_w, temps)
    t1c, rc = kovacs_linear(two_tau, two_w, temps, s)
    hump, s_pk = float(r.max()), float(s[r.argmax()])
    print(f"(b) 2 modes (tau 1, 100): t1 = {t1:.3f}, hump {hump:.4f} at s = {s_pk:.2f}, final {r[-1]:.1e}; closed form t1 = {t1c:.3f}")
    assert abs(t1 - t1c) < 1e-6 and np.max(np.abs(r - rc)) < 1e-6
    assert abs(r[0]) < 1e-9 and hump > 0.1 and 0 < r.argmax() < r.size - 1 and r.min() > -1e-9 and abs(r[-1]) < 1e-6 * hump

    # linear, one mode: no hump, for the ODE and for the closed form
    one_tau, one_w = np.array([10.0]), np.array([1.0])
    r1 = kovacs(one_tau, one_w, temps)[4]
    r1c = kovacs_linear(one_tau, one_w, temps, s)[1]
    print(f"    1 mode: max |response| = {np.abs(r1).max():.1e} (ODE), {np.abs(r1c).max():.1e} (closed form)")
    assert np.abs(r1).max() < 1e-9 and np.abs(r1c).max() < 1e-9

    # the hump needs a spread of times: equal tau is one mode; the height then grows with the ratio
    heights = {ratio: float(kovacs(np.array([1.0, ratio]), two_w, temps)[4].max()) for ratio in (1.0, 2.0, 10.0, 100.0)}
    print("    hump height against tau-ratio:", {k: round(v, 4) for k, v in heights.items()})
    assert abs(heights[1.0]) < 1e-9 and 0 < heights[2.0] < heights[10.0] < heights[100.0]

    # the linear model is odd and homogeneous: mirrored protocol = negated response, doubled amplitude = doubled response
    r_m = kovacs(two_tau, two_w, mirror)[4]
    r_2x = kovacs(two_tau, two_w, (2.0, -2.0, 0.0))[4]
    assert np.max(np.abs(r + r_m)) < 1e-6 and np.max(np.abs(r_2x / 2.0 - r)) < 1e-6
    print("    linear: mirrored protocol = -response, doubled amplitude = 2 x response (both to 1e-6)")

    # (c) structure-dependent tau, one clock common to all modes (TNM-type, linearised): a change of time axis only
    a, x = 0.5, 0.5
    tn, xi1, sn, xi, rn = kovacs(two_tau, two_w, temps, a=a, x=x)
    rn_m = kovacs(two_tau, two_w, mirror, a=a, x=x)[4]
    rn_big = kovacs(two_tau, two_w, (2.0, -2.0, 0.0), a=a, x=x)[4] / 2.0
    print(f"(c) common shift (a = {a}, x = {x}): t1 = {tn:.3f} (linear {t1:.3f}), hump {rn.max():.4f} at s = {sn[rn.argmax()]:.2f} (linear {hump:.4f} at {s_pk:.2f})")
    print(f"    in reduced time: hold {xi1:.3f}, response collapses on the linear curve to {np.max(np.abs(rn - kovacs_linear(two_tau, two_w, temps, xi)[1])):.1e}")
    print(f"    real-time asymmetry |r + r_mirror|/hump = {np.max(np.abs(rn + rn_m)) / hump:.3f}; amplitude-scaling spread = {np.max(np.abs(rn_big - rn)) / hump:.3f}; mirror hump {-rn_m.min():.4f}")
    assert abs(xi1 - t1c) < 1e-6 and np.max(np.abs(rn - kovacs_linear(two_tau, two_w, temps, xi)[1])) < 1e-8  # exact collapse
    assert max(abs(rn.max() - hump), abs(rn_m.min() + hump), abs(rn_big.max() - hump)) < 1e-4  # height unchanged (peak sampled on the s grid)
    assert abs(tn - t1) > 0.1 * t1 and abs(sn[rn.argmax()] - s_pk) > 0.03 * s_pk  # timing moves
    assert np.max(np.abs(rn + rn_m)) > 0.05 * hump and np.max(np.abs(rn_big - rn)) > 0.02 * hump  # real-time shape loses the symmetries

    # mode-wise structure dependence (each mode feels its own fictive temperature): the height changes
    rw = kovacs(two_tau, two_w, temps, a=a, x=x, mode_wise=True)[4]
    rw_m = kovacs(two_tau, two_w, mirror, a=a, x=x, mode_wise=True)[4]
    rw_big = kovacs(two_tau, two_w, (2.0, -2.0, 0.0), a=a, x=x, mode_wise=True)[4] / 2.0
    print(f"    mode-wise shift: hump {rw.max():.4f}, mirrored {-rw_m.min():.4f}, doubled amplitude / 2: {rw_big.max():.4f} (linear {hump:.4f})")
    assert abs(rw.max() - hump) > 0.02 * hump and abs(-rw_m.min() - rw.max()) > 0.03 * hump and abs(rw_big.max() - rw.max()) > 0.03 * hump
    assert rw.min() > -1e-9

    # the clock result needs instantaneous temperature steps: a finite-rate quench (ramp of duration 2) breaks it
    h_inst = kovacs(two_tau, two_w, temps, a=2.0, x=x)[4].max()
    t1_lin_r, _, _, _, r_lin_r = kovacs(two_tau, two_w, temps, ramp=2.0)
    t1_nl_r, _, _, _, r_nl_r = kovacs(two_tau, two_w, temps, a=2.0, x=x, ramp=2.0)
    print(f"    a = 2, jump: height {h_inst:.4f}; ramp 2: linear {r_lin_r.max():.4f}, nonlinear {r_nl_r.max():.4f}")
    assert abs(h_inst - hump) < 1e-4 and t1_lin_r > 2.0 and t1_nl_r > 2.0  # hold ends after the ramp
    assert r_lin_r.max() - r_nl_r.max() > 2e-3  # 0.4398 against 0.4364, grid resolution of the peak is 1e-4

    # nonlinearity does not create a hump from one mode; a -> 0 returns the linear model
    for mw in (False, True):
        rn1 = kovacs(one_tau, one_w, temps, a=a, x=x, mode_wise=mw)[4]
        print(f"    nonlinear 1 mode (mode_wise={mw}): max |response| = {np.abs(rn1).max():.1e}")
        assert np.abs(rn1).max() < 1e-9
    r_small = kovacs(two_tau, two_w, temps, a=1e-4, x=x)[4]
    assert np.max(np.abs(r_small - r)) < 1e-3 * hump


def check_exponential_update() -> None:
    """Exact update for piecewise-linear strain: sigma_i <- e sigma_i + g_i tau_i (1 - e) dgamma/h, e = exp(-h/tau_i)."""
    rng = np.random.default_rng(1)
    tau, g = np.logspace(-2, 2, 5), rng.uniform(0.2, 1.0, 5)
    t = np.insert(np.cumsum(rng.uniform(0.05, 1.5, 40)), 0, 0.0)
    gam = np.cumsum(rng.normal(0.0, 0.2, t.size))
    gam -= gam[0]
    s, ode = np.zeros(5), np.zeros(5)
    worst = 0.0
    for k in range(t.size - 1):
        h, rate = t[k + 1] - t[k], (gam[k + 1] - gam[k]) / (t[k + 1] - t[k])
        e = np.exp(-h / tau)
        s = e * s + g * tau * (1.0 - e) * rate
        ode = solve_ivp(lambda _t, y, r=rate: g * r - y / tau, (t[k], t[k + 1]), ode, rtol=1e-12, atol=1e-14).y[:, -1]
        worst = max(worst, float(np.max(np.abs(s - ode))))
    print(f"    exponential update against ODE integration, 40 linear pieces: {worst:.1e}")
    assert worst < 1e-10


def check_protocol_transfer() -> None:
    """A one-mode fit to a two-mode relaxation window is at the noise floor and still mispredicts a start-up protocol."""
    rng = np.random.default_rng(3)
    g_inf, g, tau, noise = 0.2, np.array([0.5, 0.5]), np.array([1.0, 30.0]), 0.005

    def relax(t: Arr, gi: float, gs: Arr, ts: Arr) -> Arr:  # G(t) after a unit step strain
        return gi + (gs[None, :] * np.exp(-t[:, None] / ts[None, :])).sum(1)

    def startup(t: Arr, gi: float, gs: Arr, ts: Arr) -> Arr:  # stress at constant unit strain rate
        return gi * t + (gs[None, :] * ts[None, :] * (1.0 - np.exp(-t[:, None] / ts[None, :]))).sum(1)

    t_a = np.logspace(-1, np.log10(3.0), 40)
    y_a = relax(t_a, g_inf, g, tau) + noise * rng.standard_normal(t_a.size)

    def resid(p: Arr) -> Arr:
        return relax(t_a, p[0], p[1:2], p[2:3]) - y_a

    fits = [least_squares(resid, x0, bounds=([0, 0, 1e-2], [5, 5, 1e3])) for x0 in ([0.2, 0.5, 1.0], [0.5, 0.5, 3.0], [0.3, 0.7, 0.5])]
    p = min(fits, key=lambda f: f.cost).x
    rms = float(np.sqrt(np.mean(resid(p) ** 2)))
    t_b = np.logspace(-1, 2, 30)
    err = float(np.max(np.abs(startup(t_b, p[0], p[1:2], p[2:3]) / startup(t_b, g_inf, g, tau) - 1.0)))
    print(f"    protocol transfer: one-mode fit rms {rms:.4f} (noise {noise}) on relaxation 0.1-3, G_inf {p[0]:.2f} (true {g_inf}); start-up to t = 100 off by {err:.2f}")
    assert rms < 1.5 * noise and err > 0.3 and p[0] > 2 * g_inf  # the slow mode is absorbed into the plateau


def check_stiffness() -> None:
    """Strain-driven q-form with a 4-decade tau spread: explicit RK45 is stability-limited, implicit Radau is not."""
    tau = np.logspace(-3, 1, 5)

    def rhs(t: float, q: Arr) -> Arr:
        return (0.1 * np.sin(2.0 * t) - q) / tau

    out = {}
    for m in ("RK45", "Radau"):
        sol = solve_ivp(rhs, (0.0, 10.0), np.zeros(tau.size), method=m, rtol=1e-6, atol=1e-9)
        out[m] = (sol.nfev, sol.y[:, -1])
    print(f"    stiffness (tau_min = 1e-3, window 10): nfev RK45 {out['RK45'][0]}, Radau {out['Radau'][0]}")
    assert np.max(np.abs(out["RK45"][1] - out["Radau"][1])) < 1e-4
    assert out["RK45"][0] > 10 * out["Radau"][0]

    # slaved modes: tau << protocol time scale gives sigma_i = g_i tau_i gamma' (viscous); tau >> window gives g_i gamma (elastic)
    q, t_end = out["Radau"][1], 10.0
    gam, gam_dot = 0.1 * np.sin(2.0 * t_end), 0.2 * np.cos(2.0 * t_end)
    fast = gam - q[0]  # sigma_i / g_i of the tau = 1e-3 mode
    print(f"    slaved fast mode: (gamma - q)/(tau gamma') = {fast / (tau[0] * gam_dot):.4f}")
    assert abs(fast / (tau[0] * gam_dot) - 1.0) < 1e-2
    q_slow = solve_ivp(lambda t, y: (0.1 * np.sin(2.0 * t) - y) / 1e4, (0.0, t_end), [0.0], rtol=1e-10, atol=1e-13).y[0, -1]
    assert abs((gam - q_slow) / gam - 1.0) < 1e-2  # tau = 1e4 over a window of 10: sigma_i ~ g_i gamma


def check_springpot_modes() -> None:
    """Springpot G(t) = c t^-alpha / Gamma(1 - alpha) as log-spaced modes: g_k = A r_k^alpha dln(r), tau_k = 1/r_k.

    The spectrum is A r^(alpha - 1), A = c sin(pi alpha) / pi. The slow end needs care: the dropped cells below the
    first mode carry A r_lo^alpha / alpha (r_lo = r_min e^(-h/2); an elastic term when r_lo t << 1), lumped into G_inf.
    """
    alpha, c, per_dec = 0.5, 1.0, 3
    amp = c * np.sin(np.pi * alpha) / np.pi
    r = np.logspace(-4, 4, 8 * per_dec + 1)
    h = np.log(10.0) / per_dec  # each mode stands for a cell of width h in ln r
    g = amp * r**alpha * h
    g_tail = amp * (r[0] * np.exp(-h / 2)) ** alpha / alpha  # int_0^(r_min e^(-h/2)) A r^(alpha-1) dr
    t = np.logspace(-2, 2, 40)
    exact = c * t ** (-alpha) / gamma_fn(1.0 - alpha)
    full = (g[None, :] * np.exp(-t[:, None] * r[None, :])).sum(1)
    err, err_cut = np.max(np.abs((full + g_tail) / exact - 1.0)), np.max(np.abs(full / exact - 1.0))
    print(f"    springpot, {r.size} modes ({per_dec}/decade), t in [1e-2, 1e2]: max relative error {err:.1e} with the lumped tail, {err_cut:.1e} without")
    assert err < 3e-3 and err_cut > 3e-2


def check_fractional_maxwell_modes() -> None:
    """E * E_alpha(-t^alpha) as modes g_k = E K_alpha(r_k) r_k dln(r) plus a lumped slow tail; E_alpha by its power series."""
    for alpha in (0.3, 0.5, 0.8):
        h = np.log(10.0) / 4  # 4 modes per decade over 10 decades
        r = np.logspace(-6, 4, 41)
        kern = np.sin(alpha * np.pi) / np.pi * r ** (alpha - 1) / (r ** (2 * alpha) + 2 * r**alpha * np.cos(alpha * np.pi) + 1)
        tail = np.sin(alpha * np.pi) / np.pi * (r[0] * np.exp(-h / 2)) ** alpha / alpha
        t = np.logspace(-1.3, 0.3, 12)
        modes = ((kern * r * h)[None, :] * np.exp(-t[:, None] * r[None, :])).sum(1) + tail
        k = np.arange(120)
        exact = np.array([np.sum((-(ti**alpha)) ** k / gamma_fn(alpha * k + 1.0)) for ti in t])
        err = np.max(np.abs(modes / exact - 1.0))
        print(f"    fractional Maxwell modes, alpha = {alpha}: max relative error {err:.1e} (t in [0.05, 2])")
        assert err < 2e-3


def main() -> None:
    check_prony_equals_odes()
    check_kovacs()
    check_exponential_update()
    check_protocol_transfer()
    check_stiffness()
    check_springpot_modes()
    check_fractional_maxwell_modes()
    print("all checks passed")


if __name__ == "__main__":
    main()
