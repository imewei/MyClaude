"""Rheo-XPCS self-check: advective decorrelation of g2 in simple shear (numpy only, seeded).

Model: point scatterers advected affinely, x += dgamma * y (flow x, gradient y, vorticity z), optional Brownian
steps (diffusivity D), field amplitude a(y) across the gradient direction. SIG_Y is the rms of the INTENSITY
profile |a|^2 (for a Gaussian, a = exp(-y^2 / 4 SIG_Y^2)). y starts on a regular grid, so for D = 0 g1 is
deterministic and only pixel (speckle) noise remains; with Brownian steps the grid jitters and scatterer-sampling
noise adds. M pixels give independent speckles through the random z (and x) phases.
The numerical claims quoted in SKILL.md and references/ are asserted below; banding, static-field beating and
interacting scatterers are derived but not simulated. Run: python3 rheo_xpcs_check.py (about 15 s).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

Arr = NDArray[Any]
SIG_Y, Q0, N_Y, DQMAX = 1.0, 6.0, 300, 0.3  # q0*SIG_Y >> 1; |q| spreads by 0.3 (0.1%) over the pixels
W_TOP = 4.0  # top-hat width; exponential-profile depth is SIG_Y
# tolerances on r(tau) = (g2 - 1)/(g2(0) - 1), set from the seed-to-seed spread of the max deviation over lags:
# D = 0 (deterministic g1) 0.01-0.04; with Brownian steps (scatterer-sampling noise, pixels do not reduce it) 0.01-0.08
TOL_D0, TOL_BR, TOL_OSC = 0.06, 0.10, 0.08
D_REL = 0.02 / Q0**2  # Brownian: D q^2 = 0.02 per frame
SEED = 11


def amp(profile: str, y: Arr) -> Arr:
    """Field amplitude of the illumination at height y across the gradient direction."""
    if profile == "gauss":
        return np.exp(-(y**2) / (4 * SIG_Y**2))
    if profile == "tophat":
        return (np.abs(y) <= W_TOP / 2).astype(float)
    return np.where(y >= 0, np.exp(-y / (2 * SIG_Y)), 0.0)  # "exp": one-sided intensity exp(-y / SIG_Y) (grazing or reflection geometry)


def grid(profile: str, n: int = N_Y) -> Arr:
    """Initial scatterer heights: a regular grid over the support, so g1 is deterministic."""
    lo, hi = {"gauss": (-5.0, 5.0), "tophat": (-W_TOP / 2, W_TOP / 2), "exp": (0.0, 15.0)}[profile]
    return np.linspace(lo * SIG_Y, hi * SIG_Y, n)


def envelope(profile: str, k: Arr) -> Arr:
    """|g1|^2 of the profile at k = q_x * dgamma (the advective part of g2 - 1)."""
    if profile == "gauss":
        return np.exp(-((k * SIG_Y) ** 2))
    if profile == "tophat":
        return np.sinc(k * W_TOP / (2 * np.pi)) ** 2
    return 1.0 / (1.0 + (k * SIG_Y) ** 2)


def simulate(strain: Arr, axis: str, M: int, profile: str = "gauss", D: float = 0.0, seed: int = SEED,
             yc: float = 0.0, sig_x: float | None = None, n_y: int = N_Y, tilt_x: float = 0.0):
    """Intensities I[k, m] at frames k and pixels m; q_m = Q0 * e_axis + dq_m * e_z, dq_m = 2 pi m / Lz.

    yc: beam centre in the gradient direction (flow velocity there is gdot * yc); sig_x: rms of the intensity
    profile along the flow (None = uniform), in a periodic box of whole q-periods; tilt_x: oblique q_x added to q.
    """
    rng = np.random.default_rng(seed)
    y = grid(profile, n_y) + yc
    n = y.size
    Lz, Lx = 2 * np.pi * M / DQMAX, 2 * np.pi * (7 if sig_x else 20) / Q0
    x, z = rng.uniform(0, Lx, n), rng.uniform(0, Lz, n)
    dq = 2 * np.pi * np.arange(1, M + 1) / Lz
    e = np.array([axis == "x", axis == "y", axis == "z"], float)
    qx, qy, qz = Q0 * e[0] + tilt_x + 0 * dq, Q0 * e[1] + 0 * dq, Q0 * e[2] + dq
    I = np.empty((strain.size, M))
    for k in range(strain.size):
        if k:
            ynew = y + np.sqrt(2 * D) * rng.standard_normal(n)
            x = x + (strain[k] - strain[k - 1]) * (y + ynew) / 2 + np.sqrt(2 * D) * rng.standard_normal(n)
            z, y = z + np.sqrt(2 * D) * rng.standard_normal(n), ynew
        a = amp(profile, y - yc)
        if sig_x:
            a = a * np.exp(-(((x + Lx / 2) % Lx - Lx / 2) ** 2) / (4 * sig_x**2))
        E = (a * np.exp(1j * (np.outer(qx, x) + np.outer(qy, y) + np.outer(qz, z)))).sum(1)
        I[k] = np.abs(E) ** 2
    return I, qx, qy, qz


def ratio(I: Arr, lags: Arr, origins: Arr | None = None) -> tuple[Arr, float]:
    """r(l) = (g2(l) - 1)/(g2(0) - 1); g2 uses the per-frame ROI mean (two-time normalisation)."""
    Ib, K = I.mean(1), I.shape[0]

    def g2(lag: int) -> float:
        ks = np.arange(K - lag) if origins is None else origins[origins < K - lag]
        return float(np.mean([np.mean(I[k] * I[k + lag]) / (Ib[k] * Ib[k + lag]) for k in ks]))

    g = np.array([g2(int(lag)) for lag in lags])
    return (g - 1) / (g[0] - 1), float(g[0] - 1)


def check_steady(m: int = 2000) -> None:
    gd, lags = 0.05, np.arange(0, 17, 2)  # dt = 1 frame; q0 sigma_y gd tau = 0.3 tau
    strain = gd * np.arange(40)

    def phase(qx: Arr) -> Arr:  # (lag, pixel) array of q_x * dgamma
        return qx[None, :] * gd * lags[:, None]

    # D = 0, q_x = 0 exactly: frames are identical (an identity check: nothing but q_x can enter the phase)
    for ax in "yz":
        I = simulate(strain, ax, 50)[0]
        assert np.allclose(I, I[0], rtol=1e-9), ax
    # the same blind axes with a small oblique q_x: the decay appears and follows q_x only (not |q|)
    for ax, tilt in (("y", 1.0), ("z", 2.0)):
        I, qx, _, _ = simulate(strain, ax, m, tilt_x=tilt)
        r = ratio(I, lags)[0]
        dev, flat = np.abs(r - envelope("gauss", phase(qx)).mean(1)).max(), np.abs(r - 1).max()
        print(f"oblique q_x = {tilt} on the {ax} axis: max dev from the q_x envelope {dev:.3f}; decay depth {flat:.3f}")
        assert dev < TOL_D0 and flat > 4 * TOL_D0
    I, qx, qy, qz = simulate(strain, "x", m)
    r, beta = ratio(I, lags)
    dev = np.abs(r - envelope("gauss", phase(qx)).mean(1)).max()
    wrong = np.abs(r - np.exp(-(phase(qx) ** 2) / 2).mean(1)).max()  # g1-type envelope used for g2
    print(f"D=0 flow axis: beta={beta:.3f}, max|r - exp(-(q_x gdot sig_y tau)^2)| = {dev:.3f}; g1-form control {wrong:.3f}")
    assert dev < TOL_D0 < wrong / 2 and abs(beta - 1) < 4 * 2 / np.sqrt(m)  # beta sd ~ 2/sqrt(M) for a static frame
    k = phase(qx)[1:]
    sigs = np.linspace(0.5, 1.5, 1001) * SIG_Y  # grid search for the profile width
    sig = sigs[int(np.argmin([np.sum((r[1:] - np.exp(-((s * k) ** 2)).mean(1)) ** 2) for s in sigs]))]
    print(f"fitted sigma_y / true sigma_y = {sig / SIG_Y:.3f}")
    assert abs(sig / SIG_Y - 1) < 0.05
    # D > 0: Brownian factor exp(-2 D q^2 tau) on every axis, envelope on the flow axis only
    for ax in "xyz":
        I, qx, qy, qz = simulate(strain, ax, m, D=D_REL)
        r, beta = ratio(I, lags)
        brown = np.exp(-2 * D_REL * (qx**2 + qy**2 + qz**2)[None, :] * lags[:, None])
        pred = (brown * (envelope("gauss", phase(qx)) if ax == "x" else 1.0)).mean(1)
        dev, dev_b = np.abs(r - pred).max(), np.abs(r - brown.mean(1)).max()
        print(f"D>0 q along {ax}: beta={beta:.3f}, max dev from prediction {dev:.3f}; from Brownian-only {dev_b:.3f}")
        assert dev < TOL_BR and abs(beta - 1) < 0.1
        assert (dev_b > 2 * TOL_BR) == (ax == "x")  # only the flow axis departs from the Brownian curve
    # other profiles across the gradient direction (D = 0): top-hat -> sinc^2, exponential -> Lorentzian
    lags1 = np.arange(0, 17)
    for prof in ("tophat", "exp"):
        I, qx, _, _ = simulate(strain, "x", m, prof)
        r = ratio(I, lags1)[0]
        k1 = qx[None, :] * gd * lags1[:, None]
        dev = np.abs(r - envelope(prof, k1).mean(1)).max()
        print(f"{prof}: max deviation from the predicted envelope {dev:.3f}")
        assert dev < TOL_D0
        if prof == "tophat":  # a Gaussian of the same rms (w / sqrt 12) cannot make the first side lobe near lag 8
            gdev = np.abs(r - np.exp(-((k1 * W_TOP / np.sqrt(12)) ** 2)).mean(1)).max()
            print(f"  side lobe: r(8) = {r[8]:.3f}, r(5) = {r[5]:.3f} (zero predicted); same-rms Gaussian misses by {gdev:.3f}")
            assert r[8] > 0.02 and r[8] - r[5] > 0.01 and gdev > TOL_D0 / 2  # a Gaussian gives r(8) ~ 0.0005


def check_transit(m: int = 600) -> None:
    """Beam centre off the zero-velocity plane: extra q-independent factor exp(-(u_c tau)^2 / (4 sig_x^2))."""
    gd, yc, sx, lags = 0.05, 8.0, 0.4, np.arange(0, 7)  # u_c = gd * yc, transit time 2 sx / u_c = 2 frames
    transit = np.exp(-((gd * yc * lags) ** 2) / (4 * sx**2))
    wrong = np.exp(-((gd * yc * lags) ** 2) / (8 * sx**2))  # the factor-2 error a reviewer would look for
    for ax in "xz":  # flow axis: shear envelope x transit; vorticity axis: transit only
        I, qx, _, _ = simulate(gd * np.arange(30), ax, m, yc=yc, sig_x=sx, n_y=1200)
        r = ratio(I, lags)[0]
        shear = np.exp(-((qx[None, :] * gd * lags[:, None] * SIG_Y) ** 2)).mean(1)
        dev, dev0, devw = (np.abs(r - shear * f).max() for f in (transit, 1.0, wrong))
        print(f"transit, q along {ax} (y_c = {yc}, sig_x = {sx}): max dev with the factor {dev:.3f}, without {dev0:.3f}, "
              f"with 8 sig_x^2 instead of 4 {devw:.3f}")
        assert dev < TOL_D0 < dev0 / 2 and devw > 2 * TOL_D0


def check_oscillatory(m: int = 2000) -> None:
    P, ncyc, g0 = 16, 5, 0.5 / (Q0 * SIG_Y)  # frames per cycle; q_x sig_y gamma0 = 0.5
    strain = g0 * np.sin(2 * np.pi * np.arange(P * ncyc + 1) / P)
    I, qx, qy, qz = simulate(strain, "x", m, D=D_REL)
    q2 = qx**2 + qy**2 + qz**2
    for k0, lag, label in [(4, 8, "strain max -> min"), (4, 16, "same phase, one cycle"), (0, 8, "same strain, other phase")]:
        r = ratio(I, np.array([0, lag]), np.arange(k0, strain.size, P))[0][1]
        dg = strain[k0 + lag] - strain[k0]
        pred = (np.exp(-((qx * dg) ** 2)) * np.exp(-2 * D_REL * q2 * lag)).mean()
        brown = np.exp(-2 * D_REL * q2 * lag).mean()
        print(f"oscillatory {label}: dgamma={dg:+.3f}, r={r:.3f}, predicted {pred:.3f}, Brownian-only {brown:.3f}")
        assert abs(r - pred) < TOL_OSC
        assert (abs(r - brown) > 2 * TOL_OSC) == (abs(dg) > 1e-12)


def check_sheared_brownian() -> None:
    """Monte Carlo of g1 for Brownian scatterers in a given strain history (frames at s = 0 and tau)."""
    rng = np.random.default_rng(5)
    P, n, D, tau = 20000, 200, 0.1, 1.0
    ds = tau / n
    s = np.linspace(0, tau, n + 1)

    def g1(gamma: Arr, q: tuple[float, float, float]) -> tuple[float, float, float]:
        By = np.concatenate([np.zeros((P, 1)), np.cumsum(np.sqrt(2 * D * ds) * rng.standard_normal((P, n)), 1)], 1)
        Bx, Bz = (np.sqrt(2 * D * tau) * rng.standard_normal(P) for _ in range(2))
        dx = Bx + (np.diff(gamma) * (By[:, 1:] + By[:, :-1]) / 2).sum(1)  # y0 = 0: its phase is deterministic
        mc = np.cos(q[0] * dx + q[1] * By[:, -1] + q[2] * Bz).mean()
        f = (q[1] + q[0] * (gamma[-1] - gamma)) ** 2
        integ = float(((f[1:] + f[:-1]) / 2 * np.diff(s)).sum())  # int_0^tau (q_y + q_x [gamma(tau) - gamma(s)])^2 ds
        exact = np.exp(-D * ((q[0] ** 2 + q[2] ** 2) * tau + integ))
        return mc, float(exact), float(np.exp(-D * sum(c * c for c in q) * tau))

    cases = {"steady shear, q_x q_y != 0": (1.0 * s, (1.5, 0.8, 0.0)),
             "oscillatory, one full cycle (gamma0 = 1)": (np.cos(2 * np.pi * s), (1.5, 0.0, 0.0))}
    for name, (gam, q) in cases.items():
        mc, exact, naive = g1(gam, q)
        print(f"sheared Brownian g1, {name}: MC {mc:.3f}, exact exponent {exact:.3f}, exp(-D q^2 tau) {naive:.3f}")
        assert abs(mc - exact) < 0.02 and abs(mc - naive) > 0.1


def check_exposure() -> None:
    """Frame-average contrast beta_T/beta for |g1|^2 = exp(-(s/ts)^2), closed form against a simulated Gaussian field."""
    n, dt, ts = 2**21, 0.01, 1.0
    rng = np.random.default_rng(SEED)
    w = 2 * np.pi * np.fft.fftfreq(n, dt)
    xi = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    E = np.fft.ifft(np.fft.fft(xi) * np.exp(-((w * ts) ** 2) / 4))  # g1(s) = exp(-s^2 / (2 ts^2))
    I = np.abs(E) ** 2
    beta = I.var() / I.mean() ** 2
    for x in (1.0, 2.0):
        m = round(x * ts / dt)
        Ibar = I[: n // m * m].reshape(-1, m).mean(1)
        mc = Ibar.var() / Ibar.mean() ** 2 / beta
        closed = np.sqrt(np.pi) * math.erf(x) / x - (1 - np.exp(-(x**2))) / x**2
        debye = 2 * (np.exp(-x) - 1 + x) / x**2  # the exponential-g1 form, as a wrong-form control
        print(f"exposure T/ts = {x}: simulated {mc:.3f}, closed form {closed:.3f}, exponential-g1 form {debye:.3f}")
        assert abs(mc - closed) < 0.03 < abs(mc - debye)


if __name__ == "__main__":
    check_steady()
    check_transit()
    check_oscillatory()
    check_sheared_brownian()
    check_exposure()
    print("all rheo-XPCS checks passed")
