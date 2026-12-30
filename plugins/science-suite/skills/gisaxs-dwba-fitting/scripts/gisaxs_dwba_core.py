"""GISAXS core for DWBA work: critical angle, Yoneda angle, Fresnel r and t, penetration depth, a Parratt stack,
detector-pixel/angle/q round trips and Poisson weighting. numpy only, seeded; every printed claim is asserted.
Run: python3 -B gisaxs_dwba_core.py   (under a second).

Conventions. Lengths in Angstrom, angles in rad, SLD in 1/Angstrom^2 (X-ray SLD = r_e * electron density).
k = 2 pi / wl. Index n = 1 - delta + i beta with beta >= 0; delta = wl^2 * sld / (2 pi).
alpha_c is defined by sin^2(alpha_c) = 2 delta (n^2 = 1 - 2 delta + 2 i beta, error O(delta^2)), so
q_c = 2 k sin(alpha_c) = 4 sqrt(pi * sld) exactly. Inside a medium kz = k sqrt(sin^2 alpha - 2 delta + 2 i beta),
Im kz >= 0; z points up and the downward field goes as exp(-i kz z). Fresnel amplitudes are scalar (s) ones;
the p-polarisation correction is O(delta).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Arr = NDArray[np.float64]
R_E = 2.8179403e-5  # classical electron radius, Angstrom
HC = 12.398419843  # keV * Angstrom


def wavelength(energy_kev: float) -> float:
    return HC / energy_kev


def delta_of(sld: float, wl: float) -> float:
    return wl**2 * sld / (2 * np.pi)


def alpha_c(sld: float, wl: float) -> float:
    return float(np.arcsin(np.sqrt(2 * delta_of(sld, wl))))


def q_c(sld: float) -> float:
    return 4 * float(np.sqrt(np.pi * sld))


def kz(alpha: Arr | float, delta: float, beta: float, wl: float) -> Arr:
    v = (2 * np.pi / wl) * np.sqrt(np.sin(alpha) ** 2 - 2 * delta + 2j * beta)
    return np.where(np.imag(v) < 0, -v, v)


def fresnel(alpha: Arr | float, delta: float, beta: float, wl: float) -> tuple[Arr, Arr]:
    """Field amplitudes r, t for vacuum -> medium at glancing angle alpha; t = 1 + r."""
    k0, k1 = (2 * np.pi / wl) * np.sin(alpha), kz(alpha, delta, beta, wl)
    return (k0 - k1) / (k0 + k1), 2 * k0 / (k0 + k1)


def penetration_depth(alpha: Arr | float, delta: float, beta: float, wl: float) -> Arr:
    """1/e depth of the field INTENSITY, 1 / (2 Im kz); needs beta > 0 above alpha_c."""
    return 1 / (2 * np.imag(kz(alpha, delta, beta, wl)))


def yoneda_angle(delta: float, beta: float, wl: float) -> float:
    """alpha_f of the maximum of |t|^2 (a point scatterer at the interface); equals alpha_c at beta = 0."""
    a = np.arcsin(np.sqrt(2 * delta)) * np.linspace(0.8, 1.2, 40001)
    return float(a[np.argmax(np.abs(fresnel(a, delta, beta, wl)[1]) ** 2)])


def parratt_r(alpha: Arr | float, layers: list[tuple[float, float, float, float]], wl: float) -> Arr:
    """Reflection amplitude of a stack. layers = [(delta, beta, thickness, sigma_top), ...] from vacuum (all zero) down
    to the substrate (thickness 0); sigma_top is the rms roughness of the interface above the layer (Nevot-Croce)."""
    kzs = [kz(alpha, d, b, wl) for d, b, _, _ in layers]
    x = np.zeros_like(kzs[0])
    for j in range(len(layers) - 2, -1, -1):
        r = (kzs[j] - kzs[j + 1]) / (kzs[j] + kzs[j + 1]) * np.exp(-2 * kzs[j] * kzs[j + 1] * layers[j + 1][3] ** 2)
        e = x * np.exp(2j * kzs[j + 1] * layers[j + 1][2])
        x = (r + e) / (1 + r * e)
    return x


def island_amplitude(alpha_i: float, alpha_f: Arr, delta: float, beta: float, wl: float, height: float) -> Arr:
    """Four-term DWBA amplitude of a column of height `height` resting on a substrate, in the q_par -> 0 limit.
    F(q_z) = sinc(q_z h / 2) exp(-i q_z h / 2) with F(q) = integral of exp(-i q.r) and z up from the interface;
    terms 1, r_i, r_f, r_i r_f carry q_z = k_zf + k_zi, k_zf - k_zi, k_zi - k_zf, -(k_zf + k_zi) (vacuum k_z = k sin alpha)."""
    k = 2 * np.pi / wl
    ri, rf = fresnel(alpha_i, delta, beta, wl)[0], fresnel(alpha_f, delta, beta, wl)[0]
    ki, kf = k * np.sin(alpha_i), k * np.sin(alpha_f)

    def form(qz: Arr | float) -> Arr:
        return np.sinc(np.asarray(qz) * height / 2 / np.pi) * np.exp(-0.5j * np.asarray(qz) * height)

    return form(kf + ki) + ri * form(kf - ki) + rf * form(ki - kf) + ri * rf * form(-kf - ki)


def angles_to_q(alpha_i: Arr | float, alpha_f: Arr | float, tth_f: Arr | float, wl: float) -> tuple[Arr, Arr, Arr]:
    k = 2 * np.pi / wl
    alpha_i, alpha_f, tth_f = np.asarray(alpha_i), np.asarray(alpha_f), np.asarray(tth_f)
    return (k * (np.cos(tth_f) * np.cos(alpha_f) - np.cos(alpha_i)), k * np.sin(tth_f) * np.cos(alpha_f),
            k * (np.sin(alpha_i) + np.sin(alpha_f)))


def q_to_angles(qy: Arr, qz: Arr, alpha_i: float, wl: float) -> tuple[Arr, Arr]:
    """Inverse from (q_y, q_z, alpha_i); q_x is fixed by |k_f| = k. Valid for |2 theta_f| < pi/2."""
    k = 2 * np.pi / wl
    alpha_f = np.arcsin(qz / k - np.sin(alpha_i))
    return alpha_f, np.arcsin(qy / (k * np.cos(alpha_f)))


def pixel_to_angles(dx: Arr, dz: Arr, dist: float, alpha_i: float) -> tuple[Arr, Arr]:
    """Flat detector normal to the direct beam, origin at the direct beam, dx to +y, dz up, distance dist."""
    rr = np.sqrt(dist**2 + dx**2 + dz**2)
    return (np.arcsin((dz * np.cos(alpha_i) - dist * np.sin(alpha_i)) / rr),
            np.arctan2(dx, dist * np.cos(alpha_i) + dz * np.sin(alpha_i)))


def angles_to_pixel(alpha_f: Arr, tth_f: Arr, dist: float, alpha_i: float) -> tuple[Arr, Arr]:
    nx, ny, nz = np.cos(tth_f) * np.cos(alpha_f), np.sin(tth_f) * np.cos(alpha_f), np.sin(alpha_f)
    s = dist / (np.cos(alpha_i) * nx - np.sin(alpha_i) * nz)
    return s * ny, s * (np.sin(alpha_i) * nx + np.cos(alpha_i) * nz)


def deviance_residuals(n: Arr, mu: Arr) -> Arr:
    """Signed Poisson deviance residuals; their sum of squares is 2 sum[mu - n + n ln(n/mu)] (n ln n = 0 at n = 0)."""
    mu = np.maximum(mu, 1e-12)
    d2 = 2 * (mu - n + np.where(n > 0, n * np.log(np.maximum(n, 1e-12) / mu), 0.0))
    return np.sign(n - mu) * np.sqrt(np.maximum(d2, 0.0))


def main() -> None:
    wl = wavelength(12.0)  # 1.0332 A
    k = 2 * np.pi / wl
    sld = {"PS": 0.340 * R_E, "Si": 0.699 * R_E}  # electron densities 0.340 and 0.699 1/A^3
    ac = {m: alpha_c(s, wl) for m, s in sld.items()}
    print("alpha_c at 12 keV (deg):", {m: round(float(np.degrees(a)), 4) for m, a in ac.items()})
    assert 0.098 < np.degrees(ac["PS"]) < 0.106 and 0.145 < np.degrees(ac["Si"]) < 0.151
    assert np.isclose(2 * k * np.sin(ac["Si"]), q_c(sld["Si"]), rtol=1e-12)
    assert np.isclose(np.sin(alpha_c(sld["Si"], wavelength(6.0))) / np.sin(ac["Si"]), 2.0, rtol=1e-12)  # alpha_c ~ wl

    # Fresnel limits, beta = 0 (delta, wl of PS)
    d = delta_of(sld["PS"], wl)
    a = ac["PS"] * np.array([0.1, 0.5, 0.99])
    r, t = fresnel(a, d, 0.0, wl)
    assert np.allclose(np.abs(r), 1.0, atol=1e-12)  # total reflection below alpha_c
    assert np.isclose(abs(fresnel(ac["PS"], d, 0.0, wl)[1]) ** 2, 4.0, rtol=1e-12)  # |t|^2 = 4 at alpha_c
    a = ac["PS"] * np.array([1.5, 3.0, 10.0, 50.0])
    r, t = fresnel(a, d, 0.0, wl)
    flux = np.abs(r) ** 2 + np.real(kz(a, d, 0.0, wl)) / (k * np.sin(a)) * np.abs(t) ** 2
    assert np.allclose(flux, 1.0, atol=1e-12) and np.allclose(1 + r, t)  # flux conservation, t = 1 + r
    assert abs(abs(t[-1]) ** 2 - 1) < 1e-3  # transmission -> 1 at large alpha
    assert np.isclose(abs(r[-1]) ** 2, (np.sin(ac["PS"]) / (2 * np.sin(a[-1]))) ** 4, rtol=1e-2)  # R -> (alpha_c / 2 alpha)^4
    b = 1e-9  # assumed absorption of a hydrocarbon polymer at 12 keV [verify with tabulated mu]
    rb, _ = fresnel(ac["PS"] * np.linspace(0.05, 5, 400), d, b, wl)
    assert np.all(np.abs(rb) ** 2 < 1.0) and abs(fresnel(0.5 * ac["PS"], d, b, wl)[0]) ** 2 > 0.99
    fa = ac["PS"] * np.array([2, 3, 5, 10])
    rr, tt = fresnel(fa, d, 0.0, wl)
    print("Born test, alpha/alpha_c = 2, 3, 5, 10: |r| =", np.round(np.abs(rr), 4), "R =", [f"{x:.1e}" for x in np.abs(rr) ** 2],
          " |t|^2 =", np.round(np.abs(tt) ** 2, 3), " |t_i t_f|^2 (alpha_i = alpha_f) =", np.round(np.abs(tt) ** 4, 3))
    assert abs(abs(rr[1]) - 0.029) < 5e-4 and abs(abs(tt[1]) ** 2 - 1.06) < 5e-3 and abs(abs(tt[2]) ** 2 - 1.02) < 5e-3
    assert np.all(np.abs(rr) ** 2 < np.array([6e-3, 1e-3, 1.1e-4, 7e-6])) and abs(abs(tt[1]) ** 4 - 1.12) < 0.01 and abs(abs(tt[2]) ** 4 - 1.04) < 0.01

    # Yoneda: maximum of |t|^2 at alpha_c for small beta; four terms of a point scatterer at the interface sum to t_i t_f
    ay = yoneda_angle(d, b, wl)
    assert abs(ay / ac["PS"] - 1) < 5e-3
    ri, ti = fresnel(0.25 * np.pi / 180, d, b, wl)
    rf, tf = fresnel(ay, d, b, wl)
    assert np.isclose(1 + ri + rf + ri * rf, ti * tf) and 3.9 < abs(tf) ** 2 <= 4.0
    # the line above is an algebraic identity of fresnel(); the physical statement is the column limit h -> 0 of island_amplitude
    assert np.allclose(island_amplitude(0.25 * np.pi / 180, np.array([ay]), d, b, wl, 1e-6), ti * tf, rtol=1e-6)
    print("Yoneda alpha_f / alpha_c =", round(ay / ac["PS"], 4), " |t_f|^2 =", round(float(abs(tf) ** 2), 3))

    # islands on a substrate (delta 5e-6, 12 keV, alpha_c = 0.181 deg): the four-term sum has its maximum at alpha_c only for
    # small scatterers; for a 6 nm column it moves below alpha_c (BornAgain 25.1.0 gives the same position, see the reference)
    ds, bs = 5e-6, 1e-8
    acs = np.arcsin(np.sqrt(2 * ds))
    af = acs * np.linspace(0.7, 1.3, 24001)
    pos = {(h, a0): af[np.argmax(np.abs(island_amplitude(np.radians(a0), af, ds, bs, wl, h)) ** 2)] / acs
           for h in (3.0, 60.0, 200.0) for a0 in (0.25, 0.35)}
    print("alpha_f(max)/alpha_c for columns of height 0.3, 6, 20 nm at alpha_i = 0.25 and 0.35 deg:",
          {(h / 10, a0): round(float(v), 3) for (h, a0), v in pos.items()})
    assert abs(pos[3.0, 0.35] - 1) < 1e-2 and 0.85 < pos[60.0, 0.35] < 0.90  # 6 nm: well below alpha_c
    assert pos[200.0, 0.35] > pos[60.0, 0.35] and pos[200.0, 0.35] < 0.99 and pos[200.0, 0.25] > 0.99 > pos[200.0, 0.35]  # not monotonic in h, depends on alpha_i
    assert np.allclose(island_amplitude(np.radians(0.35), af, 0.0, 0.0, wl, 60.0),  # delta = 0: no reflection, Born amplitude
                       np.sinc((k * (np.sin(np.radians(0.35)) + np.sin(af))) * 60.0 / 2 / np.pi) * np.exp(-0.5j * k * (np.sin(np.radians(0.35)) + np.sin(af)) * 60.0))
    t_lo, t_hi = (abs(fresnel(f * ac["PS"], d, 0.0, wl)[1]) ** 2 for f in (0.9, 1.1))
    print("|t|^2 at 0.9 and 1.1 alpha_c:", round(float(t_lo), 2), round(float(t_hi), 2))
    assert 3.2 < t_lo < 3.3 and 1.95 < t_hi < 2.05  # |t_i|^2 changes by a factor 1.6 between 0.9 and 1.1 alpha_c

    # penetration depth (intensity 1/e)
    lam = penetration_depth(ac["PS"] * np.array([1e-3, 0.5, 1.0, 2.0, 5.0, 30.0]), d, b, wl)
    print("penetration depth (nm) at alpha/alpha_c = 0.001, 0.5, 1, 2, 5, 30:", np.round(lam / 10, 1))
    assert np.isclose(lam[0], 1 / q_c(sld["PS"]), rtol=1e-3)  # evanescent limit 1/q_c
    assert np.isclose(lam[2], 1 / (2 * k * np.sqrt(b)), rtol=1e-6) and lam[3] > lam[2]
    assert np.isclose(lam[1], 1 / (q_c(0.340 * R_E) * np.sqrt(1 - 0.5**2)), rtol=2e-3)  # 1/(q_c sqrt(1 - sin^2 a / sin^2 a_c)) below alpha_c
    jump = lam[2] / lam[1]
    lam5 = penetration_depth(ac["PS"] * np.array([0.5, 1.0]), d, 5 * b, wl)
    assert 45 < jump < 53 and 20 < lam5[1] / lam5[0] < 24 and np.isclose(jump / (lam5[1] / lam5[0]), np.sqrt(5), rtol=0.02)  # ~50x at beta = 1e-9, ~beta^(-1/2)
    print("depth jump 0.5 -> 1 alpha_c at beta = 1e-9 and 5e-9:", round(float(jump), 1), round(float(lam5[1] / lam5[0]), 1))
    assert np.isclose(lam[5], np.sin(ac["PS"] * 30) / (4 * np.pi * b / wl), rtol=1e-2)  # sin(alpha) / mu

    # Kiessig fringes: 50 nm film on Si; minima of R q^4 are spaced 2 pi / thickness
    thick = 500.0
    stack = [(0.0, 0.0, 0.0, 0.0), (d, b, thick, 0.0), (delta_of(sld["Si"], wl), 3.6e-8, 0.0, 0.0)]
    qz = np.linspace(0.12, 0.30, 4001)
    ang = np.arcsin(qz / (2 * k))
    y = np.abs(parratt_r(ang, stack, wl)) ** 2 * qz**4
    nmin = int(np.sum((y[1:-1] < y[:-2]) & (y[1:-1] < y[2:])))
    print("Kiessig minima:", nmin, " expected", round((qz[-1] - qz[0]) * thick / (2 * np.pi), 1))
    assert abs(nmin - (qz[-1] - qz[0]) * thick / (2 * np.pi)) <= 1.5
    one = parratt_r(ang, [(0.0, 0.0, 0.0, 0.0), (d, b, 0.0, 0.0)], wl)
    assert np.allclose(one, fresnel(ang, d, b, wl)[0])  # one interface = Fresnel
    rough = parratt_r(ang, [(0.0, 0.0, 0.0, 0.0), (d, b, 0.0, 6.0)], wl)  # sigma = 6 A
    q2 = 2 * k * np.sin(ang)
    sel = ang > 3 * ac["PS"]
    assert np.allclose((np.abs(rough) ** 2 / np.abs(one) ** 2)[sel],
                       np.exp(-q2[sel] * 2 * np.real(kz(ang, d, b, wl))[sel] * 36.0), rtol=1e-3)  # Nevot-Croce: exp(-q_z q_z,t sigma^2)

    # geometry: angles -> q -> angles, pixel -> angles -> pixel, specular and direct-beam checks
    rng = np.random.default_rng(0)
    ai = np.radians(0.2)
    af, tf2 = np.radians(rng.uniform(0.02, 3, 50)), np.radians(rng.uniform(-3, 3, 50))
    qx, qy, qzz = angles_to_q(ai, af, tf2, wl)
    af2, tf3 = q_to_angles(qy, qzz, ai, wl)
    assert np.allclose(af2, af, atol=1e-13) and np.allclose(tf3, tf2, atol=1e-13)
    assert np.allclose(qx, np.sqrt(k**2 * np.cos(af) ** 2 - qy**2) - k * np.cos(ai))  # elastic closure fixes q_x
    assert np.allclose(qx**2 + qy**2 + qzz**2, 2 * k**2 * (1 - np.cos(ai) * np.cos(af) * np.cos(tf2) + np.sin(ai) * np.sin(af)))
    dist = 2.0e3  # mm
    dx, dz = rng.uniform(-100, 100, 50), rng.uniform(-30, 120, 50)
    pa, pt = pixel_to_angles(dx, dz, dist, ai)
    bx, bz = angles_to_pixel(pa, pt, dist, ai)
    assert np.allclose(bx, dx, atol=1e-9) and np.allclose(bz, dz, atol=1e-9)
    a0, t0 = pixel_to_angles(np.array([0.0]), np.array([0.0]), dist, ai)
    assert np.isclose(a0[0], -ai) and abs(t0[0]) < 1e-15  # direct beam: alpha_f = -alpha_i
    bx, bz = angles_to_pixel(np.array([ai]), np.array([0.0]), dist, ai)
    assert np.isclose(bz[0], dist * np.tan(2 * ai)) and abs(bx[0]) < 1e-12  # specular spot at L tan(2 alpha_i)
    assert np.isclose(angles_to_q(ai, ai, 0.0, wl)[2], 2 * k * np.sin(ai))  # q_z of the specular rod
    # refracted q_z of the direct term, scatterers embedded in polystyrene, both angles above alpha_c (angles in radians)
    a_i, a_f = np.radians(0.3), np.radians(0.5)
    dps = delta_of(0.340 * R_E, wl)
    q_vac = angles_to_q(a_i, a_f, 0.0, wl)[2]  # vacuum q_z from the geometry function, independent of kz
    q_ref = float(np.real(kz(a_i, dps, 0.0, wl) + kz(a_f, dps, 0.0, wl)))
    q_formula = k * (np.sqrt(np.sin(a_i) ** 2 - 2 * dps) + np.sqrt(np.sin(a_f) ** 2 - 2 * dps))  # sin^2 alpha_c = 2 delta
    assert np.isclose(q_ref, q_formula, rtol=1e-12) and np.isclose(float(np.real(kz(a_i, 0.0, 0.0, wl) + kz(a_f, 0.0, 0.0, wl))), q_vac, rtol=1e-12)
    assert 0.0817 < q_ref < 0.0819 and 0.0848 < q_vac < 0.0850 and abs(1 - q_ref / q_vac - 0.03648) < 1e-4  # the quoted 3.6% lower
    print("refracted q_z at 0.3/0.5 deg (PS) vs vacuum:", round(q_ref, 5), round(float(q_vac), 5), f"({100 * (q_ref / q_vac - 1):.1f}%)")

    # Poisson weighting: counts N ~ Poisson(mu = 4); 1/N weights and ln N bias low, 1/mu weights and the Poisson fit do not
    n = rng.poisson(4.0, size=(2000, 200)).astype(float)
    w = 1 / np.maximum(n, 1.0)
    neyman = (w * n).sum(1) / w.sum(1)
    with np.errstate(divide="ignore"):
        logmean = np.exp(np.where(n > 0, np.log(np.where(n > 0, n, 1.0)), 0.0).sum(1) / 200)
    assert neyman.mean() < 0.85 * 4.0 and abs(n.mean() - 4.0) < 0.02 and logmean.mean() < 0.9 * 4.0
    mu0 = np.full(200, 4.0)
    n0 = n[0]
    grid = np.linspace(2, 6, 4001)
    best = grid[np.argmin([np.sum(deviance_residuals(n0, g * np.ones(200)) ** 2) for g in grid])]
    direct = 2 * np.sum(mu0 - n0 + np.where(n0 > 0, n0 * np.log(np.where(n0 > 0, n0, 1.0) / mu0), 0.0))
    assert np.isclose(np.sum(deviance_residuals(n0, mu0) ** 2), direct) and abs(best - n0.mean()) < 2e-3  # Poisson ML = sample mean
    assert 0.9 < np.mean(deviance_residuals(n.ravel(), np.full(n.size, 4.0)) ** 2) < 1.2  # about 1 per pixel when the model is right
    print("constant mu = 4, mean fitted mu: 1/N weights", round(float(neyman.mean()), 2), " Poisson (= mean)", round(float(n.mean()), 3),
          " exp<ln max(N,1)>", round(float(logmean.mean()), 2))

    # fit a scale s of a known shape f (mu_i = s f_i, true s = 1): 1/max(N,1) weights against iteratively reweighted 1/mu weights
    f = np.geomspace(0.3, 30.0, 200)
    cnt = rng.poisson(f, size=(2000, 200)).astype(float)
    wn = 1 / np.maximum(cnt, 1.0)
    s_n = (wn * cnt * f).sum(1) / (wn * f * f).sum(1)
    s_irls = np.full(2000, 3.0)  # deliberately poor start
    for _ in range(20):
        wm = 1 / (s_irls[:, None] * f)  # weights 1/mu from the current fit
        s_irls = (wm * cnt * f).sum(1) / (wm * f * f).sum(1)
    grid_s = np.linspace(0.8, 1.2, 4001)
    dev_s = [np.sum(deviance_residuals(cnt[0], g * f) ** 2) for g in grid_s]
    assert abs(grid_s[int(np.argmin(dev_s))] - s_irls[0]) < 2e-4  # the IRLS fixed point is the Poisson maximum likelihood
    assert abs(s_irls.mean() - 1) < 3e-3 and s_n.mean() < 0.9  # unbiased against biased low
    print("scale fit, true 1: 1/N weights", round(float(s_n.mean()), 3), " reweighted 1/mu", round(float(s_irls.mean()), 4))
    print("all checks passed")


if __name__ == "__main__":
    main()
