# /// script
# requires-python = ">=3.11"
# dependencies = ["jax>=0.7", "numpy>=1.26", "scipy>=1.11"]
# ///
"""Group comparisons on independent units: contrasts, permutation, bootstrap, equivalence, sample size.

JAX (float64) does the resampling and simulation; SciPy supplies the t and F distributions, which JAX lacks.

    uv run stats_jax.py compare data.csv --value modulus --group treatment --unit specimen
    uv run stats_jax.py power --effect 0.15 --sd-unit 0.10 --sd-reading 0.05 --readings 5

The tests take one value per independent unit (specimen, animal, batch), not per reading: average the readings of
a unit first, as `compare` does. Import the functions for anything the two commands do not cover.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike
from scipy import special, stats

jax.config.update("jax_enable_x64", True)

MAX_EXACT = 50_000  # enumerate every relabelling up to this many, sample above it
BATCH = 10_000  # resamples held in memory at once
SMALL_N = 20  # a 95 % BCa interval for a normal mean covers 80 % with 4 units, 90 % with 10, 93 % with 20
MISSING = {"", "na", "n/a", "nan", "null", "none"}
ROUNDING = 1e-12  # an SD below this share of the values is rounding error: three readings of 0.1 do not give exactly 0


def _arrays(groups: Sequence, smallest: int = 2) -> list[np.ndarray]:
    out = [np.asarray(g, dtype=np.float64) for g in groups]
    for i, g in enumerate(out):
        if g.ndim != 1 or not np.isfinite(g).all():
            raise ValueError(f"group {i}: need a 1-D array of finite values")
        if len(g) < smallest:
            raise ValueError(f"group {i}: {len(g)} unit(s), need at least {smallest} to estimate the scatter")
    return out


def _sd(x: np.ndarray) -> float:
    size = float(np.abs(x).max())  # scaled first: the square of an extreme number would overflow or vanish
    return size * float((x / size).std(ddof=1)) if size > 0 else 0.0


def _constant(x: np.ndarray, scale: float | None = None) -> bool:
    return not _sd(x) > ROUNDING * (np.abs(x).max() if scale is None else scale)


def _centred(x: np.ndarray) -> tuple[np.ndarray, float]:
    """(x - mean) / size and the size. The origin goes first: labels may be timestamps that differ in the last digits."""
    moved = x - x[0]
    size = float(np.abs(moved).max())
    if not 0 < size < math.inf:
        raise ValueError(f"x must be finite and differ between groups, not {x.tolist()}")
    return moved / size - (moved / size).mean(), size


def _inside_0_1(**options: float) -> None:
    for name, v in options.items():
        if not 0 < v < 1:
            raise ValueError(f"{name} must lie between 0 and 1, not {v}")


def _some_draws(n: int) -> None:
    if not isinstance(n, int | np.integer) or n < 1:
        raise ValueError(f"need a whole number of simulated draws, at least 1, not {n}")


def contrast(groups: Sequence, weights: ArrayLike, *, paired: bool = False,
             level: float = 0.95, margin: float | None = None) -> dict:
    """Estimate sum(w_i * mean_i) with a t interval. Variances may differ (Welch-Satterthwaite).

    weights [-1, 1] give mean_2 - mean_1 (Welch's t-test); centred x values give a trend.
    paired: position k of every group is the same unit, so the contrast is taken inside each unit.
    margin: also test equivalence, i.e. that the contrast lies inside (-margin, margin) (two one-sided tests).
    """
    _inside_0_1(level=level)
    g, w = _arrays(groups), np.asarray(weights, dtype=np.float64)
    if len(w) != len(g) or not np.any(w) or not np.isfinite(w).all():
        raise ValueError("need one finite weight per group, not all zero")
    if paired:
        if len({len(x) for x in g}) != 1:
            raise ValueError("a paired contrast needs every unit in every group; use a mixed model for gaps")
        within = w @ np.stack(g)
        constant = _constant(within, max(abs(wi) * np.abs(x).max() for wi, x in zip(w, g, strict=True)))
        est, se, df = within.mean(), _sd(within) / math.sqrt(len(within)), float(len(within) - 1)
    else:
        constant = all(_constant(x) for wi, x in zip(w, g, strict=True) if wi)
        part = [abs(wi) * _sd(x) / math.sqrt(len(x)) for wi, x in zip(w, g, strict=True)]
        est, se = float(w @ [x.mean() for x in g]), math.hypot(*part)
        df = 1 / sum((p / se) ** 4 / (len(x) - 1) for p, x in zip(part, g, strict=True)) if not constant else math.nan
    if constant:
        raise ValueError("no scatter between units: a t interval is undefined")
    half = stats.t.ppf(0.5 + level / 2, df) * se
    out = {"estimate": float(est), "se": se, "df": float(df), "t": float(est / se),
           "p": float(2 * stats.t.sf(abs(est / se), df)), "low": float(est - half), "high": float(est + half)}
    if not all(map(math.isfinite, out.values())):
        raise ValueError("the numbers overflow float64: use a larger unit")
    if margin is not None:
        if not 0 < margin < math.inf:
            raise ValueError("margin must be positive and finite")
        out["p_equivalence"] = float(max(stats.t.sf((est + margin) / se, df), stats.t.sf((margin - est) / se, df)))
    return out


def welch_anova(groups: Sequence) -> dict:
    """Are all means equal? Welch's F, which does not assume equal variances."""
    g = _arrays(groups)
    k = len(g)
    if k < 2 or any(map(_constant, g)):
        raise ValueError("need at least two groups, each with scatter between units")
    unit = max(map(_sd, g))
    n, m, v = (np.array([f(x / unit) for x in g]) for f in (len, np.mean, lambda x: x.var(ddof=1)))
    w = n / v
    grand = (w @ m) / w.sum()
    lam = float((((1 - w / w.sum()) ** 2) / (n - 1)).sum())
    f = float((w @ (m - grand) ** 2) / (k - 1) / (1 + 2 * (k - 2) * lam / (k**2 - 1)))
    df2 = (k**2 - 1) / (3 * lam)
    return {"F": f, "df1": k - 1, "df2": df2, "p": float(stats.f.sf(f, k - 1, df2))}


def straight_line(groups: Sequence, x: ArrayLike, *, sims: int = 20_000, seed: int = 0) -> float:
    """p-value for "the group means lie on a straight line in x", with unequal variances.

    The statistic is the weighted residual sum; its distribution is simulated, because a chi-squared
    reference rejects far too often with few units per group.
    """
    _some_draws(sims)
    g, at = _arrays(groups), np.asarray(x, dtype=np.float64)
    if not np.isfinite(at).all():
        raise ValueError(f"x must be finite, not {at.tolist()}")
    if len(g) != len(at) or len(np.unique(at)) < 3:
        raise ValueError("need at least three different x values, one per group")
    size = np.array([len(u) for u in g], dtype=np.float64)
    if any(map(_constant, g)):
        raise ValueError("no scatter between units: the fit of a line cannot be judged")
    unit = max(map(_sd, g))  # the statistic has no unit, so this only keeps the numbers near 1
    means, var = jnp.array([u.mean() / unit for u in g]), jnp.array([(u / unit).var(ddof=1) for u in g])
    design = jnp.stack([jnp.ones(len(at)), jnp.asarray(_centred(at)[0])], axis=1)

    def misfit(m: jax.Array, v: jax.Array) -> jax.Array:
        w = size / v
        line = design @ jnp.linalg.solve(design.T @ (w[:, None] * design), design.T @ (w * m))
        return (w * (m - line) ** 2).sum()

    k_mean, k_var = jax.random.split(jax.random.key(seed))
    m = jnp.sqrt(var / size) * jax.random.normal(k_mean, (sims, len(g)))  # the statistic ignores the line itself
    v = var * jax.random.gamma(k_var, jnp.asarray(size - 1) / 2, (sims, len(g))) * 2 / (size - 1)
    simulated, observed = np.asarray(jax.vmap(misfit)(m, v)), float(misfit(means, var))
    if not (math.isfinite(observed) and np.isfinite(simulated).all()):
        raise ValueError("the line could not be fitted in every simulation: the scatter differs too much between groups")
    return float(((simulated >= observed).sum() + 1) / (sims + 1))


def hedges_g(a: ArrayLike, b: ArrayLike) -> float:
    """Standardized difference mean(b) - mean(a), pooled SD, corrected for small samples."""
    x, y = _arrays((a, b))
    df = len(x) + len(y) - 2
    sd = math.hypot(*(math.sqrt(len(u) - 1) * _sd(u) for u in (x, y))) / math.sqrt(df)
    if _constant(x) and _constant(y):
        raise ValueError("no scatter between units: a standardized difference is undefined")
    correction = math.exp(special.gammaln(df / 2) - special.gammaln((df - 1) / 2)) / math.sqrt(df / 2)
    return float(((y / sd).mean() - (x / sd).mean()) * correction)


@jax.jit
def _welch_t(pool: jax.Array, in_b: jax.Array) -> jax.Array:
    """|Welch t| for each row of a boolean relabelling; infinite when the groups differ without any scatter."""
    def one(mask: jax.Array) -> jax.Array:
        wb, wa = mask.astype(pool.dtype), (~mask).astype(pool.dtype)
        nb, na = wb.sum(), wa.sum()
        mb, ma = (wb @ pool) / nb, (wa @ pool) / na
        var = (wb @ (pool - mb) ** 2) / (nb - 1) / nb + (wa @ (pool - ma) ** 2) / (na - 1) / na
        gap = jnp.abs(mb - ma)
        tiny = ROUNDING * (jnp.abs(pool).max() + 1e-300)
        return jnp.where(gap <= tiny, 0.0, jnp.where(var <= tiny**2, jnp.inf, gap / jnp.sqrt(jnp.maximum(var, tiny**2))))
    return jax.vmap(one)(in_b)


def permutation_test(a: ArrayLike, b: ArrayLike, *, resamples: int = 100_000, seed: int = 0) -> dict:
    """Two-sided permutation test on Welch's t, exact when there are few enough relabellings.

    Above that, `resamples` is rounded up to a multiple of 10 000; `relabellings` tells how many were drawn.
    `smallest_p` is the lowest p-value this design can reach: with 3 units per group it is 0.1.
    """
    _some_draws(resamples)
    first, second = _arrays((a, b))
    values, na, nb = np.concatenate([first, second]), len(first), len(second)
    values = np.ldexp(values, -int(np.frexp(np.abs(values).max())[1]))  # exact; keeps the next lines from overflowing
    values = values - values.mean()  # neither a common shift nor a common factor changes t; both keep rounding small
    values = values / (np.abs(values).max() or 1.0)
    pool, n = jnp.asarray(values), na + nb
    observed = float(_welch_t(pool, jnp.arange(n)[None] >= na)[0])
    cut = observed * (1 - 1e-9) if math.isfinite(observed) else observed
    total = math.comb(n, nb)
    if total <= MAX_EXACT:
        masks = np.zeros((total, n), dtype=bool)
        picks = np.array(list(itertools.combinations(range(n), nb)))
        masks[np.arange(total)[:, None], picks] = True
        hits = int((np.asarray(_welch_t(pool, jnp.asarray(masks))) >= cut).sum())
        # relabelling a<->b gives the same |t| only for equal sizes, so 2/total needs a balanced design
        return {"p": hits / total, "exact": True, "relabellings": total,
                "smallest_p": (2 if na == nb else 1) / total}
    hits, key = 0, jax.random.key(seed)
    batches = math.ceil(resamples / BATCH)
    base = jnp.broadcast_to(jnp.arange(n) >= na, (BATCH, n))
    for k in jax.random.split(key, batches):
        hits += int((_welch_t(pool, jax.random.permutation(k, base, axis=1, independent=True)) >= cut).sum())
    drawn = batches * BATCH
    return {"p": (hits + 1) / (drawn + 1), "exact": False, "relabellings": drawn, "smallest_p": 1 / (drawn + 1)}


def bootstrap_ci(statistic: Callable, groups: Sequence, *, level: float = 0.95,
                 resamples: int = 10_000, seed: int = 0) -> dict:
    """BCa bootstrap interval for statistic(*groups), resampling units inside each group.

    `statistic` must be written in jax.numpy, e.g. lambda a, b: jnp.mean(b) / jnp.mean(a).
    """
    _inside_0_1(level=level)
    _some_draws(resamples)
    g = [jnp.asarray(x) for x in _arrays(groups)]

    def draw(key: jax.Array) -> jax.Array:
        keys = jax.random.split(key, len(g))
        return statistic(*(x[jax.random.randint(k, x.shape, 0, x.shape[0])] for k, x in zip(keys, g, strict=True)))

    run = jax.jit(jax.vmap(draw))
    keys = jax.random.split(jax.random.key(seed), resamples)
    boot = np.concatenate([np.asarray(run(keys[i:i + BATCH])) for i in range(0, resamples, BATCH)])
    est = float(statistic(*g))
    if boot.ndim != 1 or not np.isfinite(boot).all() or boot.std() == 0:
        raise ValueError("the statistic must be one finite number that varies between resamples")
    num = den = 0.0
    for i, x in enumerate(g):  # acceleration from leaving out one unit at a time
        n = x.shape[0]
        left = np.array([float(statistic(*(jnp.delete(y, j) if i == h else y for h, y in enumerate(g))))
                         for j in range(n)])
        if not np.isfinite(left).all():
            raise ValueError(f"the statistic is undefined when a unit of group {i} is left out: too few units for BCa")
        u = (n - 1) * (left.mean() - left)
        num, den = num + (u**3).sum() / n**3, den + (u**2).sum() / n**2
    if not den > 0:
        raise ValueError("no single unit changes the statistic (a tied median?): the BCa interval is undefined")
    accel = num / (6 * den**1.5)
    share = ((boot < est).mean() + (boot <= est).mean()) / 2
    if not 0 < share < 1:
        raise ValueError("the estimate lies outside its own bootstrap distribution")
    z0, z = special.ndtri(share), special.ndtri(0.5 + level / 2)
    ends = [special.ndtr(z0 + (z0 + s * z) / (1 - accel * (z0 + s * z))) for s in (-1, 1)]
    low, high = np.quantile(boot, ends)
    out: dict = {"estimate": est, "low": float(low), "high": float(high)}
    if min(x.shape[0] for x in g) < SMALL_N:
        out["warning"] = f"fewer than {SMALL_N} units in a group: this interval is too short; prefer a t interval"
    return out


def adjust(p: ArrayLike, method: str = "holm") -> list[float]:
    """Adjusted p-values: 'holm' limits any false positive in the family, 'bh' the false discovery rate."""
    q = np.asarray(p, dtype=np.float64)
    if q.ndim != 1 or not ((q >= 0) & (q <= 1)).all():
        raise ValueError("p-values must lie in [0, 1]")
    if method == "bh":
        return stats.false_discovery_control(q).tolist() if len(q) else []
    if method != "holm":
        raise ValueError("method must be 'holm' or 'bh'")
    order, out = np.argsort(q), np.empty_like(q)
    out[order] = np.minimum(1, np.maximum.accumulate(q[order] * np.arange(len(q), 0, -1)))
    return out.tolist()


def variance_parts(readings: Sequence[Sequence[Sequence[float]]]) -> dict:
    """Scatter between units and between readings of one unit, from readings[group][unit]."""
    units = [_arrays(group, smallest=1) for group in readings]
    scale = max(float(np.abs(u).max()) for group in units for u in group) or 1.0
    units = [[u / scale for u in group] for group in units]
    sizes = [np.array([len(u) for u in group]) for group in units]
    total, n_units = sum(s.sum() for s in sizes), sum(len(s) for s in sizes)
    df_between, df_within = n_units - len(units), total - n_units
    if df_between < 1 or df_within < 1:
        raise ValueError("need repeated readings and more than one unit in a group")
    within = sum(((u - u.mean()) ** 2).sum() for group in units for u in group) / df_within
    between = sum(len(u) * (u.mean() - np.concatenate(group).mean()) ** 2 for group in units for u in group) / df_between
    per_unit = (total - sum((s**2).sum() / s.sum() for s in sizes)) / df_between
    var_unit = max(0.0, (between - within) / per_unit)  # a negative estimate means "not distinguishable from 0"
    return {"sd_unit": scale * math.sqrt(var_unit), "sd_reading": scale * math.sqrt(within),
            "icc": float(var_unit / (var_unit + within)) if var_unit + within > 0 else math.nan}


def power(effect: float, units: Sequence[int], sd_unit: float | Sequence[float], *, sd_reading: float = 0.0,
          readings: int = 1, alpha: float = 0.05, sims: int = 100_000, seed: int = 0) -> np.ndarray:
    """Simulated power of Welch's t-test for each number of units per group (normal scatter, unpaired).

    sd_unit may be one value or one per group. The Monte Carlo standard error is at most 0.5 / sqrt(sims).
    """
    _inside_0_1(alpha=alpha)
    _some_draws(sims)
    between, n = np.broadcast_to(np.asarray(sd_unit, dtype=np.float64), (2,)), np.asarray(units, dtype=np.float64)
    if not math.isfinite(effect):
        raise ValueError(f"the effect must be a finite number, not {effect}")
    if readings < 1 or not (np.isfinite(n) & (n >= 2) & (n == np.floor(n))).all():
        raise ValueError("need at least 1 reading per unit and a whole number of units per group, at least 2")
    sd = np.hypot(between, sd_reading / math.sqrt(readings))
    if not ((between >= 0).all() and sd_reading >= 0 and (sd > 0).all() and np.isfinite(sd).all()):
        raise ValueError("the scatter must be positive and finite")
    effect, sd = effect / sd.max(), sd / sd.max()  # power has no unit; squares of extreme numbers would overflow

    @jax.jit
    def one(size: jax.Array) -> tuple[jax.Array, jax.Array]:
        k_mean, k_var = jax.random.split(jax.random.key(seed))
        gap = effect + jnp.hypot(sd[0], sd[1]) / jnp.sqrt(size) * jax.random.normal(k_mean, (sims,))
        # group variances: s^2 ~ sd^2 * chi2(n - 1) / (n - 1)
        part = jnp.asarray(sd) ** 2 * jax.random.gamma(k_var, (size - 1) / 2, (sims, 2)) * 2 / (size - 1) / size
        var = part.sum(1)
        return jnp.abs(gap) / jnp.sqrt(var), var**2 / ((part**2).sum(1) / (size - 1))

    out = []
    for size in n:
        t, df = (np.asarray(x) for x in one(jnp.float64(size)))
        p = 2 * special.stdtr(df, -t)
        if np.isnan(p).any():
            raise ValueError("some simulated experiments gave no p-value: check the effect and the scatter")
        out.append(float((p < alpha).mean()))
    return np.array(out)


def paired_power(effect: float, n: int, sd_difference: float, *, alpha: float = 0.05) -> float:
    """Power of the two-sided paired t-test with n units; the differences within a unit must be independent and normal."""
    _inside_0_1(alpha=alpha)
    if not (math.isfinite(effect) and 0 < sd_difference < math.inf and n >= 2 and n == int(n)):
        raise ValueError("need a finite effect, a positive finite SD of the differences and at least 2 whole units")
    cut, shift = stats.t.isf(alpha / 2, n - 1), abs(effect) / sd_difference * math.sqrt(n)
    out = float(stats.nct.sf(cut, n - 1, shift) + stats.nct.sf(cut, n - 1, -shift))  # nct.cdf(-cut, ...) can give nan
    if not 0 <= out <= 1 + 1e-9:
        raise ValueError("the effect is too large against the scatter for this formula")
    return min(out, 1.0)


def units_needed(effect: float, sd_unit: float | Sequence[float], *, target: float = 0.8,
                 largest: int = 10_000, **kwargs) -> dict:
    """Smallest number of units per group whose simulated power reaches the target."""
    _inside_0_1(target=target)
    low, high = 1, 2
    while power(effect, [high], sd_unit, **kwargs)[0] < target:
        if high >= largest:
            raise ValueError(f"more than {largest} units per group needed; check the effect and the scatter")
        low, high = high, min(2 * high, largest)
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (low, mid) if power(effect, [mid], sd_unit, **kwargs)[0] >= target else (mid, high)
    return {"units_per_group": high, "power": float(power(effect, [high], sd_unit, **kwargs)[0])}


def readings_by_unit(values: Sequence[float], group: Sequence[str], unit: Sequence[str], *, design: str | None = None) -> dict:
    """{group: {unit: [readings]}}, in order of appearance. Refuses an ambiguous unit label.

    design: 'nested' when a repeated label is a different unit in each group, 'paired' when it is the same one.
    """
    if design not in (None, "paired", "nested"):
        raise ValueError(f"design must be 'paired', 'nested' or None, not {design!r}")
    out: dict[str, dict[str, list[float]]] = {}
    for v, g, u in zip(values, group, unit, strict=True):
        out.setdefault(g, {}).setdefault(u, []).append(float(v))
    seen: dict[str, str] = {}
    for g, units in out.items():
        for u in units:
            if u in seen and design is None:
                raise ValueError(f"unit {u!r} appears in groups {seen[u]!r} and {g!r}: pass --paired if it is the same "
                                 "unit measured under both, --nested if the label was reused for different units")
            seen[u] = g
    return out


def compare(rows: list[dict], *, value: str, group: str, unit: str | None, design: str | None = None, log: bool = False,
            reference: str | None = None, trend: str | None = None, margin: float | None = None, level: float = 0.95) -> dict:
    """Everything the `compare` command prints."""
    notes: list[str] = []
    dropped: dict[str, int] = {}
    kept: list[tuple[float, str, str]] = []
    for i, row in enumerate(rows):
        if any(cell.strip() for cell in row.get(None, [])):  # csv.DictReader puts surplus cells under None
            raise ValueError(f"data row {i + 1} has more cells than the header: a decimal comma or an unquoted comma?")
        try:
            v = float(row[value])
        except ValueError:
            if row[value].strip().lower() not in MISSING:
                raise ValueError(f"data row {i + 1}: {value}={row[value]!r} is not a number") from None
            v = math.nan
        if math.isfinite(v) and row[group].strip() and (unit is None or row[unit].strip().lower() not in MISSING):
            kept.append((v, row[group].strip(), row[unit].strip() if unit else str(i)))
        else:
            dropped[row[group].strip() or "(no group)"] = dropped.get(row[group].strip() or "(no group)", 0) + 1
    if dropped:
        notes.append(f"rows dropped for a missing or non-finite entry, by group: {dropped}. Say why they are missing")
    if not kept:
        raise ValueError(f"no usable rows: {sum(dropped.values())} dropped for a missing or non-finite entry")
    if log and any(v <= 0 for v, _, _ in kept):
        raise ValueError("--log needs positive values")
    readings = readings_by_unit([math.log(v) if log else v for v, _, _ in kept], *zip(*[(g, u) for _, g, u in kept], strict=True),
                          design=design)
    names = list(readings)
    if odd := [g for g in names if g in {"NA", "N/A", "nan", "NaN", "null"}]:
        notes.append(f"the group labels {odd} look like missing values but count as a group: check them")
    if len(names) < 2:
        raise ValueError(f"need at least two groups in {group!r}, found {names}")
    if unit is None:
        notes.append("no --unit given: every row counts as an independent unit. Wrong if a specimen was read more than once")
    paired = design == "paired"
    if paired:
        shared = [u for u in readings[names[0]] if all(u in readings[g] for g in names)]
        lost = sum(len(set(readings[g]) - set(shared)) for g in names)
        if lost:
            raise ValueError("some units are missing in some groups: a paired contrast would drop them; use a mixed model")
        means = [[float(np.mean(readings[g][u])) for u in shared] for g in names]
    else:
        means = [[float(np.mean(r)) for r in readings[g].values()] for g in names]
    data = _arrays(means)
    out: dict = {"scale": "natural log; estimates are also given as ratios" if log else "as measured", "level": level, "groups": {
        g: {"units": len(x), "readings": sum(map(len, readings[g].values())),
            "mean": float(np.exp(x.mean()) if log else x.mean()), "sd_between_unit_means": _sd(x)}
        for g, x in zip(names, data, strict=True)}}
    if log:
        notes.append("group means are geometric means; SDs are on the natural-log scale (0.1 is about 10%)")
    if any(len(r) > 1 for units in readings.values() for r in units.values()):
        out["variance_parts"] = variance_parts([list(readings[g].values()) for g in names])
    flat = [] if paired else [g for g, x in zip(names, data, strict=True) if _constant(x)]
    if flat:
        notes.append(f"no scatter between units in {flat}: look for rounding, a saturated detector or copied values. The"
                     " overall test and the line check are left out")
    elif len(names) > 2 and not paired:
        out["any_difference"] = welch_anova(data)
    if paired:
        notes.append("paired design: Hedges' g, the permutation p, the overall test and the line check are not computed")

    def finish(result: dict) -> dict:
        if log:
            try:
                result["ratio"] = {k: math.exp(result[k]) for k in ("estimate", "low", "high")}
            except OverflowError:
                result["ratio"] = {}
            if not all(result["ratio"].values()) or not result["ratio"]:
                raise ValueError("the ratio or its interval is too large or too small for a number: its logarithm is "
                                 f"{result['estimate']:.4g} ({result['low']:.4g} to {result['high']:.4g})")
        return result

    if reference is not None and reference not in names:
        raise ValueError(f"reference {reference!r} is not one of {names}")
    pairs = [(names.index(reference), j) for j in range(len(names)) if names[j] != reference] if reference else list(
        itertools.combinations(range(len(names)), 2))
    rows_out = []
    for i, j in pairs:
        label = f"{names[j]} {'/' if log else '-'} {names[i]}"
        try:
            r = {"contrast": label, **finish(contrast([data[i], data[j]], [-1, 1], paired=paired, level=level, margin=margin))}
        except ValueError as err:
            raise ValueError(f"{label}: {err}") from None
        if len(pairs) > 1:
            wide = finish(contrast([data[i], data[j]], [-1, 1], paired=paired, level=1 - (1 - level) / len(pairs)))
            r["simultaneous"] = {k: wide.get("ratio", wide)[k] for k in ("low", "high")}
        if not paired:
            r |= {"hedges_g": hedges_g(data[i], data[j]), "permutation": permutation_test(data[i], data[j])}
        rows_out.append(r)
    for key in ("p", "p_equivalence"):
        if len(pairs) > 1 and key in rows_out[0]:
            for r, q in zip(rows_out, adjust([r[key] for r in rows_out]), strict=True):
                r[f"{key}_holm"] = q
    out["comparisons"] = rows_out
    if len(pairs) > 1:
        notes.append(f"low and high cover one comparison each at {100 * level:g}%; 'simultaneous' covers all {len(pairs)} at once"
                     " (Bonferroni" + (", as ratios)" if log else ")") + ". Say which one you report")
    if trend:
        try:
            x = np.array([float(g) for g in names])
        except ValueError:
            raise ValueError(f"--trend needs numeric group labels, found {names}") from None
        if len(set(x.tolist())) < len(x):
            raise ValueError(f"some group labels are the same number written differently: {names}. Use one spelling")
        if trend == "log":
            if (x <= 0).any():
                raise ValueError("--trend log needs positive group labels")
            x = np.log(x)
        w, size = _centred(x)
        w = w / (w**2).sum() / size
        meaning = {(True, "log"): "power-law exponent", (True, "linear"): f"change of ln({value}) per unit of {group}",
                   (False, "log"): f"change per e-fold of {group}", (False, "linear"): f"change per unit of {group}"}
        out["trend"] = {"slope": meaning[log, trend], **contrast(data, w, paired=paired, level=level)}
        notes.append("the trend is a straight-line slope through the group means: plot it, a curve can hide in it")
        if len(names) > 2 and not paired and not flat:
            out["trend"]["p_straight_line"] = straight_line(data, x)
            notes.append("a small p_straight_line means the trend is curved; a large one does not prove a line")
    if (few := min(map(len, data))) < 5:
        notes.append(f"only {few} units in the smallest group: assumption checks cannot detect problems at this size")
    return out | {"notes": notes}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("compare", help="compare groups in a CSV file with one row per reading")
    c.add_argument("csv")
    c.add_argument("--value", required=True)
    c.add_argument("--group", required=True)
    c.add_argument("--unit", help="column naming the independent unit; its readings are averaged first")
    kind = c.add_mutually_exclusive_group()
    kind.add_argument("--paired", dest="design", action="store_const", const="paired")
    kind.add_argument("--nested", dest="design", action="store_const", const="nested")
    c.add_argument("--log", action="store_true", help="compare ratios (moduli, relaxation times, viscosities)")
    c.add_argument("--reference", help="compare every group with this one instead of all pairs")
    c.add_argument("--trend", choices=["linear", "log"], help="slope against numeric group labels")
    c.add_argument("--margin", type=float, help="equivalence margin, in the units of the contrast (ln units with --log)")
    c.add_argument("--level", type=float, default=0.95)
    p = sub.add_parser("power", help="units per group for a two-group comparison")
    p.add_argument("--effect", type=float, required=True, help="smallest difference that matters, same units as the SDs")
    p.add_argument("--sd-unit", type=float, nargs="+", required=True, help="scatter between units, one value or one per group")
    p.add_argument("--sd-reading", type=float, default=0.0)
    p.add_argument("--readings", type=int, default=1)
    p.add_argument("--pilot-units", type=int,
                   help="units the SD comes from: also plans for an SD that is too small. Pooled over k groups: units - k + 1")
    p.add_argument("--target", type=float, default=0.8)
    p.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args(argv)
    try:
        if args.command == "compare":
            with open(args.csv, newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f, restval="")
                rows, columns = list(reader), reader.fieldnames or []
            wanted = [args.value, args.group] + ([args.unit] if args.unit else [])
            if missing := [x for x in wanted if x not in columns]:
                raise ValueError(f"no column {missing}; the file has {columns}")
            if twice := [x for x in wanted if columns.count(x) > 1]:
                raise ValueError(f"column {twice} occurs more than once in the header: which one is meant?")
            if args.design and not args.unit:
                raise ValueError(f"--{args.design} needs --unit")
            result = compare(rows, value=args.value, group=args.group, unit=args.unit, design=args.design, log=args.log,
                             reference=args.reference, trend=args.trend, margin=args.margin, level=args.level)
        else:
            options = {"target": args.target, "sd_reading": args.sd_reading, "readings": args.readings, "alpha": args.alpha}
            result = units_needed(args.effect, args.sd_unit, **options)
            if args.pilot_units is not None:
                if args.pilot_units < 2:
                    raise ValueError("--pilot-units must be at least 2")
                dof = args.pilot_units - 1
                # the bound holds for the SD of unit means, not for the between-unit part alone, which can be estimated as 0
                factor = math.sqrt(dof / stats.chi2.ppf(0.2, dof))
                upper = [factor * math.hypot(sd, args.sd_reading / math.sqrt(args.readings)) for sd in args.sd_unit]
                result["if_the_pilot_sd_is_too_small"] = {
                    "sd_80_percent_upper_bound": upper[0] if len(upper) == 1 else upper,
                    **units_needed(args.effect, upper, target=args.target, alpha=args.alpha)}
        text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)  # NaN is an error, not a result
    except (ValueError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
