"""Interacting two-state hysterons: quasi-static update, exhaustive state-transition graph (STG), RPM tests.

Convention: s_i in {0, 1}; local field h_i = u + sum_j J_ij s_j (J_ii = 0; J_ij is the shift of hysteron i's
field when hysteron j is up). i flips 0 -> 1 when h_i >= alpha_i and 1 -> 0 when h_i <= beta_i, beta_i < alpha_i.
numpy only, seeded. Physics checks are asserted (zero-interaction and cooperative RPM, a violation for mixed signs,
two limit-cycle periods, graph walk against direct sweep, Lyapunov inequality). Counts that the references quote
come from seeded draws: they are printed, and may shift with numpy's random stream.
Run: python3 hysteron_stg.py  (about 15 s).
"""

from __future__ import annotations

import itertools
import time
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

Arr = NDArray[np.float64]


def flip(s: Arr, i: int) -> Arr:
    t = s.copy()
    t[i] = 1.0 - t[i]
    return t


class Hysterons:
    def __init__(self, alpha: Arr, beta: Arr, J: Arr) -> None:
        self.alpha, self.beta, self.J = np.asarray(alpha, float), np.asarray(beta, float), np.asarray(J, float)
        self.n = len(self.alpha)
        assert self.J.shape == (self.n, self.n) and not np.diag(self.J).any(), "J needs a zero diagonal"
        assert np.all(self.beta < self.alpha), "need beta_i < alpha_i"
        self.symmetric = bool(np.allclose(self.J, self.J.T))
        # beyond |u| = sat the state is unique (all down / all up) whatever the other states are
        self.sat = float(np.abs(np.r_[self.alpha, self.beta]).max() + np.abs(self.J).sum(1).max() + 1.0)
        self.min_gap = np.inf  # smallest |distance to a threshold| seen while relaxing (detects float ties)

    def over(self, s: Arr, u: float) -> Arr:
        """>= 0 where hysteron i is unstable at drive u."""
        h = u + self.J @ s
        return np.where(s == 0, h - self.alpha, self.beta - h)

    def relax(self, s: Arr, u: float, rule: str = "max") -> tuple[Arr, int]:
        """Avalanche at fixed u. rule 'max'/'min': flip the most/least overshooting unstable hysteron first."""
        s = s.copy()
        seen = {s.tobytes()}  # the flip rule is deterministic, so a repeated state is a cycle: it never ends
        flips = 0
        while True:
            ov = self.over(s, u)
            k = np.flatnonzero(ov >= 0)
            if k.size == 0:
                self.min_gap = min(self.min_gap, float(np.abs(ov).min()))
                return s, flips
            i = int(k[np.argmax(ov[k])] if rule == "max" else k[np.argmin(ov[k])])
            self.min_gap = min(self.min_gap, float(np.abs(np.delete(ov, i)).min(initial=np.inf)))
            s[i] = 1.0 - s[i]
            flips += 1
            if s.tobytes() in seen:
                raise RuntimeError("avalanche does not terminate (non-reciprocal J)")
            seen.add(s.tobytes())  # shortcut: a long transient before the cycle costs memory, one entry per flip

    def event(self, s: Arr, up: bool) -> tuple[float, int]:
        """Next switching drive and the hysteron that triggers it, for a state stable at the current drive."""
        js = self.J @ s
        if up:
            t = np.where(s == 0, self.alpha - js, np.inf)
            i = int(t.argmin())
        else:
            t = np.where(s == 1, self.beta - js, -np.inf)
            i = int(t.argmax())
        return float(t[i]), i

    def ramp(self, s: Arr, u0: float, u1: float, rule: str = "max") -> Arr:
        """Exact quasi-static sweep u0 -> u1 (no time discretisation): jump from event to event."""
        s, _ = self.relax(s, u0, rule)
        up = u1 >= u0
        for _ in range(10 * 2**self.n):
            u, i = self.event(s, up)
            if (u > u1) if up else (u < u1):
                return s
            s, _ = self.relax(flip(s, i), u, rule)
        raise RuntimeError("ramp does not terminate")

    def energy(self, s: Arr, u: float) -> float:
        """Lyapunov function for symmetric J: every flip lowers it by at least (alpha_i - beta_i) / 2."""
        return float(-u * s.sum() - 0.5 * s @ self.J @ s + 0.5 * (self.alpha + self.beta) @ s)


def staircase(m: Hysterons, waypoints: list[float], du: float = 1e-3) -> Arr:
    """Independent check of ramp(): tiny drive steps with an avalanche relaxation after each step."""
    s, _ = m.relax(np.zeros(m.n), waypoints[0])
    for a, b in itertools.pairwise(waypoints):
        for u in np.linspace(a, b, max(1, int(np.ceil(abs(b - a) / du))) + 1)[1:]:
            s, _ = m.relax(s, float(u))
    return s


def family(kind: str, n: int, rng: np.random.Generator, j: float) -> Hysterons:
    c, w = rng.uniform(-1, 1, n), rng.uniform(0.1, 1.0, n)  # centres and hysteresis widths
    g = np.triu(rng.normal(0, j, (n, n)), 1)
    off = np.ones((n, n)) - np.eye(n)
    if kind == "none":
        J = np.zeros((n, n))
    elif kind == "ferro":  # J_ij >= 0: cooperative, no-passing
        J = np.abs(g) + np.abs(g).T
    elif kind == "mf+" or kind == "mf-":  # uniform all-to-all, J/N
        J = (j if kind == "mf+" else -j) / n * off
    elif kind == "mixed":  # symmetric pairwise Gaussian, either sign
        J = g + g.T
    elif kind == "ring":  # 1D lattice, nearest neighbours, random sign
        b = j * rng.choice([-1.0, 1.0], n)
        J = np.zeros((n, n))
        for i in range(n):
            J[i, (i + 1) % n] = J[(i + 1) % n, i] = b[i]
    elif kind == "frustrated":  # all pairs negative
        J = -(np.abs(g) + np.abs(g).T)
    else:
        raise ValueError(kind)
    return Hysterons(c + w / 2, c - w / 2, J)


# ---------------------------------------------------------------- state-transition graph (exhaustive)
class Attractors(NamedTuple):
    cycles: list[tuple[int, ...]]  # limit cycles as sorted state codes (states at the bottom of the drive)
    periods: list[int]
    basins: list[int]  # number of start states (reachable, stable at lo) draining into each cycle
    transient: int  # longest number of drive cycles before a start state lands on its cycle
    where: dict[int, int]  # start state code -> index of its cycle


class STG:
    """Nodes: states stable at some drive. U[k], D[k]: state reached by raising / lowering u past the end of k's interval."""

    def __init__(self, m: Hysterons, rule: str = "max") -> None:
        self.m, n = m, m.n
        self.K = K = 1 << n
        self.S = ((np.arange(K)[:, None] >> np.arange(n)) & 1).astype(float)
        js = self.S @ m.J.T  # row k: J @ s_k (J.T matters when J is not symmetric)
        self.uplus = np.where(self.S == 0, m.alpha - js, np.inf).min(1)
        self.uminus = np.where(self.S == 1, m.beta - js, -np.inf).max(1)
        self.stable = self.uminus < self.uplus
        self.U, self.D = np.full(K, -1), np.full(K, -1)
        self.size_u, self.size_d = np.zeros(K, int), np.zeros(K, int)  # avalanche size = triggering flip + followers
        for k in np.flatnonzero(self.stable):
            for up, E, Z in ((True, self.U, self.size_u), (False, self.D, self.size_d)):
                u, i = m.event(self.S[k], up)
                if not np.isfinite(u):
                    E[k] = k
                    continue
                t, f = m.relax(flip(self.S[k], i), u, rule)
                E[k], Z[k] = self.code(t), 1 + f
                assert self.stable[E[k]] and (self.uplus[E[k]] > u if up else self.uminus[E[k]] < u)
        seen, todo = {0}, [0]  # reachable = closure of the all-down state under U and D
        while todo:
            c = todo.pop()
            for q in (int(self.U[c]), int(self.D[c])):
                if q not in seen:
                    seen.add(q)
                    todo.append(q)
        self.reach = sorted(seen)

    def code(self, s: Arr) -> int:
        return int(s.astype(int) @ (1 << np.arange(self.m.n)))

    def walk(self, k: int, u0: float, u1: float) -> int:
        """State code after sweeping u0 -> u1 starting from stable state k, following graph edges."""
        up = u1 >= u0
        for _ in range(self.K + 1):
            if (self.uplus[k] > u1) if up else (self.uminus[k] < u1):
                return k
            k = int(self.U[k] if up else self.D[k])
        raise RuntimeError("walk does not terminate")

    def attractors(self, lo: float, hi: float) -> Attractors:
        starts = [k for k in self.reach if self.uminus[k] < lo < self.uplus[k]]
        cycles: dict[tuple[int, ...], int] = {}
        basin: dict[tuple[int, ...], int] = {}
        land: dict[int, tuple[int, ...]] = {}
        transient = 0
        for k0 in starts:
            seq, pos = [k0], {k0: 0}
            while True:
                nxt = self.walk(self.walk(seq[-1], lo, hi), hi, lo)
                if nxt in pos:
                    break
                pos[nxt] = len(seq)
                seq.append(nxt)
            t = pos[nxt]
            cyc = tuple(sorted(seq[t:]))
            cycles[cyc], land[k0] = len(seq) - t, cyc
            basin[cyc] = basin.get(cyc, 0) + 1
            transient = max(transient, t)
        order = list(cycles)
        return Attractors(order, [cycles[c] for c in order], [basin[c] for c in order], transient,
                          {k: order.index(c) for k, c in land.items()})


def outcomes(m: Hysterons, s: Arr, u: float) -> set[tuple[float, ...]]:
    """All stable states an avalanche at fixed u can end in, over every order of flipping unstable hysterons."""
    seen: set[tuple[float, ...]] = set()
    final: set[tuple[float, ...]] = set()
    todo = [s]
    while todo:
        t = todo.pop()
        key = tuple(t)
        if key in seen:
            continue
        seen.add(key)
        k = np.flatnonzero(m.over(t, u) >= 0)
        if k.size == 0:
            final.add(key)
        todo.extend(flip(t, int(i)) for i in k)
    return final


def order_census(g: STG) -> tuple[int, int]:
    """(events whose avalanche end state depends on flip order, events examined) over reachable states."""
    bad = tot = 0
    for k in g.reach:
        for up in (True, False):
            u, i = g.m.event(g.S[k], up)
            if np.isfinite(u):
                tot += 1
                bad += len(outcomes(g.m, flip(g.S[k], i), u)) > 1
    return bad, tot


# ---------------------------------------------------------------- return-point memory tests
def rpm_trial(m: Hysterons, rng: np.random.Generator, rule: str = "max") -> tuple[bool, list[float], list[float], Arr, Arr]:
    """Nested extrema e1 > e3 ..., e2 < e4 ... (each strictly between the previous two); at the last one e_m
    record the state, make a random excursion strictly inside (e_{m-1}, e_m), return to e_m, compare."""
    s, _ = m.relax(np.zeros(m.n), -m.sat, rule)
    u, prev, cur = -m.sat, -1.5, float(rng.uniform(-1.5, 1.5))
    s, path = m.ramp(s, u, cur, rule), [cur]
    u = cur
    for _ in range(int(rng.integers(0, 3))):
        nxt = float(rng.uniform(min(prev, cur), max(prev, cur)))
        s, u, prev, cur = m.ramp(s, u, nxt, rule), nxt, cur, nxt
        path.append(nxt)
    s_m = s.copy()
    exc = [float(x) for x in rng.uniform(min(prev, cur), max(prev, cur), int(rng.integers(1, 4)))]
    for w in [*exc, cur]:
        s, u = m.ramp(s, u, w, rule), w
    return not np.array_equal(s, s_m), path, exc, s_m, s


def rpm_rate(kind: str, n: int, trials: int, j: float, seed: int, rule: str = "max") -> tuple[int, int]:
    rng = np.random.default_rng(seed)
    m, bad = family(kind, n, rng, j), 0
    for t in range(trials):
        if t % 10 == 0:
            m = family(kind, n, rng, j)
        bad += rpm_trial(m, rng, rule)[0]
    return bad, trials


def reachable_count(m: Hysterons, cap: int = 200_000) -> int:
    """States reachable by drive protocols: BFS over up/down edges from the saturated state, no 2^N table."""
    s0 = m.relax(np.zeros(m.n), -m.sat)[0]
    seen, todo = {s0.tobytes()}, [s0]
    while todo:
        s = todo.pop()
        for up in (True, False):
            u, i = m.event(s, up)
            if np.isfinite(u):
                t = m.relax(flip(s, i), u)[0]
                if t.tobytes() not in seen:
                    seen.add(t.tobytes())
                    todo.append(t)
        if len(seen) > cap:
            raise RuntimeError("reachable set exceeds cap: sample protocols instead")
    return len(seen)


def oscillation(m: Hysterons, s: Arr, a: float) -> Arr:
    """One drive oscillation 0 -> +a -> -a -> 0."""
    return m.ramp(m.ramp(m.ramp(s, 0.0, a), a, -a), -a, 0.0)


def read_out(m: Hysterons, a_train: float, a_reads: list[float], cycles: int = 30) -> list[tuple[int, int]]:
    """Train from reset with `cycles` oscillations at a_train; per read amplitude (each from the trained state):
    d1 = Hamming distance at u = 0 after the first read oscillation from the trained state, d2 = after the second
    from the first (retrain implicit: every read starts from the same trained state)."""
    s = m.ramp(m.relax(np.zeros(m.n), -m.sat)[0], -m.sat, 0.0)
    for _ in range(cycles):
        s = oscillation(m, s, a_train)
    out = []
    for a in a_reads:
        s1 = oscillation(m, s, a)
        out.append((int(np.sum(s1 != s)), int(np.sum(oscillation(m, s1, a) != s1))))
    return out


def walk_matches_ramp(m: Hysterons, g: STG, rng: np.random.Generator, trials: int = 200) -> None:
    """Two code paths (graph edges vs event-by-event ramp) must give the same state on random protocols."""
    for _ in range(trials):
        k, u, s = 0, -m.sat, m.relax(np.zeros(m.n), -m.sat)[0]
        for p in rng.uniform(-1.5, 1.5, 6):
            k, s, u = g.walk(k, u, float(p)), m.ramp(s, u, float(p)), float(p)
            assert k == g.code(s)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(7)

    # 0. integrity: Lyapunov function, ramp == staircase == graph walk
    m = family("mixed", 10, rng, 0.3)
    for _ in range(2000):
        s, u = (rng.random(10) < 0.5).astype(float), float(rng.uniform(-3, 3))
        for i in np.flatnonzero(m.over(s, u) >= 0):
            dE = m.energy(flip(s, int(i)), u) - m.energy(s, u)
            assert dE <= -(m.alpha[i] - m.beta[i]) / 2 + 1e-12  # symmetric J: avalanches terminate in any order
    print(f"[0] energy drop >= width/2 at every unstable flip (symmetric J, N=10); {time.time() - t0:.1f} s")

    # 1. zero interactions: return-point memory on many random reversal sequences
    bad, tot = rpm_rate("none", 10, 3000, 0.0, 1)
    assert bad == 0
    print(f"[1] J = 0, N=10: RPM violations {bad}/{tot} (95% upper bound about {3 / tot:.4f})")

    # 2. RPM violation rate by interaction family (random draws; counts, not theorems)
    print("[2] RPM violation counts, 2000 trials each, N=10 (max-overshoot rule | min-overshoot rule):")
    rates: dict[tuple[str, float], tuple[int, int]] = {}
    for kind, j in [("none", 0), ("ferro", 0.2), ("mf+", 1.0), ("mf-", 1.0), ("mf-", 6.0), ("mixed", 0.3), ("ring", 0.6), ("frustrated", 0.3)]:
        rates[kind, j] = rpm_rate(kind, 10, 2000, j, 2)[0], rpm_rate(kind, 10, 2000, j, 2, "min")[0]
        print(f"      {kind:10s} J={j}: {rates[kind, j][0]:3d} | {rates[kind, j][1]:3d}")
    for key in [("none", 0), ("ferro", 0.2), ("mf+", 1.0), ("mf-", 1.0), ("mf-", 6.0)]:
        assert rates[key] == (0, 0), key
    assert all(min(rates[k, j]) > 0 for k, j in [("mixed", 0.3), ("ring", 0.6), ("frustrated", 0.3)])

    # 3. a concrete, hard-coded violation (N=3, symmetric, one cooperative and two frustrated pairs)
    a3, b3 = np.array([0.145, -0.205, 0.23]), np.array([-0.645, -0.755, -0.49])
    J3 = np.array([[0.0, -0.76, 1.12], [-0.76, 0.0, -0.79], [1.12, -0.79, 0.0]])
    m3 = Hysterons(a3, b3, J3)
    way = [-m3.sat, 1.2, -0.8, 1.2]  # saturate down, up to 1.2, down to -0.8, back up to 1.2
    s_first = m3.ramp(m3.relax(np.zeros(3), way[0])[0], way[0], way[1])
    s_back = m3.ramp(m3.ramp(s_first, way[1], way[2]), way[2], way[3])
    gap3 = m3.min_gap
    assert gap3 > 1e-3 and not np.array_equal(s_first, s_back)
    assert np.array_equal(staircase(m3, way[:2]), s_first) and np.array_equal(staircase(m3, way), s_back)
    print(f"[3] drive -sat -> 1.2 -> -0.8 -> 1.2: state at first 1.2 = {s_first.astype(int)}, after the loop = {s_back.astype(int)}"
          f" (min gap to a threshold {gap3:.3f}); staircase check agrees")

    # 4. exhaustive STG, N=10: ferro vs mixed-sign. cycles, transients, avalanches, flip-order dependence
    for kind, j in [("none", 0.0), ("ferro", 0.2), ("mixed", 0.3)]:
        m = family(kind, 10, np.random.default_rng(0), j)
        g, g_min = STG(m), STG(m, "min")
        a = [(lo, hi) for lo in np.linspace(-1.3, 0.3, 9) for hi in np.linspace(-0.3, 1.3, 9) if hi - lo >= 0.2]
        res = [g.attractors(float(lo), float(hi)) for lo, hi in a]
        per, tr = max(max(r.periods) for r in res), max(r.transient for r in res)
        nat = max(len(r.cycles) for r in res)
        sizes = np.r_[g.size_u[g.reach], g.size_d[g.reach]]
        diff = int(np.sum((g.U[g.reach] != g_min.U[g.reach]) | (g.D[g.reach] != g_min.D[g.reach])))
        amb, tot = order_census(g)
        print(f"[4] {kind:5s} N=10: stable states {int(g.stable.sum())}, reachable {len(g.reach)}; over {len(a)} bands: "
              f"max period {per}, longest transient {tr} cycles, most cycles in one band {nat}; "
              f"avalanche size max {sizes.max()}; states whose edges change with the flip rule {diff}; order-dependent events {amb}/{tot}")
        if kind != "mixed":
            assert per == 1 and amb == 0 and diff == 0
        if kind == "none":
            assert tr <= 1 and sizes.max() == 1
        if kind == "ferro":
            assert sizes.max() > 1 and tr <= 1
        if kind == "mixed":
            assert amb > 0 and diff > 0 and tr >= 2
        # which cycle a band selects depends on the preparation: reset from the bottom or from the top
        r = max(res, key=lambda x: len(x.cycles))
        lo, hi = a[res.index(r)]
        k_dn = g.code(m.ramp(m.relax(np.zeros(10), -m.sat)[0], -m.sat, float(lo)))
        k_up = g.code(m.ramp(m.relax(np.ones(10), m.sat)[0], m.sat, float(lo)))
        same = r.where[k_dn] == r.where[k_up]
        print(f"    band [{lo:.2f}, {hi:.2f}] has {len(r.cycles)} limit cycles; reset-down and reset-up land in the same one: {same}")
        if kind == "none":
            assert len(r.cycles) > 1 and not same
        walk_matches_ramp(m, g, rng)
        assert reachable_count(m) == len(g.reach)  # lazy BFS agrees with the 2^N table

    # 5. limit cycle of period 2: four symmetric, all-frustrated hysterons (hard-coded, 3 decimals)
    a4 = np.array([-0.529, -0.365, -0.533, -0.272])
    b4 = np.array([-0.976, -1.135, -1.141, -1.041])
    J4 = -np.array([[0, 0.179, 0.624, 0.083], [0.179, 0, 0.388, 0.346], [0.624, 0.388, 0, 0.428], [0.083, 0.346, 0.428, 0]])
    m4 = Hysterons(a4, b4, J4)
    g4 = STG(m4)
    lo4, hi4 = -1.088, 0.452
    at = g4.attractors(lo4, hi4)
    assert at.periods == [2] and at.transient == 1 and at.basins == [3]
    s = m4.ramp(m4.relax(np.zeros(4), -m4.sat)[0], -m4.sat, lo4)  # prepare: saturate down, come up to the bottom of the band
    seq = []
    for _ in range(5):
        seq.append(tuple(int(x) for x in s))
        s = m4.ramp(m4.ramp(s, lo4, hi4), hi4, lo4)
    assert seq[0] != seq[1] and seq[0] == seq[2] == seq[4] and seq[1] == seq[3] and m4.min_gap > 1e-3
    print(f"[5] N=4 symmetric frustrated, band [{lo4}, {hi4}]: bottom states over 5 cycles {seq} -> period 2; "
          f"{len(g4.reach)} reachable states, one limit cycle, basin {at.basins[0]}")

    # 6. N=3: symmetric couplings never gave period > 1; non-reciprocal all-frustrated couplings do
    cnt = {True: 0, False: 0}
    dropped = {True: 0, False: 0}
    r3 = np.random.default_rng(5)
    nonrec: Hysterons | None = None
    for sym in (True, False):
        for _ in range(1500):
            c, w = r3.uniform(-1, 1, 3), r3.uniform(0.05, 1.0, 3)
            A = -np.abs(r3.normal(0, 0.6, (3, 3)))
            np.fill_diagonal(A, 0)
            if sym:
                A = np.triu(A, 1) + np.triu(A, 1).T
            try:
                g = STG(Hysterons(c + w / 2, c - w / 2, A))
            except RuntimeError:  # avalanche that never ends
                dropped[sym] += 1
                continue
            ev = np.unique(np.r_[g.uplus[g.stable & np.isfinite(g.uplus)], g.uminus[g.stable & np.isfinite(g.uminus)]])
            mid = (ev[1:] + ev[:-1]) / 2
            multi = any(max(g.attractors(float(lo), float(hi)).periods, default=1) > 1 for lo in mid for hi in mid if hi > lo)
            cnt[sym] += multi
            if multi and not sym and nonrec is None:
                nonrec = g.m
    assert cnt[True] == 0 and cnt[False] > 0 and nonrec is not None
    walk_matches_ramp(nonrec, STG(nonrec), rng)  # also holds for J != J.T
    assert dropped[True] == 0  # symmetric J: every avalanche ends (section 0)
    print(f"[6] N=3 all-frustrated, 1500 draws each: period>1 in {cnt[True]} symmetric, {cnt[False]} non-reciprocal models; "
          f"draws dropped for a non-terminating avalanche: {dropped[True]} and {dropped[False]}")

    # 7. sampling route for N too large to enumerate: random reversal protocols only
    for kind, j in [("ferro", 0.04), ("mixed", 0.1)]:
        b, t = rpm_rate(kind, 60, 300, j, 6)
        nr = reachable_count(family(kind, 60, np.random.default_rng(6), j))
        print(f"[7] N=60 {kind} J={j}: RPM violations {b}/{t}; reachable states by BFS (no 2^N table): {nr}")

    # 8. read-out of a trained amplitude (A_t = 0.6): first-read-cycle change d1 and repeat change d2, N = 60
    grid = [0.2, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0, 1.3]
    for kind, j in [("none", 0.0), ("ferro", 0.01), ("mixed", 0.2)]:  # ferro at 0.04 saturates: all up, d1 = 0 at every amplitude
        d = read_out(family(kind, 60, np.random.default_rng(0), j), 0.6, grid)
        print(f"[8] {kind:5s} N=60 trained at 0.6, read at {grid}:\n      d1 = {[x[0] for x in d]}\n      d2 = {[x[1] for x in d]}")
        if kind != "mixed":
            assert all(x[1] == 0 for x in d)  # J >= 0: period 1 after one cycle, so a repeat cycle changes nothing
            assert max(x[0] for x in d) > 0  # the read-out must switch something, or the line above tests nothing
        if kind == "none":
            below, above = [x[0] for x in d[:4]], [x[0] for x in d[6:]]
            assert d[4][0] == 0 and max(below) > 0 and max(below) < max(above)  # zero at A_t, larger beyond it
        if kind == "mixed":
            assert max(x[1] for x in d) > 0  # frustration: a repeat cycle can still change the state
    print(f"all checks passed in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
