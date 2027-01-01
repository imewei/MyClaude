"""stats_jax.py against SciPy and against data with known answers.

JAX is not a dependency of this repository, so CI skips this file. Run it with:
    uv run --no-project --with jax --with scipy --with pytest pytest tools/tests/test_statistical_analysis.py
"""

import importlib.util
import json
import math
from pathlib import Path

import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp
import numpy as np
from scipy import stats

SCRIPT = Path(__file__).resolve().parents[2] / "plugins/science-suite/skills/statistical-analysis/scripts/stats_jax.py"
spec = importlib.util.spec_from_file_location("stats_jax", SCRIPT)
assert spec and spec.loader
sj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sj)

RNG = np.random.default_rng(3)
A, B, C = RNG.normal(10, 1, 9), RNG.normal(11.5, 3, 6), RNG.normal(10.5, 2, 12)


def test_welch_matches_scipy():
    got, ref = sj.contrast([A, B], [-1, 1]), stats.ttest_ind(B, A, equal_var=False)
    ci = ref.confidence_interval(0.95)
    assert [got[k] for k in ("t", "df", "p", "low", "high")] == pytest.approx(
        [ref.statistic, ref.df, ref.pvalue, ci.low, ci.high], rel=1e-12)


def test_very_small_p_keeps_its_digits():
    a, b = A, A * 1.3 + 40
    assert sj.contrast([a, b], [-1, 1])["p"] == pytest.approx(stats.ttest_ind(a, b, equal_var=False).pvalue, rel=1e-9)
    assert sj.contrast([a, b], [-1, 1])["p"] < 1e-12


def test_paired_matches_scipy_and_differs_from_unpaired():
    after = A + 0.4 + RNG.normal(0, 0.1, len(A))
    got = sj.contrast([A, after], [-1, 1], paired=True)
    assert got["p"] == pytest.approx(stats.ttest_rel(after, A).pvalue, rel=1e-10)
    assert sj.contrast([A, after], [-1, 1])["p"] > 0.05 > got["p"]


def test_welch_anova_matches_scipy():
    ref = stats.f_oneway(A, B, C, equal_var=False)
    got = sj.welch_anova([A, B, C])
    assert (got["F"], got["p"]) == pytest.approx((ref.statistic, ref.pvalue), rel=1e-10)


def test_equivalence_matches_two_one_sided_tests():
    low = stats.ttest_ind(B + 5, A, equal_var=False, alternative="greater").pvalue
    high = stats.ttest_ind(B - 5, A, equal_var=False, alternative="less").pvalue
    assert sj.contrast([A, B], [-1, 1], margin=5)["p_equivalence"] == pytest.approx(max(low, high), rel=1e-10)


def test_exact_permutation_matches_scipy_and_knows_its_floor():
    def welch(x, y, axis):
        return stats.ttest_ind(x, y, equal_var=False, axis=axis).statistic

    ref = stats.permutation_test((A, B), lambda x, y, axis: abs(welch(x, y, axis)), vectorized=True,
                                 n_resamples=np.inf, alternative="greater").pvalue
    got = sj.permutation_test(A, B)
    assert got["exact"] and got["p"] == pytest.approx(ref, abs=1e-12)
    far = sj.permutation_test([1.0, 1.1, 1.2, 1.3], [9.0, 9.1, 9.2, 9.3])
    assert far["p"] == far["smallest_p"] == pytest.approx(2 / 70)


def test_permutation_handles_ties_and_sampling():
    assert sj.permutation_test([1, 1, 2], [1, 2, 1])["p"] == 1.0
    assert sj.permutation_test([5, 5, 5, 5], [7, 7, 7, 7])["p"] == pytest.approx(2 / 70)
    x, y = RNG.normal(0, 1, 30), RNG.normal(0.5, 1, 30)
    got = sj.permutation_test(x, y)
    assert not got["exact"]
    assert got["p"] == pytest.approx(stats.ttest_ind(x, y, equal_var=False).pvalue, abs=0.01)


def test_bootstrap_matches_scipy_bca():
    x, y = RNG.lognormal(1, 0.5, 40), RNG.lognormal(1.3, 0.5, 35)
    got = sj.bootstrap_ci(lambda a, b: jnp.mean(b) / jnp.mean(a), [x, y], resamples=40_000)
    ref = stats.bootstrap((x, y), lambda a, b, axis: b.mean(axis) / a.mean(axis), method="BCa", n_resamples=40_000,
                          rng=np.random.default_rng(0)).confidence_interval
    assert (got["low"], got["high"]) == pytest.approx((ref.low, ref.high), rel=0.01)
    assert "warning" not in got and "warning" in sj.bootstrap_ci(lambda a: jnp.mean(a), [x[:5]])


def test_adjusted_p_values():
    p = [0.01, 0.04, 0.03, 0.005]
    assert sj.adjust(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert sj.adjust(p, "bh") == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_hedges_g_is_unbiased():
    reps = [sj.hedges_g(x[:4], x[4:] + 1) for x in RNG.normal(0, 1, (4000, 8))]
    assert np.mean(reps) == pytest.approx(1, abs=0.05)


def test_variance_parts_recover_the_truth():
    data = [[RNG.normal(u, 0.5, 4) for u in RNG.normal(g, 2, 400)] for g in (0, 5)]
    got = sj.variance_parts(data)
    assert (got["sd_unit"], got["sd_reading"]) == pytest.approx((2, 0.5), rel=0.08)


@pytest.mark.parametrize(("n", "sd"), [(5, 1.0), (17, 1.0), (64, 2.0)])
def test_power_matches_the_noncentral_t(n, sd):
    df, crit = 2 * n - 2, stats.t.ppf(0.975, 2 * n - 2)
    nc = 1 / (sd * math.sqrt(2 / n))
    exact = stats.nct.sf(crit, df, nc) + stats.nct.cdf(-crit, df, nc)
    # equal variances: Welch loses a little power against Student, and only at small n
    assert sj.power(1.0, [n], sd)[0] == pytest.approx(exact, abs=0.03 if n < 10 else 0.008)


def test_false_positive_rate_and_units_needed():
    assert sj.power(0.0, [6], [1.0, 3.0])[0] == pytest.approx(0.05, abs=0.01)
    plan = sj.units_needed(0.5, 1.0)
    assert plan["units_per_group"] in (64, 65)
    assert sj.power(0.5, [plan["units_per_group"] - 1], 1.0)[0] < 0.8 <= plan["power"]
    # more readings cannot remove the scatter between units
    assert sj.units_needed(0.5, 1.0, sd_reading=1.0, readings=1000)["units_per_group"] >= 64


def write(path, rows, header="g,u,y"):
    path.write_text("\n".join([header, *rows]) + "\n")
    return str(path)


def run(capsys, *argv):
    code = sj.main([str(a) for a in argv])
    cap = capsys.readouterr()
    return code, (json.loads(cap.out) if code == 0 else cap.err)


def test_readings_are_averaged_per_unit(tmp_path, capsys):
    rows, means = [], {"a": [], "b": []}
    for g in "ab":
        for u in range(4):
            reads = RNG.normal(RNG.normal(10, 1), 0.01, 10)
            means[g].append(reads.mean())
            rows += [f"{g},{g}{u},{r!r}" for r in reads.tolist()]
    path = write(tmp_path / "d.csv", rows)
    code, out = run(capsys, "compare", path, "--value", "y", "--group", "g", "--unit", "u")
    assert code == 0
    assert out["groups"]["a"]["units"] == 4 and out["groups"]["a"]["readings"] == 40
    assert out["comparisons"][0]["p"] == pytest.approx(stats.ttest_ind(means["a"], means["b"], equal_var=False).pvalue)
    assert out["variance_parts"]["icc"] > 0.99
    assert any("independent unit" in n for n in run(capsys, "compare", path, "--value", "y", "--group", "g")[1]["notes"])


def test_repeated_unit_labels_must_be_explained(tmp_path, capsys):
    rows = [f"{g},{u},{10 + u + (g == 'b') * (1 + 0.1 * u)}" for g in "ab" for u in range(5)]
    args = ("compare", write(tmp_path / "d.csv", rows), "--value", "y", "--group", "g", "--unit", "u")
    code, err = run(capsys, *args)
    assert code == 2 and "--paired" in err and "--nested" in err
    paired, nested = (run(capsys, *args, f)[1]["comparisons"][0]["p"] for f in ("--paired", "--nested"))
    assert paired < 0.001 < nested


def test_log_trend_recovers_a_power_law(tmp_path, capsys):
    rows = [f"{x},s{x}{k},{3 * x**-1.5 * math.exp(0.05 * (k - 1.5))}" for x in (1, 2, 4, 8) for k in range(4)]
    code, out = run(capsys, "compare", write(tmp_path / "d.csv", rows), "--value", "y", "--group", "g", "--unit", "u",
                    "--log", "--trend", "log", "--reference", "1")
    assert code == 0 and out["trend"]["estimate"] == pytest.approx(-1.5, abs=1e-9)
    assert out["comparisons"][0]["ratio"]["estimate"] == pytest.approx(2**-1.5)
    assert len(out["comparisons"]) == 3 and "p_holm" in out["comparisons"][0]


@pytest.mark.parametrize(("rows", "flags", "message"), [
    (["a,1,1", "a,2,2", "b,3,x", "b,4,2"], [], "not a number"),
    (["a,1,1", "a,2,2", "b,3,-1", "b,4,2"], ["--log"], "positive"),
    (["a,1,1", "a,2,2", "b,3,1"], [], "need at least 2"),
    (["a,1,1", "a,2,1", "b,3,1", "b,4,1"], [], "no scatter"),
    (["a,1,1", "a,2,2"], [], "at least two groups"),
])
def test_bad_input_is_refused(tmp_path, capsys, rows, flags, message):
    code, err = run(capsys, "compare", write(tmp_path / "d.csv", rows), "--value", "y", "--group", "g", "--unit", "u", *flags)
    assert code == 2 and message in err


def test_dropped_rows_are_counted(tmp_path, capsys):
    path = write(tmp_path / "d.csv", ["a,1,1", "a,2,2", "a,3,NA", "b,4,3", "b,5,nan", "b,6,5"])
    _, out = run(capsys, "compare", path, "--value", "y", "--group", "g", "--unit", "u")
    assert any("'a': 1, 'b': 1" in n for n in out["notes"])


def test_resampling_runs_in_float64():
    assert sj._welch_t(jnp.asarray(A), jnp.arange(9)[None] >= 5).dtype == jnp.float64


def test_straight_line_check_has_the_right_error_rate():
    x, sd = np.log([0.5, 1, 2, 4, 8]), np.array([0.05, 0.1, 0.2, 0.3, 0.4])
    line = [sj.straight_line([m + s * RNG.normal(size=5) for m, s in zip(-1.2 * x, sd, strict=True)], x, sims=2000)
            for _ in range(600)]
    assert np.mean(np.array(line) < 0.05) == pytest.approx(0.05, abs=0.03)
    bent = [m + 0.05 * RNG.normal(size=5) for m in x**2]
    assert sj.straight_line(bent, x) < 0.001


def test_several_comparisons_get_intervals_that_match_holm(tmp_path, capsys):
    rows = [f"{x},s{x}{k},{x + 0.3 * k + 0.1 * x * k * k}" for x in (1, 2, 4) for k in range(5)]
    path = write(tmp_path / "d.csv", rows)
    _, out = run(capsys, "compare", path, "--value", "y", "--group", "g", "--unit", "u", "--trend", "linear")
    for r in out["comparisons"]:
        wide = r["simultaneous"]
        assert wide["low"] < r["low"] < r["high"] < wide["high"]
        assert r["p_holm"] < 0.05 or wide["low"] < 0 < wide["high"]  # the interval never claims more than Holm
    assert 0 < out["trend"]["p_straight_line"] <= 1


def test_plan_allows_for_an_uncertain_pilot(capsys):
    _, out = run(capsys, "power", "--effect", 0.13976, "--sd-unit", 0.13132, "--pilot-units", 6)
    assert out["units_per_group"] == 15
    careful = out["if_the_pilot_sd_is_too_small"]
    assert careful["sd_80_percent_upper_bound"] == pytest.approx(0.13132 * math.sqrt(5 / stats.chi2.ppf(0.2, 5)))
    assert careful["units_per_group"] in (30, 31, 32)
