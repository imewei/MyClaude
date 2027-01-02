"""stats_jax.py against SciPy and against data with known answers.

JAX is not a dependency of this repository: `make test` and CI add it, a plain pytest run skips this file.
To run it alone:
    uv run --with-requirements plugins/science-suite/skills/statistical-analysis/scripts/stats_jax.py \\
        pytest tools/tests/test_statistical_analysis.py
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


@pytest.mark.parametrize("paired", [False, True])
def test_an_overflowing_mean_is_an_error_not_p_zero(paired):
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(ValueError, match="overflow"):
        sj.contrast([[8e307, 9e307, 9e307], [1.5e308, 1.6e308, 1.7e308]], [0, 1] if paired else [-1, 1], paired=paired)


def test_paired_power_matches_simulation_and_refuses_bad_input():
    draws = np.random.default_rng(0).normal(0.15, 0.2, (100_000, 16))
    simulated = (stats.ttest_1samp(draws, 0.0, axis=1).pvalue < 0.05).mean()
    assert sj.paired_power(0.15, 16, 0.2) == sj.paired_power(-0.15, 16, 0.2) == pytest.approx(simulated, abs=0.006)
    assert sj.paired_power(0.0, 16, 0.2) == pytest.approx(0.05)
    assert sj.paired_power(1.0, 100, 0.2, alpha=1e-17) > 0.99  # 1 - alpha / 2 rounds to 1
    assert sj.paired_power(5.0, 10, 1.0) == pytest.approx(1.0)  # the far tail must not turn into nan
    assert sj.paired_power(0.15, 15, 0.2) < 0.8 <= sj.paired_power(0.15, 16, 0.2)
    for bad in ((0.15, 16, 0.0), (0.15, 16, -0.2), (0.15, 1, 0.2), (math.nan, 16, 0.2)):
        with pytest.raises(ValueError):
            sj.paired_power(*bad)


@pytest.mark.parametrize("scale", [1e-300, 1e306, 1e307])
def test_exact_permutation_does_not_depend_on_the_unit(scale):
    a, b = [8.0, 9.0, 8.5], [10.0, 11.0, 12.0]
    plain = sj.permutation_test(a, b)
    assert sj.permutation_test(np.multiply(a, scale), np.multiply(b, scale)) == plain
    assert plain["p"] >= plain["smallest_p"]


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
    (["a,1,0.1", "a,2,0.1", "a,3,0.1", "b,4,0.3", "b,5,0.3", "b,6,0.3"], [], "b - a: no scatter"),
    (["a,1,NA", "b,2,NA"], [], "no usable rows"),
    ([], [], "no usable rows"),
    (["a,1,1,5", "a,2,2,5", "b,3,1,5", "b,4,2,5"], [], "decimal comma"),
    (["a,1,1", "a,2,2", "b,3,1", "b,4,2"], ["--level", "95"], "level"),
    (["a,1,1", "a,2,2", "b,1,1", "b,3,2"], ["--paired"], "missing in some groups"),
    (["a,1,1", "a,2,2", "b,3,1", "b,4,2"], ["--margin", "inf"], "margin"),
    (["1,1,1", "1,2,2", "1.0,3,1", "1.0,4,2", "2,5,3", "2,6,5", "3,7,3", "3,8,5"], ["--trend", "linear"], "same number"),
    (["1,1,1", "1,2,2", "2,3,1", "2,4,2", "nan,5,3", "nan,6,5"], ["--trend", "linear"], "finite"),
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


def test_constant_data_is_refused_whatever_the_rounding():
    for same in (0.1, 1.1, 1e6 / 3):  # the variance of three 0.1 is not exactly 0
        a, b = [same] * 3, [same * 3] * 3
        for call in (lambda: sj.contrast([a, b], [-1, 1]), lambda: sj.hedges_g(a, b), lambda: sj.welch_anova([a, b])):  # noqa: B023
            with pytest.raises(ValueError, match="scatter"):
                call()
    with pytest.raises(ValueError, match="scatter"):
        sj.contrast([A, A + 0.1], [-1, 1], paired=True)
    tight = 1e6 + 1e-4 * RNG.normal(size=6)  # small but real scatter still counts
    assert sj.contrast([tight[:3], tight[3:]], [-1, 1])["se"] > 0


def test_one_constant_group_does_not_block_the_others(tmp_path, capsys):
    rows = [f"a,{i},{v}" for i, v in enumerate((1, 2, 3))] + [f"b,1{i},{v}" for i, v in enumerate((7, 8, 9))]
    flat = [f"3,2{i},5.1" for i in range(3)]
    args = ("--value", "y", "--group", "g", "--unit", "u")
    _, two = run(capsys, "compare", write(tmp_path / "2.csv", rows), *args)
    code, three = run(capsys, "compare", write(tmp_path / "3.csv", rows + flat), *args)
    assert code == 0 and three["comparisons"][0]["p"] == two["comparisons"][0]["p"]
    assert "any_difference" not in three and any("no scatter" in n and "'3'" in n for n in three["notes"])


def test_pairs_are_matched_by_label_not_by_file_order(tmp_path, capsys):
    after = A + 0.4 + RNG.normal(0, 0.1, len(A))
    rows = [f"pre,{u},{v!r}" for u, v in enumerate(A.tolist())]
    rows += [f"post,{u},{after.tolist()[u]!r}" for u in RNG.permutation(len(A))]
    _, out = run(capsys, "compare", write(tmp_path / "d.csv", rows), "--value", "y", "--group", "g", "--unit", "u", "--paired")
    assert out["comparisons"][0]["p"] == pytest.approx(stats.ttest_rel(after, A).pvalue, rel=1e-10)
    assert any("permutation" in n for n in out["notes"])  # says what a paired design leaves out


def test_options_reach_the_result(tmp_path, capsys):
    rows = [f"{g},{g}{i},{v!r}" for g, x in zip("abc", (A, B, C), strict=True) for i, v in enumerate(x.tolist())]
    args = ("compare", write(tmp_path / "d.csv", rows), "--value", "y", "--group", "g", "--unit", "u")
    _, fine = run(capsys, *args, "--level", "0.975")
    assert fine["level"] == 0.975 and any("97.5%" in n for n in fine["notes"])
    _, out = run(capsys, *args, "--level", "0.9", "--margin", "5")
    for r, (x, y) in zip(out["comparisons"], ((A, B), (A, C), (B, C)), strict=True):
        ref = sj.contrast([x, y], [-1, 1], level=0.9, margin=5)
        assert [r[k] for k in ("low", "high", "p_equivalence")] == [ref[k] for k in ("low", "high", "p_equivalence")]
    for key in ("p", "p_equivalence"):
        assert [r[f"{key}_holm"] for r in out["comparisons"]] == sj.adjust([r[key] for r in out["comparisons"]])
    assert [r["p_holm"] for r in out["comparisons"]] != [r["p"] for r in out["comparisons"]]


def test_paired_trend_does_not_explain_a_missing_check(tmp_path, capsys):
    rows = [f"{x},{u},{x + u + 0.1 * RNG.normal()}" for x in (1, 2, 4) for u in range(5)]
    args = ("compare", write(tmp_path / "d.csv", rows), "--value", "y", "--group", "g", "--unit", "u", "--trend", "linear")
    _, paired = run(capsys, *args, "--paired")
    _, nested = run(capsys, *args, "--nested")
    assert "p_straight_line" not in paired["trend"] and "p_straight_line" in nested["trend"]
    assert not any("small p_straight_line" in n for n in paired["notes"])
    assert any("small p_straight_line" in n for n in nested["notes"])


def test_variance_parts_with_unequal_readings():
    data = [[RNG.normal(u, 1.0, n) for u, n in zip(RNG.normal(0, 1, 3000), [1, 12] * 1500, strict=True)]]
    got = sj.variance_parts(data)
    assert (got["sd_unit"], got["sd_reading"]) == pytest.approx((1, 1), rel=0.05)


def test_readings_reduce_only_the_reading_scatter():
    assert sj.power(1, [6], 0.5, sd_reading=1.0, readings=4)[0] == sj.power(1, [6], math.hypot(0.5, 0.5))[0]


def test_a_sampled_permutation_p_is_never_zero():
    got = sj.permutation_test(RNG.normal(0, 1, 30), RNG.normal(50, 1, 30), resamples=10_000)
    assert got["p"] == got["smallest_p"] == 1 / 10_001


@pytest.mark.parametrize(("flags", "message"), [
    (["--alpha", "5"], "alpha"), (["--target", "nan"], "target"), (["--target", "80"], "target"),
    (["--sd-unit", "-0.1"], "scatter"), (["--readings", "0"], "reading"), (["--effect", "inf"], "effect"),
])
def test_bad_plans_are_refused(capsys, flags, message):
    code, err = run(capsys, "power", "--effect", "0.1", "--sd-unit", "0.1", *flags)
    assert code == 2 and message in err


@pytest.mark.parametrize("unit", [1e-200, 1e200])  # the square does not fit in float64
def test_results_do_not_depend_on_the_unit_of_measurement(unit):
    for got, ref in ((sj.contrast([A * unit, B * unit], [-1, 1]), sj.contrast([A, B], [-1, 1])),
                     (sj.welch_anova([A * unit, B * unit, C * unit]), sj.welch_anova([A, B, C])),
                     (sj.units_needed(unit, unit), sj.units_needed(1, 1))):
        for key in {"df", "t", "p", "F", "df2", "units_per_group"} & ref.keys():
            assert got[key] == pytest.approx(ref[key], rel=1e-6)
    assert sj.hedges_g(A * unit, B * unit) == pytest.approx(sj.hedges_g(A, B), rel=1e-9)
    assert sj.permutation_test(A * unit, B * unit) == sj.permutation_test(A, B)
    parts, ref = (sj.variance_parts([[A * u, B * u, C * u]]) for u in (unit, 1.0))
    assert (parts["sd_unit"] / unit, parts["icc"]) == pytest.approx((ref["sd_unit"], ref["icc"]), rel=1e-9)
    x = np.array([1, 2, 4])
    assert sj.straight_line([A * unit, B * unit, C * unit], x * unit) == sj.straight_line([A, B, C], x)


def test_nonfinite_numbers_never_become_a_result():
    for weights in ([-1, math.nan], [-1, math.inf]):
        with pytest.raises(ValueError, match="weight"):
            sj.contrast([A, B], weights)
    with pytest.raises(ValueError, match="finite"):
        sj.straight_line([A, B, C], [1, 2, math.nan])
    with pytest.raises(ValueError, match="left out"):  # the SD of one remaining unit is undefined
        sj.bootstrap_ci(lambda a: jnp.sqrt(((a - a.mean()) ** 2).sum() / (a.shape[0] - 1)), [[1.0, 3.0]], resamples=100)


def test_duplicate_columns_are_refused(tmp_path, capsys):
    path = write(tmp_path / "d.csv", ["a,1,1,10", "a,2,2,30", "b,3,2,20", "b,4,5,90"], header="g,u,y,y")
    code, err = run(capsys, "compare", path, "--value", "y", "--group", "g", "--unit", "u")
    assert code == 2 and "more than once" in err


@pytest.mark.parametrize("unit", ["1e-200", "1e200"])
def test_extreme_units_in_the_commands(tmp_path, capsys, unit):
    plans = [run(capsys, "power", "--effect", u, "--sd-unit", u, "--sd-reading", u, "--readings", 2)[1] for u in ("1", unit)]
    assert plans[0] == plans[1]
    rows = [[f"{x}{e},{x}{k},{x + 0.1 * k * k}" for x in (1, 2, 3) for k in range(3)] for e in ("", unit[1:])]
    one, far = (run(capsys, "compare", write(tmp_path / f"{i}.csv", r), "--value", "y", "--group", "g", "--unit", "u",
                    "--trend", "linear")[1]["trend"] for i, r in enumerate(rows))
    assert far["estimate"] * float(unit) == pytest.approx(one["estimate"], rel=1e-9)
    assert (far["p"], far["p_straight_line"]) == pytest.approx((one["p"], one["p_straight_line"]), rel=1e-6)
    sds = []
    for e in ("", unit[1:]):  # now the measured values
        path = write(tmp_path / "v.csv", [f"{g},{g}{k},{k + 1}{e}" for g in "ab" for k in range(3)])
        _, out = run(capsys, "compare", path, "--value", "y", "--group", "g", "--unit", "u")
        sds.append(out["groups"]["a"]["sd_between_unit_means"])
    assert sds[1] / float(unit) == pytest.approx(sds[0], rel=1e-9)


def test_a_ratio_beyond_float64_is_an_error(tmp_path, capsys):
    path = write(tmp_path / "d.csv", ["a,1,1e-200", "a,2,2e-200", "b,3,1e200", "b,4,2e200"])
    for first in "ab":  # too large one way, rounded to 0 the other way
        code, err = run(capsys, "compare", path, "--value", "y", "--group", "g", "--unit", "u", "--log", "--reference", first)
        assert code == 2 and "ratio" in err


@pytest.mark.parametrize("units", [math.nan, math.inf, 1, 4.5])
def test_power_needs_a_whole_number_of_units(units):
    with pytest.raises(ValueError, match="units"):
        sj.power(1, [units], 1)


def test_missing_unit_labels_are_not_one_specimen(tmp_path, capsys):
    rows = ["Na,1,1", "Na,2,2", "Na,NA,3", "Na,nan,9", "K,3,2", "K,4,4"]
    _, out = run(capsys, "compare", write(tmp_path / "d.csv", rows), "--value", "y", "--group", "g", "--unit", "u")
    assert out["groups"]["Na"]["units"] == 2  # a group called Na is sodium, a unit called NA is missing
    assert any("dropped" in n and "'Na': 2" in n for n in out["notes"])
    rows = ["a,1,1", "a,2,2", "nan,3,2", "nan,4,4"]
    _, out = run(capsys, "compare", write(tmp_path / "e.csv", rows), "--value", "y", "--group", "g", "--unit", "u")
    assert any("look like missing" in n for n in out["notes"])


def test_trend_does_not_depend_on_the_origin(tmp_path, capsys):
    got = []
    for start in (0, 1_700_000_000):
        rows = [f"{start + x},{x}{k},{1e6 + 0.5 * x + 0.1 * k * k}" for x in (0, 1, 3) for k in range(3)]
        _, out = run(capsys, "compare", write(tmp_path / "d.csv", rows), "--value", "y", "--group", "g", "--unit", "u",
                     "--trend", "linear")
        got.append([out["trend"][k] for k in ("estimate", "low", "high", "p_straight_line")])
    assert got[0][0] == pytest.approx(0.5, rel=1e-6)
    assert got[1] == pytest.approx(got[0], rel=1e-6)


def test_pilot_bound_survives_a_zero_variance_component(capsys):
    _, out = run(capsys, "power", "--effect", 0.1, "--sd-unit", 0, "--sd-reading", 0.2, "--readings", 4, "--pilot-units", 6)
    careful = out["if_the_pilot_sd_is_too_small"]
    assert careful["sd_80_percent_upper_bound"] == pytest.approx(0.1 * math.sqrt(5 / stats.chi2.ppf(0.2, 5)))
    assert careful["units_per_group"] > out["units_per_group"]


def test_a_misspelled_design_is_refused():
    rows = [{"g": g, "u": str(u), "y": str(u)} for g in "ab" for u in range(3)]
    with pytest.raises(ValueError, match="design"):
        sj.compare(rows, value="y", group="g", unit="u", design="pair")


@pytest.mark.parametrize("call", [
    lambda n: sj.straight_line([A, B, C], [1, 2, 4], sims=n),
    lambda n: sj.permutation_test(np.arange(30.0), np.arange(30.0) + 1, resamples=n),
    lambda n: sj.bootstrap_ci(jnp.mean, [A], resamples=n),
    lambda n: sj.power(1, [6], 1, sims=n),
])
def test_zero_draws_are_refused(call):
    with pytest.raises(ValueError, match="at least 1"):
        call(0)
    with pytest.raises(ValueError, match="at least 1"):
        call(1.5)


def test_bca_refuses_a_statistic_no_single_unit_moves():
    with pytest.raises(ValueError, match="no single unit"):  # every leave-one-out median is 0
        sj.bootstrap_ci(jnp.median, [[0.0, 0, 0, 0, 1, 2]])
