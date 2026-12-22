"""Tests for experiment-designer's evidence_check.py (Stage 8, 08_evidence.md)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[2] / "plugins" / "research-suite" / "skills" / "experiment-designer"


def _load():
    spec = importlib.util.spec_from_file_location("evidence_check", SKILL / "scripts" / "evidence_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ec = _load()

GOOD = """# Evidence

## Claim-to-evidence matrix

| Claim | Claim type | Evidence required | Supporting evidence | Refuting evidence | Alternative explanations | Minimum meaningful outcome |
|---|---|---|---|---|---|---|
| K1: The gap collapse leads flocculation (hypothesis) | explains | Mechanistic evidence and competing explanations | Gap drops 10x before crossover | No drop above 0.2 within 60 s | Sample aging; instrument drift | Lead time of at least 30 s |
| K2: The method beats the crossover predictor | improves | Comparison with baselines | Higher AUC than G'/G'' predictor | AUC within 0.02 of baseline | Tuned thresholds on test data | AUC gain of 0.05 |

## Design table

| Independent variable or intervention | Dependent variable or metric | Control or baseline | Alternative explanation this control rules out |
|---|---|---|---|
| Volume fraction 0.45 to 0.55 | Gap magnitude vs time; expected 10x drop | G'/G'' crossover predictor | Gap adds no lead time over the standard predictor |
| Bond exchange frozen | Same metric; expected drop below 0.2 | Frozen-kinetics null run | Collapse caused by something other than bond exchange |

## Pilot

A 2 hour simulation at one volume fraction to check the gap amplitude is above the noise floor. A null result moves the effect size to unknown.

## Falsifiability check

### K1

- Refuted if: No drop above 0.2 within 60 s
- Direct: pass, the gap collapse contradicts the claim by itself
- Achievable: pass, 10 ms resolution is available
- Pre-specified: pass, threshold 10x within 30 s
- Distinguishing: pass, the null predicts no collapse

## Weakest assumption
- Assumption: The noise floor is below the predicted gap amplitude.
- Collapses the idea if wrong: yes
- Cheapest test: Run the 2 hour simulation with measured noise.
- Changes direction if resolved: yes
"""

PLAN = """
## Detailed plan

### Instrument capability map
Margins are computed; the capability map rests on an estimate, not a validated prediction.

### Pre-registered metrics
Fixed before data.

### Controls
Positive, negative, null.

### Power analysis
N = 12.

### Risk register
Listed with early signals.
"""


def test_good_artifact_passes():
    assert ec.check(GOOD) == []


def test_good_with_detailed_plan_passes():
    assert ec.check(GOOD + PLAN) == []


def test_detailed_plan_without_estimate_note_fails():
    bad = (GOOD + PLAN).replace("the capability map rests on an estimate, not a validated prediction", "ok")
    assert any("rests on an estimate" in p for p in ec.check(bad))


def test_detailed_plan_missing_subsection_fails():
    bad = (GOOD + PLAN).replace("### Risk register", "### Notes")
    assert any("risk register" in p for p in ec.check(bad))


def test_bad_claim_type():
    bad = GOOD.replace("| explains |", "| proves |")
    assert any("claim type" in p for p in ec.check(bad))


def test_claim_without_refuting_evidence():
    bad = GOOD.replace("No drop above 0.2 within 60 s", "none")
    assert any("refuting evidence" in p for p in ec.check(bad))


def test_claim_without_minimum_meaningful_outcome():
    bad = GOOD.replace("AUC gain of 0.05", "TBD")
    assert any("minimum meaningful outcome" in p for p in ec.check(bad))


def test_named_alternative_without_control_is_a_hole():
    bad = GOOD.replace("| G'/G'' crossover predictor |", "| none |")
    assert any("no control" in p for p in ec.check(bad))


def test_control_without_alternative_is_padding():
    bad = GOOD.replace("| Gap adds no lead time over the standard predictor |", "| |")
    assert any("padding" in p for p in ec.check(bad))


def test_metric_without_effect_size():
    bad = GOOD.replace("Gap magnitude vs time; expected 10x drop", "Gap magnitude vs time")
    assert any("effect size" in p for p in ec.check(bad))


def test_missing_pilot():
    bad = GOOD.replace("## Pilot", "## Notes")
    assert any("Pilot" in p for p in ec.check(bad))


def test_pilot_none_feasible_needs_reason():
    ok = GOOD.replace("A 2 hour simulation", "none feasible, because the apparatus does not exist yet. A 2 hour simulation", 1)
    assert ec.check(ok) == []
    bad = GOOD.split("## Pilot")[0] + "## Pilot\n\nnone feasible\n\n## Falsifiability check" + GOOD.split("## Falsifiability check")[1]
    assert any("because" in p for p in ec.check(bad))


def test_hypothesis_claim_needs_falsifiability_block():
    bad = GOOD.replace("### K1", "### K9")
    assert any("K1" in p and "block" in p for p in ec.check(bad))


def test_failed_falsifiability_property_flagged():
    bad = GOOD.replace("- Direct: pass,", "- Direct: fail,")
    assert any("Direct" in p for p in ec.check(bad))


def test_non_hypothesis_na_ok():
    na = GOOD.replace(" (hypothesis)", "")
    na = na.split("## Falsifiability check")[0] + "## Falsifiability check\n\nn/a, no hypothesis-type claim\n\n## Weakest assumption" + na.split("## Weakest assumption")[1]
    assert ec.check(na) == []


def test_missing_uncertainty_block():
    bad = GOOD.split("## Weakest assumption")[0]
    assert any("Weakest assumption" in p for p in ec.check(bad))


def test_unfilled_template_fails():
    text = (SKILL / "templates" / "evidence_template.md").read_text(encoding="utf-8")
    problems = ec.check(text)
    assert any("unfilled template" in p for p in problems)


def test_cli_exit_codes(tmp_path):
    good = tmp_path / "g.md"
    good.write_text(GOOD, encoding="utf-8")
    bad = tmp_path / "b.md"
    bad.write_text(GOOD.replace("| explains |", "| proves |"), encoding="utf-8")
    assert ec.main(["x", str(good)]) == 0
    assert ec.main(["x", str(bad)]) == 1
    assert ec.main(["x"]) == 2
    assert ec.main(["x", str(tmp_path / "missing.md")]) == 2


@pytest.mark.parametrize("name", ["power_analysis.py", "doe_generator.py"])
def test_kept_scripts_exist(name):
    assert (SKILL / "scripts" / name).exists()


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, SKILL / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(("levels", "k"), [(2, 3), (2, 5), (3, 3)])
def test_fractional_factorial_is_balanced_in_every_pair(levels, k):
    pytest.importorskip("yaml")
    doe = _load_script("doe_generator")
    factors = [{"name": f"x{i}", "type": "continuous", "levels": list(range(levels))} for i in range(k)]
    runs = doe.fractional_factorial(factors, 1 / levels)
    assert len(runs) == levels ** (k - 1)
    for i in range(k):
        for j in range(i):
            pairs = [(r[f"x{i}"], r[f"x{j}"]) for r in runs]
            assert {pairs.count(p) for p in set(pairs)} == {levels ** (k - 3)}
            assert len(set(pairs)) == levels**2
    with pytest.raises(ValueError):
        doe.fractional_factorial(factors, 0.25)


def test_two_sample_n_uses_the_t_distribution():
    pytest.importorskip("scipy")
    pa = _load_script("power_analysis")
    assert [pa.required_n_two_sample(d) for d in (0.5, 1.0, 2.0, 4.0)] == [64, 17, 6, 3]


def test_inline_code_content_is_preserved():
    ticked = GOOD.replace("| explains |", "| `explains` |").replace("| improves |", "| **`improves`** |")
    assert ec.check(ticked) == []
    # inline-code content still counts: an empty-looking `none` cell is still flagged
    assert any("refuting evidence" in p for p in ec.check(GOOD.replace("No drop above 0.2 within 60 s", "`none`")))
    # a code token that looks like a placeholder is content, not an unfilled template hole
    assert ec.check(GOOD.replace("Gap drops 10x before crossover", "`List<int>` gap drops 10x")) == []


@pytest.mark.parametrize("value", ["pass", "pass:", "ok, fine", "yes because it is direct", "pass: ."])
def test_falsifiability_property_needs_pass_with_rationale(value):
    bad = GOOD.replace("- Direct: pass, the gap collapse contradicts the claim by itself", f"- Direct: {value}")
    assert any("'Direct'" in p for p in ec.check(bad))


def test_falsifiability_pass_forms_accepted():
    for good in ("- Direct: pass: the gap collapse contradicts the claim", "- **Direct:** pass, the collapse is observable", "- Direct: `pass: resolved at 10 ms`"):
        text = GOOD.replace("- Direct: pass, the gap collapse contradicts the claim by itself", good)
        assert ec.check(text) == [], good


ARCH_HYP = "# 07\n\n## Central claim\n**ID.** K1\n**Type.** hypothesis\n**Claim.** The gap collapse leads flocculation\n**Refuted if.** No drop above 0.2 within 60 s\n"
ARCH_PROP = ARCH_HYP.replace("hypothesis", "proposition")


def test_architecture_central_hypothesis_row_must_be_tagged() -> None:
    untagged = GOOD.replace("K1: The gap collapse leads flocculation (hypothesis)", "K1: The gap collapse leads flocculation")
    assert ec.check(GOOD, ARCH_HYP) == []
    assert any("central claim K1 is a hypothesis" in p for p in ec.check(untagged, ARCH_HYP))
    assert not any("central claim" in p for p in ec.check(untagged, ARCH_PROP))
    assert ec.check(untagged) == []  # no architecture, no cross-check


def test_tagging_a_different_claim_does_not_satisfy_the_central_claim() -> None:
    other = GOOD.replace("K1: The gap collapse leads flocculation (hypothesis)", "K1: The gap collapse leads flocculation")
    other = other.replace("K2: The method beats the crossover predictor |", "K2: The method beats the crossover predictor (hypothesis) |")
    other = other.replace("### K1", "### K2")
    assert any("central claim K1 is a hypothesis" in p for p in ec.check(other, ARCH_HYP))


def test_duplicate_claim_ids_cannot_bypass_the_central_gate() -> None:
    # central K1 loses its tag; an unrelated aim row takes the id K1 and is tagged; one K1 block remains
    bad = GOOD.replace("K1: The gap collapse leads flocculation (hypothesis)", "K1: The gap collapse leads flocculation")
    bad = bad.replace("K2: The method beats the crossover predictor |", "K1: The method beats the crossover predictor (hypothesis) |")
    out = ec.check(bad, ARCH_HYP)
    assert any("duplicate claim id K1" in p for p in out)
    assert any("central claim K1 is a hypothesis" in p for p in out)
    assert any("duplicate claim id K1" in p for p in ec.check(bad))  # also without an architecture


def test_duplicate_falsifiability_blocks_flagged() -> None:
    dup = GOOD.replace("## Weakest assumption", "### K1\n\n- Direct: pass, again here\n\n## Weakest assumption", 1)
    assert any("more than one '### K1'" in p for p in ec.check(dup))


def test_architecture_must_have_readable_type_and_id() -> None:
    assert any("Type is missing" in p for p in ec.check(GOOD, "# 07\n\n## Overarching objective\nx\n"))
    assert any("Type is missing" in p for p in ec.check(GOOD, ARCH_HYP.replace("hypothesis", "conjecture")))
    assert any("no '**ID.** K<n>'" in p for p in ec.check(GOOD, ARCH_HYP.replace("**ID.** K1\n", "")))
    assert any("central claim K7 has no row" in p for p in ec.check(GOOD, ARCH_HYP.replace("K1", "K7")))


def test_cli_architecture_flag(tmp_path):
    ev, arch = tmp_path / "08.md", tmp_path / "07.md"
    ev.write_text(GOOD.replace(" (hypothesis)", ""), encoding="utf-8")
    arch.write_text(ARCH_HYP, encoding="utf-8")
    assert ec.main(["x", str(ev)]) == 0
    assert ec.main(["x", "--architecture", str(arch), str(ev)]) == 1
    assert ec.main(["x", "--architecture", str(tmp_path / "nope.md"), str(ev)]) == 2


def test_central_row_must_quote_the_07_claim_verbatim() -> None:
    assert ec.check(GOOD, ARCH_HYP) == []
    # same K1 row, different outcome: a 10 ms tail-wait claim turned into a throughput gain
    drift = GOOD.replace("K1: The gap collapse leads flocculation (hypothesis)", "K1: Throughput rises by 20 requests per second (hypothesis)")
    assert any("does not quote the 07 **Claim.** verbatim" in p for p in ec.check(drift, ARCH_HYP))
    # whitespace, case and emphasis do not matter
    loose = GOOD.replace("K1: The gap collapse leads flocculation", "K1: the  **gap collapse**\nleads flocculation.")
    assert ec.check(loose.replace("\nleads", " leads"), ARCH_HYP) == []


def test_refuted_if_needs_one_dedicated_matching_line() -> None:
    line = "- Refuted if: No drop above 0.2 within 60 s\n"
    assert line in GOOD
    # 1. line deleted, text quoted inside another property's rationale
    quoted = GOOD.replace(line, "").replace("pass, the gap collapse contradicts the claim by itself", "pass, refuted if No drop above 0.2 within 60 s")
    assert any("needs a dedicated '- Refuted if:' line" in p for p in ec.check(quoted, ARCH_HYP))
    # 2. duplicate dedicated lines
    dup = GOOD.replace(line, line + line)
    assert any("2 '- Refuted if:' lines" in p for p in ec.check(dup, ARCH_HYP))
    # 3. dedicated line conflicts while the original is quoted elsewhere
    conflict = GOOD.replace(line, "- Refuted if: Throughput gain below 20 rps\n").replace(
        "pass, the gap collapse contradicts the claim by itself", "pass, original was No drop above 0.2 within 60 s")
    assert any("is not the 07 **Refuted if.** text verbatim" in p for p in ec.check(conflict, ARCH_HYP))
    # whitespace, case, emphasis and a trailing period are still fine
    assert ec.check(GOOD.replace(line, "- **Refuted if:** `no drop  above 0.2\n  within 60 s.`\n".replace("\n  within", " within")), ARCH_HYP) == []


def test_falsifiability_block_must_repeat_the_07_refuted_if() -> None:
    drift = GOOD.replace("- Refuted if: No drop above 0.2 within 60 s", "- Refuted if: Throughput gain below 20 rps")
    assert any("is not the 07 **Refuted if.** text verbatim" in p for p in ec.check(drift, ARCH_HYP))
    missing = GOOD.replace("- Refuted if: No drop above 0.2 within 60 s\n", "")
    assert any("dedicated" in p for p in ec.check(missing, ARCH_HYP))
    assert not any("Refuted if:" in p for p in ec.check(missing, ARCH_PROP))  # only hypotheses carry Refuted if


LAND = """# 04
## Pass A: orientation
### Terminology map
| User's word | Community term | Source |
|---|---|---|
| x | y | unverified |

### Standard evaluation methods and baselines
| Method | Judged on | Source |
|---|---|---|
| G'/G'' crossover predictor | lead time | doi:10.1000/x |
| Frozen-kinetics null run | gap magnitude | unverified |
"""
FIFO = LAND.replace("G'/G'' crossover predictor", "matched FIFO").replace("Frozen-kinetics null run", "matched FIFO arrivals")


def test_controls_must_be_stage4_baselines() -> None:
    assert ec.check(GOOD, landscape=LAND) == []
    swapped = GOOD.replace("| G'/G'' crossover predictor |", "| unmatched LIFO from a separate generator |")
    out = ec.check(swapped, landscape=LAND)
    assert any("unmatched LIFO" in p and "not a Stage 4 baseline" in p for p in out)
    assert ec.check(swapped) == []  # no landscape given, nothing to compare


def _in_design(text: str, line: str) -> str:
    return text.replace("\n## Pilot", f"\n{line}\n\n## Pilot", 1)


def test_fifo_to_lifo_replacement_needs_a_declared_reason() -> None:
    base = GOOD.replace("| G'/G'' crossover predictor |", "| unmatched LIFO from a separate generator |").replace("| Frozen-kinetics null run |", "| matched FIFO |")
    assert any("LIFO" in p for p in ec.check(base, landscape=FIFO))
    ok = "Replaced baseline: matched FIFO -> unmatched LIFO: the arrival generator differs so the tail comparison is no longer matched."
    assert not any("not a Stage 4 baseline" in p for p in ec.check(_in_design(base, ok), landscape=FIFO))
    short = "Replaced baseline: matched FIFO -> unmatched LIFO: it was easier."
    assert any("at least 8 words" in p for p in ec.check(_in_design(base, short), landscape=FIFO))
    wrong_old = "Replaced baseline: round robin -> unmatched LIFO: the arrival generator differs so this is a fair comparison here."
    assert any("'round robin' is not a baseline" in p for p in ec.check(_in_design(base, wrong_old), landscape=FIFO))


def test_replaced_baseline_line_must_sit_in_the_design_table_section() -> None:
    base = GOOD.replace("| G'/G'' crossover predictor |", "| unmatched LIFO from a separate generator |").replace("| Frozen-kinetics null run |", "| matched FIFO |")
    ok = "Replaced baseline: matched FIFO -> unmatched LIFO: the arrival generator differs so the tail comparison is no longer matched."
    in_pilot = base.replace("\n## Falsifiability check", f"\n{ok}\n\n## Falsifiability check", 1)  # inside ## Pilot
    out = ec.check(in_pilot, landscape=FIFO)
    assert any("outside '## Design table'" in p for p in out)
    assert any("unmatched LIFO" in p and "not a Stage 4 baseline" in p for p in out)
    assert any("outside '## Design table'" in p for p in ec.check(base + "\n" + ok + "\n", landscape=FIFO))


def test_landscape_without_baselines_is_a_finding() -> None:
    assert any("no rows under" in p for p in ec.check(GOOD, landscape="# 04\n## Pass A: orientation\n"))


def test_cli_landscape_flag(tmp_path):
    ev, land, arch = tmp_path / "08.md", tmp_path / "04.md", tmp_path / "07.md"
    ev.write_text(GOOD, encoding="utf-8")
    land.write_text(LAND, encoding="utf-8")
    arch.write_text(ARCH_HYP, encoding="utf-8")
    assert ec.main(["x", "--architecture", str(arch), "--landscape", str(land), str(ev)]) == 0
    land.write_text(FIFO, encoding="utf-8")
    assert ec.main(["x", "--landscape", str(land), str(ev)]) == 1
    assert ec.main(["x", "--landscape", str(tmp_path / "nope.md"), str(ev)]) == 2


def test_architecture_with_two_central_ids_fails() -> None:
    two = ARCH_HYP.replace("**ID.** K1\n", "**ID.** K1\n**ID.** K2\n")
    assert any("2 '**ID.**' fields" in p for p in ec.check(GOOD, two))
    assert not any("'**ID.**' fields" in p for p in ec.check(GOOD, ARCH_HYP))


def test_every_required_section_subsection_and_field_is_read_exactly_once() -> None:
    """A conflicting duplicate of anything the checker reads must be a finding."""
    good = GOOD + PLAN
    assert ec.check(good, ARCH_HYP, LAND) == []
    for name in ec.SECTIONS:
        out = ec.check(good + f"\n## {name}\nA conflicting second version.\n", ARCH_HYP, LAND)
        assert any(f"duplicate section '## {name}'" in p for p in out), name
    for name in ec.CENTRAL_FIELDS:
        dup = ARCH_HYP + f"**{name}.** K2 conflicting second value\n"
        assert any(f"has 2 '**{name}.**' fields" in p for p in ec.check(good, dup)), name
    assert any("duplicate section '## Central claim'" in p for p in ec.check(good, ARCH_HYP + "\n## Central claim\n**Type.** proposition\n"))
    for prop in ec.PROPERTIES:
        dup = good.replace("\n- Refuted if: No drop above 0.2 within 60 s\n", f"\n- Refuted if: No drop above 0.2 within 60 s\n- {prop}: fail, conflicting duplicate\n", 1)
        assert any(f"more than one '- {prop}:' line" in p for p in ec.check(dup, ARCH_HYP)), prop
    for name in ec.PLAN_SECTIONS:
        dup = good + f"\n### {name} again\n"
        assert any(f"more than one '### ... {name}'" in p for p in ec.check(dup)), name
    # tables read from the matrix, design and landscape files
    second_table = "\n| Claim | Claim type | Evidence required | Supporting evidence | Refuting evidence | Alternative explanations | Minimum meaningful outcome |\n|---|---|---|---|---|---|---|\n| K9: x | improves | a | b | c | d | e |\n"
    assert any("'## Claim-to-evidence matrix' has more than one table" in p for p in ec.check(good.replace("\n## Design table", second_table + "\n## Design table", 1)))
    assert any("'## Design table' has more than one table" in p for p in ec.check(good.replace("\n## Pilot", "\n| a | b | c | d |\n|---|---|---|---|\n\n## Pilot", 1)))
    assert any("more than one '### Standard evaluation" in p for p in ec.check(good, landscape=LAND + "\n### Standard evaluation methods and baselines\n| Method |\n|---|\n| x |\n"))


def test_comments_and_fences_do_not_satisfy_declarations() -> None:
    fenced_k1 = GOOD.replace("### K1\n", "```\n### K1\n").replace("\n## Weakest assumption", "\n```\n\n## Weakest assumption", 1)
    assert any("K1" in p and "no '### K1'" in p for p in ec.check(fenced_k1)), "a falsifiability block in a fence is an example"
    commented = GOOD.replace("## Pilot", "<!--\n## Pilot", 1).replace("## Falsifiability check", "-->\n## Falsifiability check", 1)
    assert any("missing '## Pilot'" in p for p in ec.check(commented))
    arch_example = "# 07\n\n```\n## Central claim\n**ID.** K1\n**Type.** hypothesis\n**Claim.** x\n```\n"
    assert any("Type is missing" in p for p in ec.check(GOOD, arch_example))
    fenced_land = "## Pass A\n```\n### Standard evaluation methods and baselines\n| Method | Judged on | Source |\n|---|---|---|\n| matched FIFO | x | y |\n```\n"
    assert any("no rows under" in p for p in ec.check(GOOD, landscape=fenced_land))


def test_unterminated_comment_or_fence_is_reported() -> None:
    assert any("this file: an HTML comment is never closed" in p for p in ec.check(GOOD + "\n<!-- never closed\n"))
    assert any("this file: a fenced code block is never closed" in p for p in ec.check(GOOD + "\n```\n"))
    assert any("07_architecture.md: a fenced code block is never closed" in p for p in ec.check(GOOD, ARCH_HYP + "\n```\nx\n"))
    assert any("04_landscape.md: an HTML comment is never closed" in p for p in ec.check(GOOD, landscape=LAND + "<!-- x"))
