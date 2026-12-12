"""spark_check.py: structure checks for 01_primitives.md, 02_map.md and 03_candidates.md."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).parent.parent.parent / "plugins" / "research-suite" / "skills" / "spark-articulator"
SCRIPT = SKILL / "scripts" / "spark_check.py"
_spec = importlib.util.spec_from_file_location("spark_check", SCRIPT)
assert _spec and _spec.loader
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)

P1 = """# 01
## Fragments
| ID | Fragment | Category | Status |
|---|---|---|---|
| F1 | the signal drifts after day 3 | Observation | observation |
| F2 | maybe the sensor ages | Mechanism | speculation |
| F3 | everyone assumes the drift is thermal | Assumption | fact |
| F4 | the heated run shows no drift | Contradiction | observation |
| F5 | I have 2 years of logs | Resource | fact |
| F6 | calibration is not working | Problem | inference |
| F7 | a cheap correction might exist | Opportunity | speculation |
| F8 | I do not know the sensor batch | Unknown | fact |

## Empty categories
none

## Most consequential unknown
Whether the drift is the sensor or the sample.
"""

P2 = """# 02
## Relations
| From | Relation | To | Why |
|---|---|---|---|
| F2 | causal | F1 | aging would explain the drift |
| F3 | contradicts | F4 | thermal drift should appear when heated |
| F5 | complements | F1 | the logs can date the onset |

## Anomalies and tensions
- [conflicting assumption] thermal drift (F3) versus the heated run (F4)
- [missing mechanism] nothing explains F1 except F2

## Directions
- D1: test the sensor-aging account. Grew from: causal F2 to F1.
- D2: drop the thermal assumption. Grew from: contradicts F3 and F4.
- D3: reuse the logs (F5) to date the onset. Grew from: complements F5 and F1.
"""


def _card(n: int, op: str, extra: str = "", fid: str = "F1") -> str:
    return (
        f"### C{n}: idea {n}{extra}\n\n**Operation.** {op}\n**Problem.** p{n}\n**Insight.** i{n}\n"
        f"**Contribution.** c{n}\n**Evidence required.** e{n}\n**Greatest uncertainty.** u{n}\n**Fragments.** {fid}, F2\n\n"
    )


OPS = ["Challenge", "Explain", "Reframe", "Predict", "Challenge"]


def p3(ops: list[str] = OPS, unconventional: bool = True, note: str = "C1 looks most promising.") -> str:
    cards = "".join(_card(i + 1, op, " (unconventional)" if unconventional and i == 0 else "") for i, op in enumerate(ops))
    return f"# 03\n\n{cards}## Portfolio note\n\n{note}\n"


def has(problems: list[str], needle: str) -> bool:
    return any(needle in p for p in problems)


def test_good_artifacts_pass():
    assert sc.check(P1, 1) == []
    assert sc.check(P2, 2) == []
    assert sc.check(P2, 2, P1) == []
    assert sc.check(p3(), 3) == []
    assert sc.check(p3(), 3, P1) == []


def test_unknown_stage():
    assert has(sc.check(P1, 4), "unknown stage")


@pytest.mark.parametrize("stage,text", [(1, P1), (2, P2), (3, p3())])
def test_missing_headings_flagged(stage, text):
    for line in [ln for ln in text.splitlines() if ln.startswith("## ")]:
        assert has(sc.check(text.replace(line, "## Renamed"), stage), "missing '## ")


def test_stage1_enum_violations():
    assert has(sc.check(P1.replace("| Observation |", "| Notes |"), 1), "category 'Notes'")
    assert has(sc.check(P1.replace("| fact |", "| certain |"), 1), "status 'certain'")
    assert has(sc.check(P1.replace("F2 |", "F1 |"), 1), "duplicate ID F1")


def test_stage1_empty_categories_consistency():
    dropped = P1.replace("| F8 | I do not know the sensor batch | Unknown | fact |\n", "")
    assert has(sc.check(dropped, 1), "says none but Unknown")
    listed = dropped.replace("none\n", "- Unknown: no open question, so the idea is untested\n")
    assert sc.check(listed, 1) == []
    assert has(sc.check(P1.replace("none\n", "- Mechanism: nothing\n"), 1), "Mechanism is listed but has a fragment")


def test_stage1_unknown_must_be_one_line():
    assert has(sc.check(P1.replace("Whether the drift", "Line.\nWhether the drift"), 1), "exactly one")


def test_stage2_relation_enum_and_tags():
    assert has(sc.check(P2.replace("| causal |", "| leads to |"), 2), "relation 'leads to'")
    assert has(sc.check(P2.replace("[missing mechanism]", "[idea]"), 2), "lacks a tag")
    assert has(sc.check(P2.replace("F3 | contradicts | F4", "F3 | contradicts | Q4"), 2), "must be an F-id")


def test_stage2_directions():
    assert has(sc.check(P2.replace("- D3:", "- X3:"), 2), "found 2, expected 3")
    assert has(sc.check(P2.replace("causal F2 to F1", "somewhere"), 2), "D1 cites no F-id")
    assert has(sc.check(P2.replace("Grew from: complements F5 and F1", "From F5 and F1"), 2), "D3 names no relation type")


def test_stage2_malformed_endpoint_is_a_finding_not_a_crash():
    bad = P2.replace("F3 | contradicts | F4", "F3 | contradicts | X")
    assert has(sc.check(bad, 2, P1), "must be an F-id")
    assert has(sc.check(P2.replace("| F2 | causal | F1 |", "| X | causal | F1 |"), 2, P1), "must be an F-id")


def test_stage2_direction_ids_unique_and_relations_exist():
    assert has(sc.check(P2.replace("- D3:", "- D2:"), 2), "duplicate direction id D2")
    assert has(sc.check(P2.replace("- D3:", "- D2:"), 2), "found 2, expected 3")
    # F5 and F1 are cited, but no Relations row links them
    no_row = P2.replace("| F5 | complements | F1 | the logs can date the onset |\n", "")
    assert has(sc.check(no_row, 2), "D3 must cite a row")
    # the cited relation type must be the row's type
    assert has(sc.check(P2.replace("Grew from: complements F5", "Grew from: causal F5"), 2), "D3 must cite a row")


def test_stage2_directed_relation_order_matters():
    assert has(sc.check(P2.replace("causal F2 to F1", "causal F1 to F2"), 2), "D1 must cite a row")
    assert has(sc.check(P2.replace("causal F2 to F1", "causal F2 and F1"), 2), "D1 must cite a row")
    # symmetric relations may be cited in either order
    assert sc.check(P2.replace("contradicts F3 and F4", "contradicts F4 and F3"), 2) == []
    assert sc.check(P2.replace("causal F2 to F1", "causal F2 \u2192 F1"), 2) == []


def test_unresolved_fids_flagged():
    assert has(sc.check(P2.replace("F3 | contradicts | F4", "F3 | contradicts | F9"), 2, P1), "F9 does not resolve")
    assert has(sc.check(P2.replace("reuse the logs (F5)", "reuse the logs (F12)"), 2, P1), "F12 does not resolve")
    assert has(sc.check(p3().replace("F1, F2", "F1, F77", 1), 3, P1), "F77 does not resolve")
    assert not has(sc.check(P2.replace("F3 | contradicts | F4", "F3 | contradicts | F9"), 2), "does not resolve")


def test_stage2_needs_cross_category_relation():
    same = P1.replace("| F4 | the heated run shows no drift | Contradiction", "| F4 | the heated run shows no drift | Assumption")
    only_same = P2.replace("| F2 | causal | F1 |", "| F3 | causal | F4 |").replace("| F3 | contradicts | F4 |", "| F4 | contradicts | F3 |")
    only_same = only_same.replace("| F5 | complements | F1 | the logs can date the onset |\n", "| F3 | complements | F4 | same group |\n")
    assert has(sc.check(only_same, 2, same), "two different categories")


def test_stage3_operations_and_card_count():
    assert has(sc.check(p3(["Challenge", "Explain", "Reframe", "Challenge", "Explain"]), 3), "3 distinct")
    assert has(sc.check(p3(["Challenge", "Explain", "Reframe"]), 3), "found 3, expected 5 to 10")
    assert has(sc.check(p3(["Challenge"] * 11), 3), "found 11")
    assert has(sc.check(p3(["Explain", "Extend", "Predict", "Transfer", "Simplify"]), 3), "no Challenge or Reframe")
    assert has(sc.check(p3(["Brainstorm", "Explain", "Reframe", "Predict", "Extend"]), 3), "operation 'Brainstorm'")


def test_stage3_card_fields_and_markers():
    assert has(sc.check(p3(unconventional=False), 3), "(unconventional)")
    assert has(sc.check(p3().replace("**Insight.** i2\n", "", 1), 3), "C2: missing field **Insight.**")
    assert has(sc.check(p3().replace("**Problem.** p3", "**Problem.**", 1), 3), "C3: field **Problem.** is empty")
    assert has(sc.check(p3().replace("**Fragments.** F1, F2", "**Fragments.** none", 1), 3), "cites no F-id")
    assert has(sc.check(p3(note=""), 3), "Portfolio note: empty")


def test_unfilled_templates_fail():
    for stage, name in [(1, "01_primitives.md"), (2, "02_map.md"), (3, "03_candidates.md")]:
        problems = sc.check((SKILL / "templates" / name).read_text(), stage)
        assert has(problems, "unfilled template placeholder"), name
        assert not has(problems, "missing '## "), name  # headings in templates match the contract


def test_comments_and_comparison_signs_are_not_placeholders():
    assert sc.check("<!-- <hint> -->\n" + P1.replace("the signal drifts", "x < 3 and y > 2: the signal drifts"), 1) == []
    assert has(sc.check(P1.replace("F1 |", "F1 | TBD", 1), 1), "TBD")


def test_cli_exit_codes(tmp_path):
    def run(*args: str) -> int:
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False).returncode

    good, bad, prim = tmp_path / "02.md", tmp_path / "bad.md", tmp_path / "01.md"
    good.write_text(P2)
    bad.write_text("# empty")
    prim.write_text(P1)
    assert run("--stage", "2", str(good), "--primitives", str(prim)) == 0
    assert run("--stage", "2", str(bad)) == 1
    crash = tmp_path / "x.md"
    crash.write_text(P2.replace("F3 | contradicts | F4", "F3 | contradicts | X"))
    assert run("--stage", "2", str(crash), "--primitives", str(prim)) == 1
    assert run("--stage", "2", str(tmp_path / "nope.md")) == 2
    assert run("--stage", "9", str(good)) == 2
    assert run(str(good)) == 2


def test_stage3_direction_cited_in_fragments_must_exist_in_the_map():
    with_d = p3().replace("**Fragments.** F1, F2", "**Fragments.** F1, F2; D2", 1)
    assert sc.check(with_d, 3, P1, P2) == []
    ghost = p3().replace("**Fragments.** F1, F2", "**Fragments.** F1, F2; D99", 1)
    assert has(sc.check(ghost, 3, P1, P2), "C1 Fragments: D99 is not a direction")
    assert not has(sc.check(ghost, 3, P1), "D99")  # no map given, nothing to resolve against
    assert sc.check(p3(), 3, P1, P2) == []  # cards need not cite a direction


def test_cli_map_flag(tmp_path):
    cands, prim, dmap = tmp_path / "03.md", tmp_path / "01.md", tmp_path / "02.md"
    cands.write_text(p3().replace("**Fragments.** F1, F2", "**Fragments.** F1, F2; D99", 1))
    prim.write_text(P1)
    dmap.write_text(P2)
    def run(*args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False).returncode
    assert run("--stage", "3", str(cands), "--primitives", str(prim)) == 0
    assert run("--stage", "3", str(cands), "--primitives", str(prim), "--map", str(dmap)) == 1


def test_every_required_section_table_and_field_is_read_exactly_once():
    """A conflicting duplicate of anything the checker reads must be a finding."""
    for stage, text in [(1, P1), (2, P2), (3, p3())]:
        assert sc.check(text, stage, P1, P2) == []
        for name in sc.STAGE_SECTIONS[stage]:
            out = sc.check(text + f"\n## {name}\nA conflicting second version.\n", stage, P1, P2)
            assert has(out, f"duplicate section '## {name}'"), (stage, name)
    # a second table inside a table section
    extra_frag = P1.replace("\n## Empty categories", "\n| ID | Fragment | Category | Status |\n|---|---|---|---|\n| F9 | x | Problem | fact |\n\n## Empty categories")
    assert has(sc.check(extra_frag, 1), "Fragments: more than one table")
    extra_rel = P2.replace("\n## Anomalies", "\n| From | Relation | To | Why |\n|---|---|---|---|\n| F1 | causal | F3 | x |\n\n## Anomalies")
    assert has(sc.check(extra_rel, 2), "Relations: more than one table")
    # every card field, duplicated with a conflicting value
    for field in sc.CARD_FIELDS:
        dup = p3().replace(f"**{field}.**", f"**{field}.** conflicting second value\n**{field}.**", 1)
        assert has(sc.check(dup, 3), f"C1: duplicate field **{field}.**"), field
    # the other stages' files this script reads
    assert has(sc.check(P2, 2, P1 + "\n## Fragments\n| F9 | x | Problem | fact |\n"), "primitives: duplicate section '## Fragments'")
    assert has(sc.check(P2, 2, P1.replace("| F2 |", "| F1 |", 1)), "primitives: duplicate fragment id F1")
    assert has(sc.check(p3(), 3, P1, P2 + "\n## Directions\n- D1: again\n"), "map: duplicate section '## Directions'")


def test_comments_and_fences_do_not_satisfy_declarations():
    # Stage 3: the card headings exist only inside a fenced example
    fenced = "# 03\n\n```\n" + p3().split("## Portfolio note")[0] + "```\n\n## Portfolio note\n\nC1 looks most promising.\n"
    assert has(sc.check(fenced, 3), "found 0, expected 5 to 10")
    commented = P1.replace("## Fragments", "<!--\n## Fragments").replace("## Empty categories", "-->\n## Empty categories")
    assert has(sc.check(commented, 1), "missing '## Fragments'")
    # cross-artifact reads: fragments and directions only in fences or comments
    assert has(sc.check(P2, 2, "```\n" + P1 + "```\n"), "no fragments found")
    assert has(sc.check(p3().replace("**Fragments.** F1, F2", "**Fragments.** F1, F2; D1", 1), 3, P1, "<!--\n" + P2 + "-->\n"), "D1 is not a direction")


def test_unterminated_comment_or_fence_is_reported():
    assert has(sc.check(P1 + "\n<!-- open", 1), "this file: an HTML comment is never closed")
    assert has(sc.check(P1 + "\n```\n", 1), "this file: a fenced code block is never closed")
    assert has(sc.check(P2, 2, P1 + "\n```\nx", None), "primitives: a fenced code block is never closed")
    assert has(sc.check(p3(), 3, P1, P2 + "\n<!-- x"), "map: an HTML comment is never closed")
