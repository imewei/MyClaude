"""Tests for premortem-critique's review_check.py (Stage 9 gate)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SKILLS = Path(__file__).resolve().parents[2] / "plugins" / "research-suite" / "skills"
SCRIPT = SKILLS / "premortem-critique" / "scripts" / "review_check.py"
TEMPLATE = SKILLS / "premortem-critique" / "templates" / "review_template.md"

_spec = importlib.util.spec_from_file_location("review_check", SCRIPT)
assert _spec is not None and _spec.loader is not None
rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rc)

ROWS = {
    "Domain expert": ("The limitation in 06 section 2 affects few users.", "minor", "scope change: state it as motivation only"),
    "Novelty skeptic": ("A 2025 simulation study reports the collapse (UNVERIFIED).", "fatal", "loop-back to stage 4: rerun Pass B"),
    "Theorist": ("The closure may absorb a missing term.", "major", "validation step: out-of-distribution test"),
    "Methodologist": ("Beam heating mimics the collapse.", "major", "validation step: dark control"),
    "Statistician": ("Saturation near the transition.", "major", "validation step: attenuator sweep"),
    "Feasibility reviewer": ("Two beamtimes are needed.", "minor", "accepted risk"),
    "Funding reviewer": ("Why now is thin.", "minor", "scope change: cite sensor availability"),
    "Impact reviewer": ("Adoption path unclear.", "minor", "accepted risk"),
}


def build(rows: dict[str, tuple[str, str, str]] | None = None, fatal: str = "none unresolved", loopbacks: str | None = None) -> str:
    rows = ROWS if rows is None else rows
    table = "\n".join(f"| {p} | {o} | {s} | {r} |" for p, (o, s, r) in rows.items())
    if loopbacks is None:
        loopbacks = "- done: Stage 4, 04_landscape.md: reran Pass B with the simulation as closest work; narrowed the claim in 07_architecture.md"
    return f"""# Stage 9

Reviewed artifacts: 01_primitives.md through 08_evidence.md.

Primary idea: C1 idea one.

## Reviewer perspectives

| Perspective | Objection | Severity | Resolution |
|---|---|---|---|
{table}

## Fatal flaws

{fatal}

## Loop-backs

{loopbacks}

## Premortem

### Narrative

{" ".join(["In month three the measured gap shifted by 0.3 against a predicted 1.5 and we blamed the volume fraction."] * 5)}

### Clusters

| Cluster | Root cause | Cheapest early signal | Change made |
|---|---|---|---|
| Underconstrained prediction | theoretical error | observable below half of predicted by month 4 | theory review milestone in 08_evidence.md |
| Unvalidated closure | measurement artifact | out-of-distribution failure in month 2 | pilot row added |

## Kill switch

Freeze bond exchange at a Deborah number near 1; if the gap still collapses the mechanism is wrong.

## Bottleneck route

- Aim 1: if XPCS cannot reach 10 ms, pivot to bulk oscillatory rheology, which relaxes spatially resolved dynamics.

## Decision

- Decision: Refine
- Highest-priority uncertainty: whether the closure generalizes
- Next action: run the out-of-distribution test

## Weakest assumption
- Assumption: the closure generalizes to real data.
- Collapses the idea if wrong: yes
- Cheapest test: held-out regime run.
- Changes direction if resolved: yes
"""


def test_good_passes():
    assert rc.check(build()) == []


def test_missing_perspective():
    rows = {k: v for k, v in ROWS.items() if k != "Statistician"}
    problems = rc.check(build(rows))
    assert any("missing perspective: statistician" in p for p in problems)


def test_duplicate_perspective():
    text = build().replace("| Funding reviewer |", "| Theorist |", 1)
    problems = rc.check(text)
    assert any("theorist" in p and "2 times" in p for p in problems)
    assert any("missing perspective: funding reviewer" in p for p in problems)


def test_fatal_marked_accepted_risk():
    rows = dict(ROWS)
    rows["Novelty skeptic"] = ("Already done.", "fatal", "accepted risk")
    problems = rc.check(build(rows))
    assert any("cannot be an accepted risk" in p for p in problems)


def test_unresolved_fatal_without_loopback_target():
    problems = rc.check(build(fatal="The novelty objection is still open."))
    assert any("neither 'none unresolved' nor a bullet" in p for p in problems)


OPEN_FLAW = "- loop-back to stage 4: prior simulation not yet cited"


def test_open_fatal_flaw_is_structurally_valid_but_fails_gate():
    text = build(fatal=OPEN_FLAW)
    assert rc.check(text) == []
    assert any(p.startswith("gate:") and "fatal flaw" in p for p in rc.gate_problems(text))


def test_sentinel_with_trailing_text_is_a_finding():
    text = build(fatal="none unresolved\nOne flaw still open: loop-back to stage 4")
    assert any("exactly 'none unresolved'" in p for p in rc.check(text))
    assert rc.gate_problems(text)
    assert rc.check(build(fatal="none unresolved: but see the novelty row"))


def test_sentinel_accepts_trailing_period_and_passes_gate():
    assert rc.gate_problems(build(fatal="None unresolved.")) == []


def test_fatal_bullets_each_need_loopback_target():
    text = build(fatal=OPEN_FLAW + "\n- the closure is wrong")
    assert any("closure is wrong" in p for p in rc.check(text))
    assert any("loop-back to stage N" in p for p in rc.check(build(fatal="- loop-back to stage 9: x")))


@pytest.mark.parametrize("decision", ["Pivot", "Abandon"])
def test_pivot_and_abandon_are_valid_but_fail_gate(decision: str):
    text = build().replace("Decision: Refine", f"Decision: {decision}")
    assert rc.check(text) == []
    assert any(p.startswith("gate:") and decision in p for p in rc.gate_problems(text))


def test_proceed_with_open_flaw_is_structural_finding():
    text = build(fatal=OPEN_FLAW).replace("Decision: Refine", "Decision: Proceed")
    assert any("contradicts" in p for p in rc.check(text))


def test_refine_and_proceed_pass_gate_when_resolved():
    assert rc.gate_problems(build()) == []
    assert rc.gate_problems(build().replace("Decision: Refine", "Decision: Proceed")) == []


def test_duplicate_decision_line_is_a_finding_in_both_modes():
    for second in ("Abandon", "Proceed"):
        text = build().replace("- Decision: Refine", f"- Decision: Proceed\n- Decision: {second}")
        assert any("more than one" in p for p in rc.check(text))
        assert any("more than one" in p for p in rc.gate_problems(text))


def test_pending_loopback_is_saveable_but_fails_gate():
    pending = "- pending: Stage 4, 04_landscape.md: not yet changed"
    text = build(loopbacks=pending)
    assert rc.check(text) == []
    assert any(p.startswith("gate:") and "pending" in p for p in rc.gate_problems(text))
    done = build(loopbacks=pending.replace("pending", "done"))
    assert rc.gate_problems(done) == []


def test_untyped_loopback_record_is_rejected():
    for bad in (
        "- Stage 4, 04_landscape.md: reran Pass B",
        "- 04_landscape.md: pending, not yet changed",
        "- done: Stage 4, 05_selection.md: wrong file for the stage",
        "- done: Stage 4, 04_landscape.md:",
    ):
        assert any("Loop-backs" in p for p in rc.check(build(loopbacks=bad))), bad


def test_loopback_record_missing_for_target_stage():
    text = build(loopbacks="- done: Stage 5, 05_selection.md: swapped the primary")
    assert any("no record for the artifact of stage 4" in p for p in rc.check(text))


def arch(*aims: int) -> str:
    rows = "\n".join(f"| Aim {n} | purpose | q | h | m | d | s | l | a |" for n in aims)
    return f"# 07\n\n## Aims\n| Aim | Purpose | Question | Hypothesis | Method | Data | Success | Limits | Alternative |\n|---|---|---|---|---|---|---|---|---|\n{rows}\n\n## Next\n"


TWO_AIMS = build().replace(
    "\n\n## Decision",
    "\n- Aim 2: if the closure fails, pivot to a lookup table, which relaxes generality.\n\n## Decision",
    1,
)


def test_aim_coverage_exact_match_passes():
    assert rc.check(build(), arch(1)) == []
    assert rc.check(TWO_AIMS, arch(1, 2)) == []


def test_review_covering_only_aim_99_fails():
    text = build().replace("- Aim 1:", "- Aim 99:")
    problems = rc.check(text, arch(1, 2, 3))
    assert any("does not cover Aim 1" in p for p in problems)
    assert any("does not cover Aim 3" in p for p in problems)
    assert any("Aim 99, which 07_architecture.md does not have" in p for p in problems)


def test_missing_and_extra_aim_each_fail_alone():
    assert any("does not cover Aim 2" in p for p in rc.check(build(), arch(1, 2)))
    assert any("covers Aim 2, which" in p for p in rc.check(TWO_AIMS, arch(1)))


def test_architecture_without_aims_is_a_finding():
    assert any("no 'Aim N' rows" in p for p in rc.check(build(), "# 07\n"))


SELECTION = "# 05\n\n## Portfolio\n**Primary.** C1\n**Backup 1.** C2\n"
UNCERTAINTY = "whether the closure generalizes"
STATE_OK = (
    "schema: 2\nidea_slug: demo\ncurrent_stage: 9\nstages_completed: [1, 2, 3, 4, 5, 6, 7, 8, 9]\n"
    f"core_complete: false\nprimary_idea: C1\nstale: []\ntracks: {{theory: pending, prototype: pending}}\n"
    f'top_uncertainty: "{UNCERTAINTY}"\nlast_updated: 2026-04-18T14:22:00\noverrides:\n  - "Stage 4 read 4 sources"\n'
)


def gate(state: str, ws: Path, text: str | None = None, selection: str | None = SELECTION) -> list[str]:
    return rc.gate_problems(text or build(), state=state, selection=selection, workspace=ws)


def test_gate_state_ok_and_message_names_what_was_checked(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    review, a, st = tmp_path / "09_review.md", tmp_path / "07.md", tmp_path / "_state.yaml"
    review.write_text(build(), encoding="utf-8")
    a.write_text(arch(1), encoding="utf-8")
    st.write_text(STATE_OK, encoding="utf-8")
    assert rc.main(["rc", "--gate", str(review)]) == 0
    assert "NOT checked" in capsys.readouterr().out
    assert rc.main(["rc", "--gate", "--architecture", str(a), "--state", str(st), str(review)]) == 0
    out = capsys.readouterr().out
    assert "review + 07 aim coverage + _state.yaml" in out and "primary_idea vs 05" in out and "NOT checked" in out
    sel = tmp_path / "05.md"
    sel.write_text(SELECTION, encoding="utf-8")
    full = ["rc", "--gate", "--architecture", str(a), "--selection", str(sel), "--state", str(st), str(review)]
    assert rc.main(full) == 0
    out = capsys.readouterr().out
    assert "review + 07 aim coverage + 05 primary + _state.yaml" in out and "NOT checked" not in out
    assert rc.main(["rc", "--architecture", str(a), str(review)]) == 0
    a.write_text(arch(1, 2), encoding="utf-8")
    assert rc.main(["rc", "--architecture", str(a), str(review)]) == 1
    assert rc.main(["rc", "--state", str(st), str(review)]) == 2
    assert rc.main(["rc", "--gate", "--state", str(tmp_path / "none.yaml"), str(review)]) == 2


def test_good_state_passes_the_gate(tmp_path: Path):
    assert gate(STATE_OK, tmp_path) == []


def swap(old: str, new: str) -> str:
    assert old in STATE_OK, old
    return STATE_OK.replace(old, new)


BAD_STATES = {
    "non-empty stale flow": (swap("stale: []", "stale: [06, 07, 08]"), "'stale' is not empty"),
    "non-empty stale block": (swap("stale: []", "stale:\n  - 04\n  - 05"), "'stale' is not empty"),
    "quoted stale key": (swap("stale: []", '"stale": ["06"]'), "'stale' is not empty"),
    "stale null": (swap("stale: []", "stale:"), "'stale' must be a list"),
    "stale absent": (swap("stale: []\n", ""), "'stale' must be present"),
    "eight stages": (swap("[1, 2, 3, 4, 5, 6, 7, 8, 9]", "[1, 2, 3, 4, 5, 6, 7, 8]"), "exactly 1-9"),
    "repeated stage": (swap("[1, 2, 3, 4, 5, 6, 7, 8, 9]", "[1, 2, 3, 4, 5, 6, 7, 8, 9, 9]"), "exactly 1-9"),
    "stage 10": (swap("[1, 2, 3, 4, 5, 6, 7, 8, 9]", "[1, 2, 3, 4, 5, 6, 7, 8, 10]"), "exactly 1-9"),
    "quoted stages": (swap("[1, 2, 3, 4, 5, 6, 7, 8, 9]", '["1", 2, 3, 4, 5, 6, 7, 8, 9]'), "list of stage numbers"),
    "missing schema": (swap("schema: 2\n", ""), "'schema'"),
    "schema 2.5": (swap("schema: 2", "schema: 2.5"), "'schema'"),
    "schema 2.0": (swap("schema: 2", "schema: 2.0"), "'schema'"),
    "schema quoted": (swap("schema: 2", 'schema: "2"'), "'schema'"),
    "empty slug": (swap("idea_slug: demo", 'idea_slug: ""'), "'idea_slug'"),
    "current_stage 4": (swap("current_stage: 9", "current_stage: 4"), "'current_stage' must be 9"),
    "primary C2": (swap("primary_idea: C1", "primary_idea: C2"), "differs from the Stage 5 primary"),
    "primary pending": (swap("primary_idea: C1", "primary_idea: pending"), "exactly one candidate id"),
    "primary two ids": (swap("primary_idea: C1", 'primary_idea: "C1 and C2"'), "exactly one candidate id"),
    "core_complete string": (swap("core_complete: false", 'core_complete: "no"'), "'core_complete' must be true or false"),
    "core_complete true without draft": (swap("core_complete: false", "core_complete: true"), "proposal_draft.md"),
    "tracks list": (swap("tracks: {theory: pending, prototype: pending}", "tracks: [theory]"), "'tracks' must be a mapping"),
    "tracks unknown key": (swap("prototype: pending", "extra: pending"), "unknown key 'extra'"),
    "tracks unknown status": (swap("theory: pending", "theory: finished"), "'tracks.theory'"),
    "tracks skipped without reason": (swap("theory: pending", "theory: skipped"), "'tracks.theory'"),
    "theory done without files": (swap("theory: pending", "theory: done"), "T1_theory.md is missing"),
    "prototype done without files": (swap("prototype: pending", "prototype: done"), "T3_prototype.md is missing"),
    "overrides scalar": (swap("overrides:\n  - \"Stage 4 read 4 sources\"\n", "overrides: none\n"), "'overrides' must be a list"),
    "bad last_updated": (swap("2026-04-18T14:22:00", "yesterday"), "'last_updated'"),
    "empty top_uncertainty": (swap(f'top_uncertainty: "{UNCERTAINTY}"', 'top_uncertainty: ""'), "'top_uncertainty'"),
    "other top_uncertainty": (swap(UNCERTAINTY, "something else entirely"), "differs from the Stage 9 review"),
    "duplicate key": (STATE_OK + "stale: []\n", "duplicate top-level key 'stale'"),
    "unsupported syntax": (STATE_OK + "extra: |\n  text\n", "unsupported YAML construct"),
}


@pytest.mark.parametrize("name", list(BAD_STATES))
def test_gate_rejects_state_that_blocks_assembly(tmp_path: Path, name: str):
    state, needle = BAD_STATES[name]
    problems = gate(state, tmp_path)
    assert any(needle in p for p in problems), problems
    assert all(p.startswith("gate:") for p in problems)


def test_prototype_done_needs_t3_code_and_t2(tmp_path: Path):
    state = swap("prototype: pending", "prototype: done")
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "T3_prototype.md").write_text("x\n", encoding="utf-8")
    problems = gate(state, tmp_path)
    assert any("code/ is missing or empty" in p for p in problems) and any("T2_formalism.tex" in p for p in problems)
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "run.py").write_text("x\n", encoding="utf-8")
    (tmp_path / "artifacts" / "T2_formalism.tex").write_text("x\n", encoding="utf-8")
    assert gate(state, tmp_path) == []
    theory = swap("theory: pending", "theory: done")
    assert any("T1_theory.md" in p for p in gate(theory, tmp_path))
    (tmp_path / "artifacts" / "T1_theory.md").write_text("x\n", encoding="utf-8")
    assert gate(theory, tmp_path) == []


def test_core_complete_true_with_draft_and_skipped_tracks_pass(tmp_path: Path):
    state = swap("core_complete: false", "core_complete: true").replace("{theory: pending, prototype: pending}", "{theory: skipped (no time, sorry), prototype: pending}")
    (tmp_path / "proposal_draft.md").write_text("x\n", encoding="utf-8")
    assert gate(state, tmp_path) == []


def test_loader_accepts_the_documented_subset(tmp_path: Path):
    block = (
        '"schema": 2  # nine stages\n\'idea_slug\': demo\ncurrent_stage: 9\n'
        "stages_completed:\n  - 1\n  - 2\n  - 3\n  - 4\n  - 5\n  - 6\n  - 7\n  - 8\n  - 9 # last\n"
        "core_complete: false\nprimary_idea: 'C1'\nstale:\n  # nothing\n"
        "tracks:\n  theory: pending\n  \"prototype\": pending\n"
        f"top_uncertainty: '{UNCERTAINTY}.'\n"
    )
    # an empty block 'stale:' is null and so rejected; the flow form is required
    assert any("'stale' must be a list" in p for p in gate(block, tmp_path))
    ok = block.replace("stale:\n  # nothing\n", "stale: []\n")
    assert gate(ok, tmp_path) == []
    multi = STATE_OK.replace("[1, 2, 3, 4, 5, 6, 7, 8, 9]", "[\n  1, 2, 3,  # early\n  # middle\n  4, 5, 6, 7, 8,\n  9,\n]")
    assert gate(multi, tmp_path) == []


@pytest.mark.parametrize(
    "bad",
    ["[1, 2,, 3]", "[,]", "[1, 2", "[[1], 2]", "{a: 1} x", "[1, 2] extra"],
)
def test_loader_reports_malformed_flow_collections(tmp_path: Path, bad: str):
    state = STATE_OK.replace("[1, 2, 3, 4, 5, 6, 7, 8, 9]", bad)
    assert gate(state, tmp_path)


def test_loader_reports_stray_lines(tmp_path: Path):
    for extra in ("  indented: 1\n", "- stray\n", "not a mapping line\n"):
        assert any("_state.yaml:" in p for p in gate(extra + STATE_OK, tmp_path)), extra


def test_top_uncertainty_comparison_is_normalized(tmp_path: Path):
    for value in (UNCERTAINTY.upper() + ".", "  whether   the closure generalizes "):
        assert gate(swap(UNCERTAINTY, value), tmp_path) == [], value


def test_fatal_requires_loopbacks_section():
    problems = rc.check(build(loopbacks="none"))
    assert any("Loop-backs" in p for p in problems)


def test_bad_severity_and_resolution():
    rows = dict(ROWS)
    rows["Theorist"] = ("x", "catastrophic", "we will be careful")
    problems = rc.check(build(rows))
    assert any("severity must be" in p for p in problems)
    assert any("resolution must start" in p for p in problems)


def test_decision_enum():
    problems = rc.check(build().replace("Decision: Refine", "Decision: Maybe"))
    assert any("decision must be one of" in p for p in problems)


def test_cluster_without_early_signal():
    text = build().replace("out-of-distribution failure in month 2", " ")
    assert any("no early signal" in p for p in rc.check(text))


def test_bottleneck_line_needs_relaxes():
    text = build().replace(", which relaxes spatially resolved dynamics", "")
    assert any("lacks 'pivot to' or 'relaxes'" in p for p in rc.check(text))


def test_missing_uncertainty_block():
    text = build().split("## Weakest assumption")[0]
    assert any("Weakest assumption" in p for p in rc.check(text))


def test_unfilled_template_fails():
    problems = rc.check(TEMPLATE.read_text(encoding="utf-8"))
    assert any("unfilled template placeholder" in p for p in problems)
    assert any("severity must be" in p for p in problems)


def test_cli_exit_codes(tmp_path: Path):
    good = tmp_path / "09_review.md"
    good.write_text(build(), encoding="utf-8")
    assert rc.main(["review_check.py", str(good)]) == 0
    bad = tmp_path / "bad.md"
    bad.write_text("# nothing", encoding="utf-8")
    assert rc.main(["review_check.py", str(bad)]) == 1
    assert rc.main(["review_check.py"]) == 2
    assert rc.main(["review_check.py", "--gate"]) == 2
    assert rc.main(["review_check.py", "--gate", str(good)]) == 0
    flawed = tmp_path / "flawed.md"
    flawed.write_text(build(fatal=OPEN_FLAW), encoding="utf-8")
    assert rc.main(["review_check.py", str(flawed)]) == 0
    assert rc.main(["review_check.py", "--gate", str(flawed)]) == 1
    abandon = tmp_path / "abandon.md"
    abandon.write_text(build().replace("Decision: Refine", "Decision: Abandon"), encoding="utf-8")
    assert rc.main(["review_check.py", str(abandon)]) == 0
    assert rc.main(["review_check.py", "--gate", str(abandon)]) == 1
    assert rc.main(["review_check.py", str(tmp_path / "missing.md")]) == 2


@pytest.mark.parametrize("name", ["review_template.md", "premortem_template.md"])
def test_templates_exist(name: str):
    assert (SKILLS / "premortem-critique" / "templates" / name).is_file()


REVIEW_C1 = build()


def test_review_primary_idea_must_equal_stage_5_primary():
    assert rc.gate_problems(REVIEW_C1, selection=SELECTION) == []
    wrong = REVIEW_C1.replace("Primary idea: C1", "Primary idea: C2")
    for fn in (rc.check, rc.gate_problems):
        assert any("differs from the Stage 5 primary C1" in p for p in fn(wrong, selection=SELECTION))
    assert any("no '**Primary.** C<n>'" in p for p in rc.check(REVIEW_C1, selection="# 05\n"))


def test_primary_declaration_is_exactly_one_header_line():
    line = "Primary idea: C1 idea one.\n"
    assert any("found 0" in p for p in rc.check(build().replace(line, "")))
    assert any("found 2" in p for p in rc.check(build().replace(line, line + "\n" + line)))
    # a phrase inside an objection or on a shared line is not the declaration
    assert any("found 0" in p for p in rc.check(build().replace(line, "Reviewed. " + line)))
    inside = build().replace(line, "").replace("affects few users.", "affects few users. Primary idea: C1 here.")
    assert any("found 0" in p for p in rc.check(inside))
    after = build().replace(line, "") + "\nPrimary idea: C1 idea one.\n"
    assert any("found 0" in p for p in rc.check(after))
    assert any("start with a candidate id" in p for p in rc.check(build().replace("Primary idea: C1", "Primary idea: idea one")))


def test_duplicate_aims_in_07_or_in_the_route_fail():
    dup07 = arch(1, 1)
    assert any("lists Aim 1 more than once" in p for p in rc.check(build(), dup07))
    route_dup = build().replace("\n\n## Decision", "\n- Aim 1: if X fails, pivot to Y, which relaxes Z.\n\n## Decision", 1)
    assert any("more than one '- Aim 1:'" in p for p in rc.check(route_dup, arch(1)))
    assert any("more than one '- Aim 1:'" in p for p in rc.check(route_dup))  # also without 07


def test_unparseable_aim_id_is_a_finding_before_coverage():
    bad = arch(1, 2).replace("| Aim 2 |", "| Aim two |")
    problems = rc.check(build(), bad)
    assert any("without a parseable aim id" in p and "Aim two" in p for p in problems)
    for cell in ("Aim", "Aims 2", "Aim 2b", "2"):
        assert any("parseable aim id" in p for p in rc.check(build(), arch(1).replace("| Aim 1 |", f"| {cell} |"))), cell
    assert not any("parseable" in p for p in rc.check(build(), arch(1)))


def test_highest_priority_uncertainty_exactly_once_and_non_empty():
    line = "- Highest-priority uncertainty: whether the closure generalizes\n"
    assert line in build()
    twice = build().replace(line, line + line)
    for fn in (rc.check, rc.gate_problems):
        assert any("more than one 'Highest-priority uncertainty'" in p for p in fn(twice))
    other = build().replace(line, line + "- Highest-priority uncertainty: something else\n")
    assert any("more than one" in p for p in rc.check(other))
    empty = build().replace(line, "- Highest-priority uncertainty:\n")
    assert any("missing 'Highest-priority uncertainty'" in p for p in rc.check(empty))
    assert rc.review_uncertainty(twice) is None and rc.review_uncertainty(build()) == "whether the closure generalizes"


BURST = 'whether the "burst mode" gain transfers'


@pytest.mark.parametrize(
    "value",
    [
        '"whether the \\"burst mode\\" gain transfers"',
        "'whether the \"burst mode\" gain transfers'",
        'whether the "burst mode" gain transfers',
    ],
)
def test_state_values_with_inner_quotes_compare_equal_to_the_review(tmp_path: Path, value: str):
    text = build().replace("whether the closure generalizes", BURST)
    state = STATE_OK.replace(f'top_uncertainty: "{UNCERTAINTY}"', f"top_uncertainty: {value}")
    assert gate(state, tmp_path, text) == []
    assert any("differs" in p for p in gate(state.replace("burst", "other"), tmp_path, text))


def test_single_quote_doubling_and_escapes(tmp_path: Path):
    text = build().replace("whether the closure generalizes", 'whether it\'s a "tab" gain')
    single = STATE_OK.replace(f'top_uncertainty: "{UNCERTAINTY}"', "top_uncertainty: 'whether it''s a \"tab\" gain'")
    assert gate(single, tmp_path, text) == []
    double = STATE_OK.replace(f'top_uncertainty: "{UNCERTAINTY}"', 'top_uncertainty: "whether it\'s a \\"tab\\"\\tgain"')
    assert gate(double, tmp_path, text) == []
    # a '#' inside quotes is not a comment, and an unsupported escape is reported
    hashed = STATE_OK.replace(f'"{UNCERTAINTY}"', '"whether a # symbol breaks it" # trailing comment')
    assert any("differs" in p for p in gate(hashed, tmp_path)) and not any("_state.yaml" in p for p in gate(hashed, tmp_path))
    bad = STATE_OK.replace(f'"{UNCERTAINTY}"', '"whether \\q breaks"')
    assert any("unsupported escape" in p for p in gate(bad, tmp_path))
    assert any("malformed quoted value" in p for p in gate(STATE_OK.replace(f'"{UNCERTAINTY}"', '"open'), tmp_path))


def test_state_metadata_contract(tmp_path: Path):
    no_optional = STATE_OK.split("last_updated")[0].replace("tracks: {theory: pending, prototype: pending}", "tracks: {}")
    assert "overrides" not in no_optional and "last_updated" not in no_optional
    assert gate(no_optional, tmp_path) == []
    for needle, state in (
        ("'tracks' must be a mapping", no_optional.replace("tracks: {}\n", "")),
        ("'tracks' must be a mapping", no_optional.replace("tracks: {}", "tracks:")),
        ("'overrides' must be a list", no_optional + "overrides:\n"),
        ("'last_updated'", no_optional + "last_updated:\n"),
        ("'core_complete'", no_optional.replace("core_complete: false\n", "")),
        ("'idea_slug'", no_optional.replace("idea_slug: demo\n", "")),
        ("'top_uncertainty'", no_optional.replace(f'top_uncertainty: "{UNCERTAINTY}"\n', "")),
    ):
        assert any(needle in p for p in gate(state, tmp_path)), needle
    assert gate(no_optional + "overrides: []\nlast_updated: 2026-04-18\n", tmp_path) == []


# --- exactly-one audit: a later conflicting duplicate must never hide behind the first match ---

ALL_HEADINGS = [
    "Reviewer perspectives", "Fatal flaws", "Loop-backs", "Premortem", "Kill switch",
    "Bottleneck route", "Decision", "Weakest assumption",
]


def conflicting(text: str, name: str) -> tuple[str, str]:
    """(mutated review, expected finding fragment) with a conflicting duplicate of one section or field."""
    if name in ALL_HEADINGS:
        extra = {
            "Decision": "- Decision: Abandon\n- Highest-priority uncertainty: other\n- Next action: stop\n",
            "Fatal flaws": "loop-back to stage 4: a different flaw\n",
            "Weakest assumption": "- Assumption: other\n- Collapses the idea if wrong: no\n- Cheapest test: other\n- Changes direction if resolved: no\n",
        }.get(name, "conflicting text\n")
        return text + f"\n## {name}\n{extra}", f"'## {name}' appears 2 times"
    if name in ("Narrative", "Clusters"):
        return text.replace(f"### {name}\n", f"### {name}\nconflicting\n\n### {name}\n", 1), f"'### {name}' appears 2 times"
    fields = {
        "Primary idea": ("Primary idea: C1 idea one.\n", "Primary idea: C1 idea one.\n\nPrimary idea: C2 other.\n", "found 2"),
        "Decision field": ("- Decision: Refine\n", "- Decision: Refine\n- Decision: Abandon\n", "more than one '- Decision:'"),
        "Highest-priority uncertainty": ("- Next action:", "- Highest-priority uncertainty: other\n- Next action:", "more than one 'Highest-priority uncertainty'"),
        "Next action": ("- Next action: run the out-of-distribution test\n", "- Next action: run the out-of-distribution test\n- Next action: stop\n", "more than one 'Next action'"),
        "Aim route line": ("- Aim 1:", "- Aim 1: if X fails, pivot to Y, which relaxes Z.\n- Aim 1:", "more than one '- Aim 1:'"),
        "Loop-back record": ("- done: Stage 4, 04_landscape.md:", "- pending: Stage 4, 04_landscape.md: redo\n- done: Stage 4, 04_landscape.md:", "more than once"),
        "Perspective row": ("| Statistician |", "| Statistician | other | minor | accepted risk |\n| Statistician |", "perspective listed 2 times: statistician"),
        "Fatal flaws sentinel": ("none unresolved", "none unresolved\nnone unresolved", "'## Fatal flaws'"),
    }
    old, new, needle = fields[name]
    assert old in text, name
    return text.replace(old, new, 1), needle


@pytest.mark.parametrize(
    "name",
    ALL_HEADINGS + ["Narrative", "Clusters", "Primary idea", "Decision field", "Highest-priority uncertainty", "Next action",
                    "Aim route line", "Loop-back record", "Perspective row", "Fatal flaws sentinel"],
)
def test_every_required_section_and_field_must_appear_exactly_once(name: str):
    assert rc.check(build()) == []
    mutated, needle = conflicting(build(), name)
    for fn in (rc.check, rc.gate_problems):
        assert any(needle in p for p in fn(mutated)), (name, fn.__name__, fn(mutated))


def test_duplicate_primary_in_selection_and_aims_in_architecture_fail():
    two = SELECTION + "**Primary.** C2\n"
    assert any("appears 2 times" in p for p in rc.check(build(), selection=two))
    assert any("without a C<n> id" in p for p in rc.check(build(), selection="## Portfolio\n**Primary.** none\n"))
    assert any("'## Portfolio' appears 2 times" in p for p in rc.check(build(), selection=SELECTION + "\n" + SELECTION))
    assert any("no '**Primary.** C<n>'" in p for p in rc.check(build(), selection="**Primary.** C1\n"))  # outside Portfolio
    assert rc.selection_primary(two) is None
    arch_two = arch(1) + "\n## Aims\n| Aim | Purpose |\n|---|---|\n| Aim 2 | x |\n"
    assert any("'## Aims' 2 times" in p for p in rc.check(build(), arch_two))


def test_duplicate_state_keys_in_any_spelling_fail(tmp_path: Path):
    for extra in ("stale: []\n", '"stale": []\n', "'primary_idea': C2\n", "top_uncertainty: other\n"):
        assert any("duplicate top-level key" in p for p in gate(STATE_OK + extra, tmp_path)), extra
    dup_map = STATE_OK.replace("{theory: pending, prototype: pending}", "{theory: pending, theory: done}")
    assert any("duplicate key 'theory'" in p for p in gate(dup_map, tmp_path))
    dup_block = STATE_OK.replace("tracks: {theory: pending, prototype: pending}", "tracks:\n  theory: pending\n  \"theory\": done")
    assert any("duplicate key 'theory'" in p for p in gate(dup_block, tmp_path))


# --- live text: declarations inside HTML comments or fences do not count ---


def _wrap(text: str, start: str, end: str, how: str) -> str:
    a, b = text.index(start), text.index(end)
    block = text[a:b]
    wrapped = f"<!--\n{block}-->\n" if how == "comment" else f"```text\n{block}```\n"
    return text[:a] + wrapped + text[b:]


@pytest.mark.parametrize("how", ["comment", "fence"])
@pytest.mark.parametrize(
    "start, end, needle",
    [
        ("## Decision", "## Weakest assumption", "needs a '- Decision:' line"),
        ("## Fatal flaws", "## Loop-backs", "missing or empty '## Fatal flaws'"),
        ("## Kill switch", "## Bottleneck route", "missing or empty '## Kill switch'"),
        ("## Bottleneck route", "## Decision", "needs one '- Aim N:"),
        ("## Weakest assumption", "\x00", "missing '## Weakest assumption'"),
    ],
)
def test_section_only_in_a_comment_or_fence_is_missing(how: str, start: str, end: str, needle: str):
    text = build()
    if end == "\x00":
        text = text + "\n"
        end = text[-1:]
        a = text.index(start)
        block = text[a:]
        text = text[:a] + (f"<!--\n{block}-->\n" if how == "comment" else f"```text\n{block}```\n")
    else:
        text = _wrap(text, start, end, how)
    for fn in (rc.check, rc.gate_problems):
        assert any(needle in p for p in fn(text)), (start, how, fn(text))


@pytest.mark.parametrize("how", ["comment", "fence"])
def test_primary_idea_in_a_comment_or_fence_does_not_count(how: str):
    line = "Primary idea: C1 idea one.\n"
    hidden = f"<!--\n{line}-->\n" if how == "comment" else f"```text\n{line}```\n"
    assert any("found 0" in p for p in rc.check(build().replace(line, hidden)))
    # a live line plus a hidden duplicate is still exactly one
    assert rc.check(build().replace(line, line + hidden)) == []


def test_selection_and_architecture_are_read_live_only():
    hidden_sel = "## Portfolio\n<!-- **Primary.** C1 -->\n"
    assert any("no '**Primary.** C<n>'" in p for p in rc.check(build(), selection=hidden_sel))
    fenced = "## Portfolio\n```\n**Primary.** C1\n```\n"
    assert any("no '**Primary.** C<n>'" in p for p in rc.check(build(), selection=fenced))
    # a Primary outside the live Portfolio (score notes) does not count, nor does a second one there
    notes = "## Score notes\n**Primary.** C2\n\n" + SELECTION
    assert rc.selection_primary(notes) == "C1"
    assert rc.check(build(), selection=notes) == []
    only_notes = "## Score notes\n**Primary.** C1\n\n## Portfolio\n**Backup 1.** C2\n"
    assert rc.selection_primary(only_notes) is None
    # an Aims table inside a fence or comment is not the aim list
    fenced_arch = "# 07\n\n```\n" + arch(1).split("# 07\n")[1] + "```\n"
    assert any("no 'Aim N' rows" in p for p in rc.check(build(), fenced_arch))
    commented = "# 07\n<!--\n" + arch(1).split("# 07\n")[1] + "-->\n" + arch(1).split("# 07\n")[1].replace("Aim 1", "Aim 7")
    assert any("covers Aim 1, which" in p or "does not cover Aim 7" in p for p in rc.check(build(), commented))


def test_unterminated_comment_or_fence_is_reported_for_each_input():
    assert any(p.startswith("review:") and "never closed" in p for p in rc.check(build() + "\n<!-- oops\n"))
    assert any(p.startswith("review:") and "never closed" in p for p in rc.check(build() + "\n```\ncode\n"))
    assert any(p.startswith("architecture:") and "never closed" in p for p in rc.check(build(), arch(1) + "<!-- x\n"))
    assert any(p.startswith("selection:") and "never closed" in p for p in rc.check(build(), selection=SELECTION + "```\n"))
