"""Tests for landscape-scanner (research-spark Stages 4 and 5)."""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).parent.parent.parent / "plugins" / "research-suite" / "skills" / "landscape-scanner"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SKILL / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


landscape = _load("landscape_check")
rank = _load("rank_ideas")

WA = """## Weakest assumption
- Assumption: The closest work does not cover our regime.
- Collapses the idea if wrong: yes
- Cheapest test: Read the closest paper's methods section.
- Changes direction if resolved: yes
"""


def block(cid: str, verdict: str = "PARTIAL", loc: str = "https://doi.org/10.1000/xyz123",
          gap: str = "Mechanistic", why: str = "The cause decides which intervention can work, so a wrong guess wastes a year.") -> str:
    return f"""### {cid}: Some title
**Verdict.** {verdict}
**Closest work.**

| Work | Locator | What they did | What remains different |
|---|---|---|---|
| Smith 2019 | {loc} | Resolved the bulk case | Not the confined regime |

**Gap type.** {gap}
**Why consequential.** {why}
**Evidence against novelty, assumptions or feasibility.** Smith 2019 covers the bulk case; none found for confinement after the strings above.

"""


FOUND = "- Foundational: pre-2000 reviews and seminal papers, strings `glass transition review 1990s`\n"


def landscape_text(tool: str = "Semantic Scholar", window: str = "1974-2026; foundational plus recent",
                   verdict: str = "PARTIAL", loc: str = "https://doi.org/10.1000/xyz123", n_sources: int = 14,
                   why: str = "The cause decides which intervention can work, so a wrong guess wastes a year.",
                   src_extra: str = "", found: str = FOUND, shortlist: str = "C1, C2, C3", blocks: tuple[str, ...] = ("C1", "C2", "C3")) -> str:
    sources = "\n".join(f"{i}. Author {i}, https://doi.org/10.1000/s{i}" for i in range(1, n_sources + 1))
    return f"""# Landscape: demo

## Search log
- Search tool: {tool}
- Window: {window}
{found}- Strings run, one per line:
  - `confined colloid aging`
  - `glassy dynamics under confinement`

## Pass A: orientation

### Terminology map
| User's word | Community term | Source |
|---|---|---|
| slowing | aging | https://doi.org/10.1000/a1 |

### Frameworks and controversies
- Mode-coupling theory versus activated hopping, https://doi.org/10.1000/a2

### Standard evaluation methods and baselines
| Method | Judged on | Source |
|---|---|---|
| Bulk rheology | G', G'' crossover | https://doi.org/10.1000/a3 |

## Pass B: adversarial novelty

Shortlist: {shortlist}

{"".join(block(c, verdict, loc, gap, why) for c, gap in zip(blocks, ("Mechanistic", "Empirical", "Integration", "Theoretical", "Translational")))}
## Sources
{sources}
{src_extra}
Read past the abstract: 1, 2, 3

{WA}"""


CARDS = "# 03 Candidate ideas\n\n" + "".join(f"### C{i}: idea {i}\n**Operation.** x\n\n" for i in (1, 2, 3, 4)) + "## Portfolio note\n"


def run(script: str, text: str, tmp_path: Path, cards: str | None = CARDS) -> subprocess.CompletedProcess[str]:
    f = tmp_path / "a.md"
    f.write_text(text, encoding="utf-8")
    (tmp_path / "c.md").write_text(cards or "", encoding="utf-8")
    args = ["--candidates", str(tmp_path / "c.md")] if cards is not None else []
    return subprocess.run([sys.executable, str(SKILL / "scripts" / script), *args, str(f)],
                          capture_output=True, text=True, check=False)


def test_good_landscape_passes():
    assert landscape.check(landscape_text()) == []


def test_no_year_cap_and_no_source_cap():
    # a 52-year window and 40 sources are fine
    assert landscape.check(landscape_text(window="1974-2026; foundational plus recent", n_sources=40)) == []


def test_recent_only_window_flagged():
    probs = landscape.check(landscape_text(window="last 3 years"))
    assert any("foundational" in p for p in probs)


def test_bad_verdict_flagged():
    probs = landscape.check(landscape_text(verdict="MAYBE"))
    assert any("verdict" in p for p in probs)


def test_source_without_locator_flagged():
    probs = landscape.check(landscape_text(src_extra="15. Jones 2020, a paper I remember\n"))
    assert any("without locator" in p for p in probs)


def test_closest_work_without_locator_flagged():
    probs = landscape.check(landscape_text(loc="Smith 2019 J. Chem."))
    assert any("closest work without locator" in p for p in probs)


def test_unavailable_search_forces_unclear():
    unavailable = "UNVERIFIED: search unavailable"
    probs = landscape.check(landscape_text(tool=unavailable, verdict="OPEN", loc="unverified"))
    assert any("only honest verdict is UNCLEAR" in p for p in probs)
    assert landscape.check(_unavailable_text()) == []


def _unavailable_text() -> str:
    t = landscape_text(tool="UNVERIFIED: search unavailable", verdict="UNCLEAR", loc="unverified", found="")
    t = t.replace("https://doi.org/10.1000/a1", "unverified").replace("https://doi.org/10.1000/a2", "unverified")
    t = t.replace("https://doi.org/10.1000/a3", "unverified")
    head, _ = t.split("## Sources")
    return head + "## Sources\nnone: search unavailable\n\n" + WA


def test_unavailable_search_rejects_citations():
    # a URL-bearing source list contradicts the declaration (Codex round 1)
    probs = landscape.check(landscape_text(tool="UNVERIFIED: search unavailable", verdict="UNCLEAR", found=""))
    assert any("no URL, DOI" in p for p in probs) and any("no source list" in p for p in probs)
    assert any("no URL, DOI" in p for p in landscape.check(_unavailable_text().replace("none: search unavailable", "none: search unavailable https://x.org/a")))


def test_duplicate_or_unlisted_candidate_ids_flagged():
    dup = landscape.check(landscape_text(blocks=("C1", "C1", "C3")))
    assert any("more than one block" in p for p in dup)
    assert any("does not match the blocks" in p for p in landscape.check(landscape_text(shortlist="C1, C2, C4")))
    assert any("repeats" in p for p in landscape.check(landscape_text(shortlist="C1, C1, C2, C3")))
    assert any("missing 'Shortlist" in p for p in landscape.check(landscape_text(shortlist="")))


def test_headings_match_exactly_not_by_prefix():
    for old, new in (("## Pass A: orientation", "## Pass A and more"), ("## Pass B: adversarial novelty", "## Pass B")):
        assert any("missing or empty" in p for p in landscape.check(landscape_text().replace(old, new)))
    assert any("Terminology map" in p for p in landscape.check(landscape_text().replace("### Terminology map", "### Terminology map extra")))


@pytest.mark.parametrize("window", ["2024-2026", "2024\u20132026", "2020-2026", "2025", "last 3 years"])
def test_recent_only_windows_need_foundational_annotation(window):
    assert any("recent-only" in p for p in landscape.check(landscape_text(window=window)))
    assert not any("recent-only" in p for p in landscape.check(landscape_text(window=window + "; foundational plus recent")))


@pytest.mark.parametrize("found", [
    "",
    "- Foundational: none\n",
    "- Foundational search not run: never performed this\n",
    "- Foundational: older work sought via `glass review`\n",  # no year span
    "- Foundational: 2018-2022 reviews via `glass review`\n",  # not older than the window
    "- Foundational: pre-2000 reviews, search not run, via `glass review`\n",
    "- Foundational: pre-2000 reviews and seminal papers\n",  # no query
    "- Foundational: 2025 calls via `papers that mention 1950`\n",  # old year only inside the query
    '- Foundational: recent preprints via "reviews before 1990"\n',
    "- Foundational: field begins 2018; earliest work searched 2022 via `kw`\n",  # more than 2 years after start
])
def test_search_ran_requires_foundational_record(found):
    assert any("Foundational" in p for p in landscape.check(landscape_text(found=found)))


def test_unavailable_search_makes_no_foundational_claim():
    t = _unavailable_text().replace("- Strings run", FOUND + "- Strings run", 1)
    assert any("no foundational claim" in p for p in landscape.check(t))


def test_bare_absence_is_not_a_reason():
    assert any("Why consequential" in p for p in landscape.check(landscape_text(why="No prior work on this.")))
    assert any("Why consequential" in p for p in landscape.check(landscape_text(why="No one has done this yet at all.")))


def test_bad_gap_type_flagged():
    assert any("gap type" in p for p in landscape.check(landscape_text().replace("Mechanistic", "Vibes", 1)))


def test_missing_uncertainty_block_flagged():
    text = landscape_text().replace(WA, "")
    assert any("Weakest assumption" in p for p in landscape.check(text))


def test_unfilled_template_fails():
    tpl = (SKILL / "templates" / "04_landscape.md").read_text(encoding="utf-8")
    assert len(landscape.check(tpl)) >= 5


def test_duplicate_or_unparseable_source_numbers_flagged():
    probs = landscape.check(landscape_text(src_extra="1. Again, https://doi.org/10.1000/dup\n"))
    assert any("number 1 is used by more than one entry" in p for p in probs)
    assert any("not numbered as 'N. '" in p for p in landscape.check(landscape_text(src_extra="15) Jones, https://doi.org/10.1000/j\n")))
    assert landscape.check(landscape_text(src_extra="15. Jones, https://doi.org/10.1000/j\n")) == []


def test_fabricated_candidate_id_fails_against_stage_3_cards():
    # Codex round 7: C9 is on the Shortlist and has a block but no card in 03_candidates.md
    t = landscape_text(shortlist="C1, C2, C9", blocks=("C1", "C2", "C9"))
    assert landscape.check(t) == []  # backward compatible without the cards
    probs = landscape.check(t, CARDS)
    assert any("C9" in p and "03_candidates.md" in p for p in probs)
    assert landscape.check(landscape_text(), CARDS) == []
    assert any("no '### C<n>:' cards" in p for p in landscape.check(landscape_text(), "# nothing\n"))


def test_malformed_numeric_source_rows_flagged():
    for bad in ("2x. Smith, https://doi.org/10.1000/x\n", "3) Smith, https://doi.org/10.1000/x\n", "2019 Smith, https://doi.org/10.1000/x\n"):
        assert any("not numbered" in p for p in landscape.check(landscape_text(src_extra=bad)))
    # an indented continuation line and the abstract-reading summary stay legal
    assert landscape.check(landscape_text(src_extra="15. Jones, https://doi.org/10.1000/j\n    2019, J. Chem. Phys.\n")) == []


def test_landscape_cli_exit_codes(tmp_path):
    assert run("landscape_check.py", landscape_text(), tmp_path).returncode == 0
    assert run("landscape_check.py", landscape_text(verdict="MAYBE"), tmp_path).returncode == 1
    assert run("landscape_check.py", landscape_text(), tmp_path, cards=None).returncode == 2  # --candidates is required
    assert run("landscape_check.py", landscape_text(shortlist="C1, C2, C9", blocks=("C1", "C2", "C9")), tmp_path).returncode == 1
    r = subprocess.run([sys.executable, str(SKILL / "scripts" / "landscape_check.py")], capture_output=True, text=True, check=False)
    assert r.returncode == 2


CRIT = ("significance", "novelty", "feasibility", "testability", "mechanistic", "resource", "broader")
HEAD_W = "| Candidate | Significance ({}) | Novelty ({}) | Feasibility ({}) | Testability ({}) | Mechanistic depth ({}) | Resource alignment ({}) | Broader impact ({}) | Weighted /100 | Band |"
HARD_HEAD = "| Candidate | Essential data inaccessible | Unacceptable ethics | Unresolved novelty | Cannot produce meaningful evidence | Rejected |"


def selection_text(c1=(5, 4, 4, 4, 3, 3, 3), c2=(4, 4, 3, 3, 3, 3, 3), c3=(5, 5, 5, 5, 5, 5, 5), rej3="yes",
                   primary="C1", totals=None, bands=None, override="", weights=(20, 20, 15, 15, 10, 10, 10),
                   bands_line="", hard_head=HARD_HEAD, hard_rows=None, extra_row="", backup2="", notes_skip=None, backup1="C2") -> str:
    def row(cid: str, s: tuple[int, ...]) -> str:
        t = rank.weighted(list(s), tuple(float(w) for w in weights))
        bt = rank.parse_bands(bands_line.replace("**Bands.**", "")) if bands_line else rank.DEFAULT_BANDS
        tot = totals.get(cid, f"{t:.0f}") if totals else f"{t:.0f}"
        bd = bands.get(cid, rank.band(t, bt or rank.DEFAULT_BANDS)) if bands else rank.band(t, bt or rank.DEFAULT_BANDS)
        return f"| {cid} | " + " | ".join(str(x) for x in s) + f" | {tot} | {bd} |"

    hard = hard_rows or f"""| C1 | no | no | no | no | no |
| C2 | no | no | no | no | no |
| C3 | no | no | yes | no | {rej3} |"""
    notes = "\n".join(f"- {c} {k}: Pass B PARTIAL, evidence in closest work."
                      for c in ("C1", "C2", "C3") for k in CRIT if (c, k) != notes_skip)
    return f"""# Selection: demo

## Hard rejection
{hard_head}
|---|---|---|---|---|---|
{hard}

## Scores
{bands_line}
{HEAD_W.format(*weights)}
|---|---|---|---|---|---|---|---|---|---|
{row("C1", c1)}
{row("C2", c2)}
{row("C3", c3)}
{extra_row}

## Score notes
{notes}

## Portfolio
**Primary.** {primary}
**Backup 1.** {backup1}
{backup2}
{override}
{WA}"""


def test_good_selection_passes():
    assert rank.check(selection_text()) == []


def test_recompute_matches_hand_calc():
    assert rank.weighted([5, 4, 4, 4, 3, 3, 3]) == pytest.approx(20 + 16 + 12 + 12 + 6 + 6 + 6)
    assert [rank.band(x) for x in (80, 79.9, 65, 64.9, 50, 49.9)] == ["Strong", "Promising", "Promising", "Marginal", "Marginal", "Weak"]


def test_score_total_mismatch_flagged():
    probs = rank.check(selection_text(totals={"C1": "90"}))
    assert any("does not match recomputed" in p for p in probs)


def test_band_mismatch_flagged():
    assert any("stated band" in p for p in rank.check(selection_text(bands={"C1": "Strong"})))


def test_score_out_of_range_flagged():
    assert any("1 to 5" in p for p in rank.check(selection_text(c2=(6, 4, 3, 3, 3, 3, 3))))
    assert any("1 to 5" in p for p in rank.check(selection_text(c2=(0, 4, 3, 3, 3, 3, 3))))


def test_hard_rejected_primary_flagged_despite_top_score():
    # C3 scores 100 but is hard-rejected, so it cannot be primary
    probs = rank.check(selection_text(primary="C3", rej3="yes"))
    assert any("hard-rejected" in p for p in probs)


def test_rejected_top_score_does_not_force_primary():
    # C3 is the top raw score but rejected: C1 as primary is fine
    assert rank.check(selection_text(primary="C1", rej3="yes")) == []


def test_rejected_flag_must_follow_criteria():
    # Unresolved novelty is yes for C3, so Rejected=no is inconsistent
    assert any("Rejected must be yes" in p for p in rank.check(selection_text(rej3="no")))


def test_primary_not_top_needs_override_reason():
    probs = rank.check(selection_text(primary="C2"))
    assert any("not the top non-rejected" in p for p in probs)
    ok = selection_text(primary="C2", backup1="C1", override="**Override reason.** C2 reuses data we already hold.")
    assert not any("top non-rejected" in p for p in rank.check(ok))


def test_missing_primary_flagged():
    assert any("Primary" in p for p in rank.check(selection_text().replace("**Primary.** C1", "**Primary.** [C<n>]")))


def test_unfilled_selection_template_fails():
    tpl = (SKILL / "templates" / "05_selection.md").read_text(encoding="utf-8")
    assert len(rank.check(tpl)) >= 4


def pass_b(verdicts: dict[str, str], shortlist: str = "C1, C2, C3") -> str:
    """The parts of 04_landscape.md that rank_ideas reads: the Shortlist line and each Pass B verdict."""
    blocks = "".join(f"### {c}: t\n**Verdict.** {v}\n**Closest work.**\n\n" for c, v in verdicts.items())
    return f"## Pass B: adversarial novelty\n\nShortlist: {shortlist}\n\n{blocks}\n## Sources\n"


OK_VERDICTS = {"C1": "PARTIAL", "C2": "OPEN", "C3": "SOLVED"}


def run_rank(sel: str, land: str | None, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    (tmp_path / "s.md").write_text(sel, encoding="utf-8")
    (tmp_path / "l.md").write_text(land or "", encoding="utf-8")
    args = ["--landscape", str(tmp_path / "l.md")] if land is not None else []
    return subprocess.run([sys.executable, str(SKILL / "scripts" / "rank_ideas.py"), *args, str(tmp_path / "s.md")],
                          capture_output=True, text=True, check=False)


def test_rank_cli_prints_totals(tmp_path):
    r = run_rank(selection_text(), pass_b(OK_VERDICTS), tmp_path)
    assert r.returncode == 0 and "C1: recomputed 78.0/100 (Promising)" in r.stdout
    assert run_rank(selection_text(totals={"C1": "90"}), pass_b(OK_VERDICTS), tmp_path).returncode == 1
    # --landscape is required on the command line
    assert run_rank(selection_text(), None, tmp_path).returncode == 2


def test_rank_cli_prints_the_declared_bands(tmp_path):
    line = "**Bands.** Excellent >=75, Fair 50-74, Poor <50"
    r = run_rank(selection_text(bands_line=line), pass_b(OK_VERDICTS), tmp_path)
    assert r.returncode == 0 and "C1: recomputed 78.0/100 (Excellent)" in r.stdout


def _without_rows(text: str, cid: str, *headings: str) -> str:
    """Drop the candidate's table rows from the named sections."""
    parts = re.split(r"(?m)^(?=## )", text)
    return "".join(re.sub(rf"(?m)^\| {cid} \|.*\n", "", p) if p.startswith(tuple(f"## {h}\n" for h in headings)) else p
                   for p in parts)


def test_shortlisted_candidate_cannot_vanish_from_stage_5():
    land = pass_b(OK_VERDICTS)
    gone = rank.check(_without_rows(selection_text(), "C3", "Hard rejection", "Scores"), land)
    assert any("C3" in p and "missing from the Hard rejection table" in p for p in gone)
    # a rejected candidate needs no score
    assert rank.check(_without_rows(selection_text(), "C3", "Scores"), land) == []


def test_a_faulty_row_is_not_reported_as_missing():
    rows = "| C1 | no | no | no | no | no |\n| C2 | no | no | no | no | no |\n| C3 | no | no | maybe | no | yes |"
    found = rank.check(selection_text(hard_rows=rows), pass_b(OK_VERDICTS))
    assert any("exactly yes or no" in p for p in found) and not any("missing from the Hard rejection table" in p for p in found)


def test_surviving_candidate_cannot_go_unscored():
    rows = "\n".join(f"| {c} | no | no | no | no | no |" for c in ("C1", "C2", "C3"))
    text = _without_rows(selection_text(hard_rows=rows), "C3", "Scores")
    found = rank.check(text, pass_b({**OK_VERDICTS, "C3": "OPEN"}))
    assert any("C3" in p and "not rejected, so it needs a row" in p for p in found)


def test_solved_primary_is_ineligible():
    # Codex round 6: C1 changed to SOLVED in 04 but still primary and unrejected in 05
    probs = rank.check(selection_text(), pass_b({**OK_VERDICTS, "C1": "SOLVED"}))
    assert any("C1" in p and "SOLVED" in p for p in probs)
    assert rank.check(selection_text(), pass_b(OK_VERDICTS)) == []


def test_solved_backup_must_be_rejected_not_scored():
    probs = rank.check(selection_text(), pass_b({**OK_VERDICTS, "C2": "SOLVED"}))
    assert any("C2" in p and "SOLVED" in p for p in probs)


def test_ids_must_be_on_the_stage_4_shortlist():
    probs = rank.check(selection_text(backup1="C9"), pass_b(OK_VERDICTS))
    assert any("C9" in p and "Shortlist" in p for p in probs)
    assert any("C3" in p and "Shortlist" in p for p in rank.check(selection_text(), pass_b(OK_VERDICTS, "C1, C2")))
    assert any("no 'Shortlist:' line" in p for p in rank.check(selection_text(), "## Pass B: adversarial novelty\n"))


def test_rejected_is_derived_from_the_criteria_both_ways():
    all_no = "| C1 | no | no | no | no | no |\n| C2 | no | no | no | no | no |\n| C3 | no | no | no | no | yes |"
    assert any("every criterion is no" in p for p in rank.check(selection_text(hard_rows=all_no)))
    with_reason = all_no + "\n\n- C3 reason: the lab closed and the samples are gone."
    assert not any("every criterion is no" in p for p in rank.check(selection_text(hard_rows=with_reason)))
    # criterion yes but Rejected no (the other direction)
    assert any("Rejected must be yes" in p for p in rank.check(selection_text(rej3="no")))


def test_adapted_weights_recomputed_and_must_sum_to_100():
    # Codex round 1: 25/15 instead of 20/20 is a documented adaptation (C1 total 79, not 78)
    w = (25, 15, 15, 15, 10, 10, 10)
    assert rank.check(selection_text(weights=w)) == []
    assert any("does not match recomputed" in p for p in rank.check(selection_text().replace("Significance (20)", "Significance (25)")
                                                                      .replace("Novelty (20)", "Novelty (15)")))
    assert any("sum to 105" in p for p in rank.check(selection_text(weights=(25, 20, 15, 15, 10, 10, 10))))
    assert any("on every criterion header" in p for p in rank.check(selection_text().replace("Novelty (20)", "Novelty")))


def test_adapted_bands_accepted_and_malformed_rejected():
    line = "**Bands.** Excellent >=70, Fair 40-69, Poor <40"
    assert rank.check(selection_text(bands_line=line)) == []
    assert any("Bands" in p for p in rank.check(selection_text(bands_line="**Bands.** high is good")))
    # the same totals under default bands would say Promising, not Excellent
    assert any("stated band" in p for p in rank.check(selection_text(bands_line=line, bands={"C1": "Promising"})))


def test_hard_rejection_schema_enforced():
    missing_col = HARD_HEAD.replace(" | Unacceptable ethics", "").replace("|---|---|---|---|---|---|", "")
    rows = "| C1 | no | no | no | no |\n| C2 | no | no | no | no |\n| C3 | no | yes | no | yes |"
    probs = rank.check(selection_text(hard_head=missing_col, hard_rows=rows))
    assert any("four criterion columns" in p for p in probs)
    blank = "| C1 | no | no | no | no | no |\n| C2 | no |  | no | no | no |\n| C3 | no | no | yes | no | yes |"
    assert any("exactly yes or no" in p for p in rank.check(selection_text(hard_rows=blank)))
    maybe = blank.replace("|  |", "| maybe |")
    assert any("exactly yes or no" in p for p in rank.check(selection_text(hard_rows=maybe)))


def test_duplicate_rows_flagged():
    dup_hard = "| C1 | no | no | no | no | no |\n| C1 | no | no | no | no | no |\n| C2 | no | no | no | no | no |\n| C3 | no | no | yes | no | yes |"
    assert any("more than one row" in p for p in rank.check(selection_text(hard_rows=dup_hard)))
    assert any("Scores: candidate C1" in p for p in rank.check(selection_text(extra_row="| C1 | 5 | 4 | 4 | 4 | 3 | 3 | 3 | 78 | Promising |")))


def test_every_score_needs_a_reason():
    probs = rank.check(selection_text(notes_skip=("C2", "novelty")))
    assert any("C2" in p and "'novelty'" in p for p in probs)


def test_backups_must_be_distinct():
    assert any("different candidates" in p for p in rank.check(selection_text(backup2="**Backup 2.** C2")))


def test_blank_criterion_header_gives_findings_not_a_crash():
    t = selection_text().replace("Novelty (20)", "")
    probs = rank.check(t)
    assert any("named Candidate column" in p for p in probs)
    assert rank.check(selection_text().replace("| Band |", "|  |")) != []


@pytest.mark.parametrize("line", [
    "**Bands.** Strong >=90, Promising 65-70, Marginal 50-55, Weak <40",  # widens intervals silently
    "**Bands.** Strong >=80, Promising 65-79, Marginal 50-64, Weak <40",  # Weak cutoff off
    "**Bands.** Strong >=80, Promising 65-75, Marginal 50-64, Weak <50",  # gap above Promising
    "**Bands.** Strong >=80, Promising >=65, Marginal >=50, Weak <50",
    "**Bands.** Strong >=80, Strong 65-79, Weak <65",  # repeated label
])
def test_noncontiguous_bands_rejected(line):
    assert rank.parse_bands(line.replace("**Bands.**", "")) is None
    assert any("Bands" in p for p in rank.check(selection_text().replace("## Scores\n", f"## Scores\n{line}\n", 1)))


def test_band_labels_with_spaces_compared_in_full():
    line = "**Bands.** Very strong >=70, Fair 40-69, Poor <40"
    assert rank.check(selection_text(bands_line=line)) == []
    assert any("stated band" in p for p in rank.check(selection_text(bands_line=line, bands={"C1": "Very"})))


def test_young_field_foundational_form_accepted():
    ok = "- Foundational: field begins 2018; earliest work searched 2019 via `kw`\n"
    assert landscape.check(landscape_text(window="2018-2026", found=ok)) == []
    assert landscape.check(landscape_text(window="2019-2026", found=ok.replace("2018", "2019"))) == []
    # the 10-year rule still holds for the other form, judged from the span before the query
    assert landscape.check(landscape_text(window="1990-2026; foundational plus recent", found="- Foundational: pre-2000 reviews via `kw 2025`\n")) == []


@pytest.mark.parametrize("window,found", [
    ("2021-2026", "- Foundational: field begins 2019; earliest work searched 2019 via `kw`\n"),  # window starts after it
    ("2018-2026", "- Foundational: field begins 2030; earliest work searched 2030 via `kw`\n"),  # future years
    ("2018-2026", "- Foundational: field begins 2019; earliest work searched 2018 via `kw`\n"),  # earliest before start
    ("1974-2026; foundational plus recent", "- Foundational: pre-2000 and 2030 reviews via `kw`\n"),  # future year, ordinary form
])
def test_young_field_dates_must_be_consistent(window, found):
    assert any("Foundational" in p or "Window" in p for p in landscape.check(landscape_text(window=window, found=found)))
    assert landscape.check(landscape_text(window="2019-2026", found="- Foundational: field begins 2019; earliest work searched 2019 via `kw`\n")) == []


@pytest.mark.parametrize("window,found,ok", [
    ("2005-2026; foundational plus recent", '- Foundational: 1970-1990 via "older FIFO replay"\n', False),  # span outside the Window
    ("2005-2026; foundational plus recent", "- Foundational: pre-2000 via `kw`\n", False),
    ("2005-2026; foundational plus recent", "- Foundational: before 2000 via `kw`\n", False),
    ("1990-2026", "- Foundational: pre-2000 via `kw`\n", True),
    ("2000-2026", "- Foundational: before 2000 via `kw`\n", True),  # searched back to 2000 exactly
    ("1960-2026", "- Foundational: 1970-1990 via `kw`\n", True),
])
def test_window_must_cover_the_foundational_span(window, found, ok):
    probs = landscape.check(landscape_text(window=window, found=found))
    assert (probs == []) if ok else any("overall span" in p for p in probs)


def test_primary_and_backups_need_an_eligible_verdict():
    assert rank.check(selection_text(), pass_b(OK_VERDICTS)) == []
    blank = rank.check(selection_text(), pass_b({**OK_VERDICTS, "C1": ""}))
    assert any("C1" in p and "missing" in p for p in blank)
    unclear = rank.check(selection_text(), pass_b({**OK_VERDICTS, "C2": "UNCLEAR"}))
    assert any("C2" in p and "UNCLEAR means retry" in p for p in unclear)


def test_ranking_stops_when_search_was_unavailable():
    unavailable = pass_b({"C1": "UNCLEAR", "C2": "UNCLEAR", "C3": "UNCLEAR"}).replace(
        "## Sources\n", "## Sources\nnone: search unavailable\n")
    probs = rank.check(selection_text(), unavailable)
    assert any("search unavailable" in p and "nothing can be ranked" in p for p in probs)
    # the tool line alone also counts
    via_tool = "## Search log\n- Search tool: UNVERIFIED: search unavailable\n\n" + pass_b({"C1": "UNCLEAR", "C2": "UNCLEAR", "C3": "UNCLEAR"})
    assert any("nothing can be ranked" in p for p in rank.check(selection_text(), via_tool))


# ---- exactly-one rule: a conflicting duplicate of any required item must be a finding (Codex round 11) ----

DUP = re.compile(r"more than on(e|ce)|exactly once")


def dup_after(text: str, anchor: str, new: str) -> str:
    """Insert a conflicting copy of a line right after the first line containing anchor."""
    lines = text.split("\n")
    i = next(k for k, ln in enumerate(lines) if anchor in ln)
    return "\n".join([*lines[: i + 1], new, *lines[i + 1:]])


LANDSCAPE_DUPS = [
    ("Search tool", lambda t: dup_after(t, "- Search tool:", "- Search tool: UNVERIFIED: search unavailable")),
    ("Window", lambda t: dup_after(t, "- Window:", "- Window: 2020-2026")),
    ("Foundational", lambda t: dup_after(t, "- Foundational:", "- Foundational: pre-1990 reviews via `kw`")),
    ("Shortlist", lambda t: dup_after(t, "Shortlist:", "Shortlist: C1, C2, C3, C4")),
    ("Verdict", lambda t: dup_after(t, "**Verdict.** PARTIAL", "**Verdict.** SOLVED")),
    ("Closest work", lambda t: dup_after(t, "**Closest work.**", "**Closest work.** none")),
    ("Gap type", lambda t: dup_after(t, "**Gap type.**", "**Gap type.** Empirical")),
    ("Why consequential", lambda t: dup_after(t, "**Why consequential.**", "**Why consequential.** Because it decides the design.")),
    ("Evidence against", lambda t: dup_after(t, "**Evidence against", "**Evidence against novelty, assumptions or feasibility.** none found")),
    ("Read past the abstract", lambda t: dup_after(t, "Read past the abstract:", "Read past the abstract: none")),
    ("### Terminology map", lambda t: dup_after(t, "### Terminology map", "### Terminology map")),
    ("### Frameworks and controversies", lambda t: dup_after(t, "### Frameworks and controversies", "### Frameworks and controversies")),
    ("### Standard evaluation methods and baselines", lambda t: dup_after(t, "### Standard evaluation", "### Standard evaluation methods and baselines")),
    ("## Search log", lambda t: t + "\n## Search log\n- Search tool: Other\n"),
    ("## Pass A: orientation", lambda t: t + "\n## Pass A: orientation\n- x\n"),
    ("## Pass B: adversarial novelty", lambda t: t + "\n## Pass B: adversarial novelty\nShortlist: C9\n"),
    ("## Sources", lambda t: t + "\n## Sources\n1. Other, https://doi.org/10.1000/o\n"),
    ("## Weakest assumption", lambda t: t + "\n" + WA),
    ("candidate block", lambda t: t.replace("### C2:", "### C1:", 1)),
    ("source number", lambda t: dup_after(t, "1. Author 1", "1. Again, https://doi.org/10.1000/dup")),
]


@pytest.mark.parametrize("label,mutate", LANDSCAPE_DUPS, ids=[d[0] for d in LANDSCAPE_DUPS])
def test_landscape_conflicting_duplicates_are_findings(label, mutate):
    base = landscape_text()
    assert landscape.check(base, CARDS) == []
    probs = landscape.check(mutate(base), CARDS)
    assert any(DUP.search(p) for p in probs), probs


def test_landscape_facts_never_return_the_first_of_two_declarations():
    sl, verdicts, probs = landscape.landscape_facts(
        dup_after(dup_after(landscape_text(), "Shortlist:", "Shortlist: C9"), "**Verdict.** PARTIAL", "**Verdict.** SOLVED"))
    assert sl == [] and verdicts["C1"] == "" and len(probs) == 2


def sel_with_all() -> str:
    return selection_text(bands_line="**Bands.** Strong >=80, Promising 65-79, Marginal 50-64, Weak <50",
                          primary="C2", backup1="C1", override="**Override reason.** C2 reuses data we already hold.")


SEL_HEAD = HEAD_W.format(20, 20, 15, 15, 10, 10, 10)

SELECTION_DUPS = [
    ("Primary", lambda t: dup_after(t, "**Primary.**", "**Primary.** C1")),
    ("Backup 1", lambda t: dup_after(t, "**Backup 1.**", "**Backup 1.** C9")),
    ("Backup 2", lambda t: dup_after(dup_after(t, "**Backup 1.**", "**Backup 2.** C1"), "**Backup 2.**", "**Backup 2.** C3")),
    ("Override reason", lambda t: dup_after(t, "**Override reason.**", "**Override reason.** Something else entirely.")),
    ("Bands", lambda t: dup_after(t, "**Bands.**", "**Bands.** Excellent >=70, Fair 40-69, Poor <40")),
    ("## Hard rejection", lambda t: t + "\n## Hard rejection\n" + HARD_HEAD + "\n"),
    ("## Scores", lambda t: t + "\n## Scores\n" + SEL_HEAD + "\n"),
    ("## Score notes", lambda t: t + "\n## Score notes\n- C1 novelty: a conflicting reason here.\n"),
    ("## Portfolio", lambda t: t + "\n## Portfolio\n**Primary.** C1\n"),
    ("## Weakest assumption", lambda t: t + "\n" + WA),
    ("Hard rejection table", lambda t: dup_after(t, "|---|---|---|---|---|---|", "\n" + HARD_HEAD + "\n|---|---|---|---|---|---|\n| C1 | yes | no | no | no | yes |")),
    ("Scores table", lambda t: dup_after(t, "|---|---|---|---|---|---|---|---|---|---|", "\n" + SEL_HEAD + "\n|---|---|---|---|---|---|---|---|---|---|")),
    ("Score note", lambda t: dup_after(t, "- C1 novelty:", "- C1 novelty: Pass B says the opposite of that.")),
    ("Hard rejection row", lambda t: dup_after(t, "| C1 | no | no | no | no | no |", "| C1 | yes | no | no | no | yes |")),
    ("Scores row", lambda t: dup_after(t, "| C1 | 5 | 4", "| C1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 20 | Weak |")),
]


@pytest.mark.parametrize("label,mutate", SELECTION_DUPS, ids=[d[0] for d in SELECTION_DUPS])
def test_selection_conflicting_duplicates_are_findings(label, mutate):
    base = sel_with_all()
    assert rank.check(base, pass_b(OK_VERDICTS)) == []
    probs = rank.check(mutate(base), pass_b(OK_VERDICTS))
    assert any(DUP.search(p) or "more than one" in p for p in probs), probs


def test_selection_consumes_validated_values_not_the_first_declaration():
    # two Primary declarations: neither is acted on, so the Portfolio has no primary
    t = dup_after(selection_text(), "**Primary.**", "**Primary.** C2")
    probs = rank.check(t, pass_b(OK_VERDICTS))
    assert any("Primary.**' appears more than once" in p for p in probs) and any("missing" in p for p in probs)


def test_rank_reports_duplicates_inside_04_too():
    land = dup_after(dup_after(pass_b(OK_VERDICTS), "Shortlist:", "Shortlist: C9"), "**Verdict.** PARTIAL", "**Verdict.** SOLVED")
    probs = rank.check(selection_text(), land)
    assert any("Shortlist:' appears more than once" in p for p in probs)
    assert any("Verdict.**' appears more than once" in p for p in probs)


# ---- live text: declarations inside comments or fenced examples do not count (Codex round 12) ----

def fenced(text: str, start: str, end: str) -> str:
    """Wrap the lines from the one containing `start` through the one containing `end` in a code fence."""
    lines = text.split("\n")
    i = next(k for k, ln in enumerate(lines) if start in ln)
    j = next(k for k in range(i, len(lines)) if end in lines[k])
    return "\n".join([*lines[:i], "```", *lines[i: j + 1], "```", *lines[j + 1:]])


def test_portfolio_only_in_a_fence_is_not_a_portfolio():
    probs = rank.check(fenced(selection_text(), "**Primary.**", "**Backup 1.**"), pass_b(OK_VERDICTS))
    assert any("Primary" in p and "missing" in p for p in probs)
    assert any("Backup 1" in p and "missing" in p for p in probs)
    commented = selection_text().replace("**Primary.** C1", "<!-- **Primary.** C1 -->")
    assert any("Primary" in p for p in rank.check(commented, pass_b(OK_VERDICTS)))


def test_card_heading_in_a_fenced_example_is_not_a_card():
    cards = CARDS + "\n```\n### C9: an example card\n```\n<!--\n### C8: commented\n-->\n"
    t = landscape_text(shortlist="C1, C2, C9", blocks=("C1", "C2", "C9"))
    assert any("C9" in p and "not a card" in p for p in landscape.check(t, cards))
    assert landscape.card_ids(cards) == {"C1", "C2", "C3", "C4"}
    assert any("never closed" in p for p in landscape.check(landscape_text(), CARDS + "\n```\n### C9: x\n"))


def test_04_declarations_in_fences_or_comments_do_not_count():
    sl = landscape_text().replace("Shortlist: C1, C2, C3", "<!-- Shortlist: C1, C2, C3 -->")
    assert any("Shortlist" in p for p in landscape.check(sl))
    fenced_verdict = fenced(landscape_text(), "### C1:", "**Verdict.**")
    assert landscape.check(fenced_verdict) != []
    # rank_ideas reads 04 through the same filter: a verdict only inside a fence is not a verdict
    probs = rank.check(selection_text(), fenced(pass_b(OK_VERDICTS), "### C1:", "**Verdict.**"))
    assert any("C1" in p for p in probs)
    assert any("never closed" in p for p in landscape.check(landscape_text() + "\n<!-- oops\n"))
    assert any("never closed" in p for p in rank.check(selection_text() + "\n```\n"))


# ---- Sources minors ----

def test_read_past_abstract_numbers_must_exist_in_sources():
    ok = landscape_text()
    assert landscape.check(ok) == []
    assert any("cites source 99" in p for p in landscape.check(ok.replace("Read past the abstract: 1, 2, 3", "Read past the abstract: 1, 99")))
    assert landscape.check(ok.replace("Read past the abstract: 1, 2, 3", "Read past the abstract: none")) == []
    assert any("needs source numbers" in p for p in landscape.check(ok.replace("Read past the abstract: 1, 2, 3", "Read past the abstract: several")))


def test_leading_zero_source_numbers_rejected():
    probs = landscape.check(landscape_text(src_extra="015. Jones, https://doi.org/10.1000/j\n"))
    assert any("leading zero" in p for p in probs)
    assert any("leading zero" in p for p in landscape.check(landscape_text().replace("1. Author 1", "01. Author 1", 1)))


def test_a_revised_candidate_replaces_the_solved_one_on_a_full_shortlist(tmp_path):
    """SKILL.md step 5: C3 was SOLVED, its narrowed version C6 takes its place and C3 stays in 03."""
    ids = ("C1", "C2", "C4", "C5", "C6")
    cards = CARDS.replace("## Portfolio note", "### C5: idea 5\n**Operation.** x\n\n### C6: idea 3, narrowed\n**Operation.** x\n\n## Portfolio note")
    land = landscape_text(shortlist=", ".join(ids), blocks=ids).replace("| Smith 2019 |", "| C3 (SOLVED by Smith 2019) |")
    done = run("landscape_check.py", land, tmp_path, cards=cards)
    assert done.returncode == 0, done.stdout + done.stderr
    six = land.replace("Shortlist: ", "Shortlist: C3, ").replace("## Sources", block("C3", "SOLVED") + "## Sources")
    assert "found 6" in run("landscape_check.py", six, tmp_path, cards=cards).stdout
    sel = selection_text(rej3="no", c3=(4, 3, 3, 3, 3, 3, 3), hard_rows="\n".join(
        f"| {c} | no | no | no | {'yes' if c in ('C4', 'C5') else 'no'} | {'yes' if c in ('C4', 'C5') else 'no'} |" for c in ids)).replace("C3", "C6")
    ranked = run_rank(sel, land, tmp_path)
    assert ranked.returncode == 0, ranked.stdout + ranked.stderr
