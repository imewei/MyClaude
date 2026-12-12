"""Tests for falsifiable-claim claim_check.py (Stages 6 and 7)."""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[2] / "plugins/research-suite/skills/falsifiable-claim"
_spec = importlib.util.spec_from_file_location("claim_check", SKILL / "scripts/claim_check.py")
assert _spec and _spec.loader
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)

UNC = """
## Weakest assumption
- Assumption: The noise floor of the instrument is as specified.
- Collapses the idea if wrong: yes
- Cheapest test: Measure a blank sample once.
- Changes direction if resolved: no
"""

SEVEN = {
    "Context": "Rheo-XPCS resolves two-time correlations in colloidal gels at 1 ms (UNVERIFIED).",
    "Limitation": "Ensemble-averaged rheology hides eigenmode structure before flocculation.",
    "Consequence": "Batteries slurries are discarded because onset is detected too late.",
    "Knowledge gap": "It is unknown whether the spectral gap collapses before the G'/G'' crossover.",
    "Central insight": "Gap collapse should precede flocculation because bond exchange slows relative to shear.",
    "Evidence": "We will compare gap-based lead time against the crossover predictor on held-out runs.",
    "Contribution": "Process control could act 30 s earlier on slurry batches.",
}


def argument(**over: str) -> str:
    s = {**SEVEN, **over}
    body = "\n\n".join(f"## {i}. {k}\n{s[k]}" for i, k in enumerate(SEVEN, 1))
    return f"# 06\n\n## Primary idea\nC2: Spectral gap precursor\n\n{body}\n\n## Pitch\n{' '.join(s.values())}\n{UNC}"


AIMS = """| Aim | Purpose | Question | Hypothesis or proposition | Methodology | Data | Success criteria | Limitations | Alternative strategy |
|---|---|---|---|---|---|---|---|---|
| Aim 1 | Characterize | Does the gap exist? | H1 | XPCS runs | Beamline data | Gap seen in 80% of runs | One material | Use simulation |
| Aim 2 | Explain | Why? | P1 | Linear stability | Literature | Limit recovered | Idealized | Fit instead |
| Aim 3 | Validate | Does it generalize? | H2 | Second system | New batches | Lead time above 30 s | Small n | Report as exploratory |
"""
FEAS = """| Quantity | Estimate | Floor or budget | Verdict |
|---|---|---|---|
| Gap collapse vs noise | 1 order of magnitude | 5% | reachable |
| Beamtime | 3 days | 5 days | reachable |

**Verdict.** reachable
"""
HYP = "**ID.** K1\n**Type.** hypothesis\n**Claim.** Under shear, gap collapse precedes onset.\n**Refuted if.** Lead time is below 30 s in more than 5% of runs."
PROP = "**ID.** K1\n**Type.** proposition\n**Claim.** The gap closes as a bond-exchange rate crosses the shear rate.\n**Fails if.** The derived limit does not recover the Maxwell result."
EVAL = "**ID.** K1\n**Type.** evaluation-criteria\n**Claim.** A feedback controller can delay onset.\n**Evaluation criteria.** Onset delayed by at least 60 s at fixed loading versus the baseline."


def architecture(claim: str = HYP, aims: str = AIMS, feas: str = FEAS, dep: str = "If Aim 1 is negative, Aim 2 still yields a theory.",
                 theory: str = "Needed: yes, because Aim 2 explains a mechanism in a formalizable system.") -> str:
    return f"""# 07

## Overarching objective
Predict flocculation onset from correlation data.

## Central question
Does gap collapse precede flocculation onset?

## Central claim
{claim}

## Aims
{aims}
## Dependency check
{dep}

## Feasibility screen
{feas}
## Theory track
{theory}
{UNC}"""


def test_good_stage6_passes() -> None:
    assert cc.check(argument(), 6) == []


@pytest.mark.parametrize("claim", [HYP, PROP, EVAL])
def test_good_stage7_passes_for_each_type(claim: str) -> None:
    assert cc.check(architecture(claim), 7) == []


def test_missing_because_clause() -> None:
    out = cc.check(argument(**{"Central insight": "We will apply operator regression to correlation data."}), 6)
    assert any("because" in p for p in out)


def test_identical_insight_and_evidence() -> None:
    same = "Gap collapse should precede flocculation because bond exchange slows."
    out = cc.check(argument(**{"Central insight": same, "Evidence": same}), 6)
    assert any("same sentence" in p for p in out)


def test_multi_sentence_section_and_missing_section() -> None:
    out = cc.check(argument(Context="It is known. It is also true."), 6)
    assert any("single sentence" in p for p in out)
    assert any("missing section '## 3. Consequence'" in p for p in cc.check(argument().replace("## 3. Consequence", "## Why"), 6))


def test_decimal_and_abbreviation_not_split() -> None:
    assert cc.sentence_count("Noise is 0.5% e.g. at 1 ms vs. 2 ms.") == 1


def test_stage6_needs_pitch_and_uncertainty() -> None:
    assert any("Pitch" in p for p in cc.check(argument().replace("## Pitch", "## Summary"), 6))
    assert any("Weakest assumption" in p for p in cc.check(argument().replace("## Weakest assumption", "## Other"), 6))


def test_pitch_must_equal_the_seven_sentences() -> None:
    swapped = argument().replace(f"## Pitch\n{' '.join(SEVEN.values())}", "## Pitch\nAn unrelated pitch.")
    assert any("Pitch" in p and "joined in order" in p for p in cc.check(swapped, 6))
    reordered = argument().replace(f"## Pitch\n{' '.join(SEVEN.values())}", f"## Pitch\n{' '.join(reversed(list(SEVEN.values())))}")
    assert any("joined in order" in p for p in cc.check(reordered, 6))
    # case, whitespace and trailing punctuation are ignored
    loose = argument().replace(f"## Pitch\n{' '.join(SEVEN.values())}", f"## Pitch\n{'  '.join(v.rstrip('.').upper() for v in SEVEN.values())}")
    assert cc.check(loose, 6) == []


def test_literature_claims_need_locator_or_unverified() -> None:
    assert any("'Context'" in p and "locator" in p for p in cc.check(argument(Context="Rheo-XPCS resolves two-time correlations."), 6))
    ok = argument(Context="Rheo-XPCS resolves two-time correlations (doi:10.1000/xyz).")
    assert cc.check(ok, 6) == []
    cited = argument(Limitation="Ensemble rheology hides eigenmodes, as Smith et al. reported.")
    assert any("'Limitation'" in p for p in cc.check(cited, 6))


@pytest.mark.parametrize("ctx", ["Resolves correlations (DOI).", "Resolves correlations (arXiv).", "Resolves correlations (doi: pending).",
                                 "Resolves correlations (arXiv:12).", "Resolves correlations (10.5/x)."])
def test_bare_locator_words_are_not_locators(ctx: str) -> None:
    assert any("'Context'" in p and "locator" in p for p in cc.check(argument(Context=ctx), 6))


@pytest.mark.parametrize("ctx", ["Resolves correlations (arXiv:2301.01234).", "Resolves correlations (https://doi.org/10.1000/xyz).",
                                 "Resolves correlations (10.1000/abc.def)."])
def test_real_locators_accepted(ctx: str) -> None:
    assert cc.check(argument(Context=ctx), 6) == []


LANDSCAPE = "## Sources\n1. Smith 2020, doi:10.1000/x\n2. unverified: Lee 2021\n3. Paper without locator\n"
FRAGS = "## Fragments\n| ID | Fragment | Category | Status |\n|---|---|---|---|\n| F1 | drift | Observation | fact |\n\n## Empty categories\nF5 is mentioned here only.\n"


def test_numbered_reference_must_resolve_to_a_sourced_entry() -> None:
    ctx = argument(Context="Rheo-XPCS resolves two-time correlations [2].")
    assert cc.check(ctx, 6, landscape=LANDSCAPE) == []
    assert any("[2]" in p and "not a sourced entry" in p for p in cc.check(ctx, 6, landscape="## Sources\n1. a\n"))
    assert any("no --landscape" in p for p in cc.check(ctx, 6))
    # an unlabeled row (no locator, no UNVERIFIED) is not a source record
    unlabeled = argument(Context="Rheo-XPCS resolves two-time correlations [3].")
    assert any("[3]" in p and "not a sourced entry" in p for p in cc.check(unlabeled, 6, landscape=LANDSCAPE))


def test_duplicate_source_numbers_make_a_reference_ambiguous() -> None:
    ctx = argument(Context="Rheo-XPCS resolves two-time correlations [1].")
    dup = "## Sources\n1. Smith 2020, doi:10.1000/x\n1. Other 2021, doi:10.1000/y\n2. Lee, unverified\n"
    assert any("[1]" in p and "more than once" in p for p in cc.check(ctx, 6, landscape=dup))
    # a unique number in the same list still resolves
    assert cc.check(argument(Context="Rheo-XPCS resolves two-time correlations [2]."), 6, landscape=dup) == []


def test_unparseable_landscape_is_a_finding_not_a_crash() -> None:
    ctx = argument(Context="Rheo-XPCS resolves two-time correlations [1].")
    for bad in ("", "no sources heading here", "## Sources\n- bullet, not numbered\n"):
        assert any("no numbered '## Sources' list" in p for p in cc.check(ctx, 6, landscape=bad)), bad


def test_dangling_reference_is_caught_even_with_a_direct_locator() -> None:
    both = argument(Context="Rheo-XPCS resolves correlations (https://doi.org/10.1000/x) [299].")
    assert any("[299]" in p for p in cc.check(both, 6, landscape=LANDSCAPE))
    # and in a sentence that needs no source at all
    quiet = argument(Consequence="Slurries are discarded because onset is detected too late [299].")
    assert any("Consequence" in p and "[299]" in p for p in cc.check(quiet, 6, landscape=LANDSCAPE))
    fid = argument(Context="Drift (F9) matches https://doi.org/10.1000/x and UNVERIFIED claims.")
    assert any("F9" in p for p in cc.check(fid, 6, primitives=FRAGS))


def test_project_observation_cited_by_fragment_id() -> None:
    obs = argument(Context="The signal drifts after day 3 in our own logs (F1).")
    assert cc.check(obs, 6) == []
    assert cc.check(obs, 6, primitives=FRAGS) == []
    assert any("F1" in p and "Fragments" in p for p in cc.check(obs, 6, primitives=FRAGS.replace("| F1 |", "| F2 |")))
    # F5 appears in prose outside the Fragments table, which does not make it a fragment
    prose = argument(Context="The signal drifts after day 3 in our own logs (F5).")
    assert any("F5" in p for p in cc.check(prose, 6, primitives=FRAGS))
    # an F-id does not excuse a sentence that also attributes a result to the literature
    mixed = argument(Context="The drift (F1) was reported by Smith et al. in colloids.")
    assert any("locator" in p for p in cc.check(mixed, 6, primitives=FRAGS))


def test_refuted_if_accepts_event_order_and_absence() -> None:
    for clause in ("Gap collapse does not precede the G'/G'' crossover in the held-out runs.",
                   "Spectral gap collapse is not observed before onset in any run."):
        assert cc.check(architecture(HYP.replace("Lead time is below 30 s in more than 5% of runs.", clause)), 7) == []


def test_central_claim_needs_stable_id() -> None:
    no_id = HYP.replace("**ID.** K1\n", "")
    assert any("**ID.**" in p for p in cc.check(architecture(no_id), 7))
    assert any("**ID.**" in p for p in cc.check(architecture(HYP.replace("K1", "[K1: id]")), 7))


def test_hypothesis_without_number() -> None:
    claim = HYP.replace("below 30 s in more than 5% of runs", "not clearly better")
    assert any("no number" in p for p in cc.check(architecture(claim), 7))


def test_no_failure_condition_at_all() -> None:
    for t in ("proposition", "evaluation-criteria"):
        claim = f"**Type.** {t}\n**Claim.** Something is true."
        assert any("Fails if" in p for p in cc.check(architecture(claim), 7))
    assert any("Refuted if" in p for p in cc.check(architecture("**Type.** hypothesis\n**Claim.** Something."), 7))


def test_bad_claim_type() -> None:
    assert any("Type must be" in p for p in cc.check(architecture(HYP.replace("hypothesis", "conjecture", 1)), 7))


def test_aims_table_problems() -> None:
    assert any("columns" in p for p in cc.check(architecture(aims=AIMS.replace("Alternative strategy", "Plan B")), 7))
    rows = "".join(f"| Aim {i} | a | b | c | d | e | f | g | h |\n" for i in range(4, 10))
    header = AIMS.split("\n", 2)[:2]
    assert any("1 to 5" in p for p in cc.check(architecture(aims="\n".join(header) + "\n" + rows), 7))
    assert any("empty or placeholder" in p for p in cc.check(architecture(aims=AIMS.replace("Gap seen in 80% of runs", "[criteria]")), 7))


def test_dependency_and_theory_track() -> None:
    assert any("Dependency check" in p for p in cc.check(architecture(dep="[what survives]"), 7))
    assert any("Needed" in p for p in cc.check(architecture(theory="Maybe."), 7))
    assert any("reason" in p for p in cc.check(architecture(theory="Needed: no"), 7))


def test_feasibility_verdicts() -> None:
    bare = FEAS.replace("| 3 days | 5 days | reachable |", "| 3 days | 5 days | unknown |")
    assert any("what is missing" in p for p in cc.check(architecture(feas=bare), 7))
    ok = FEAS.replace("| 3 days | 5 days | reachable |", "| 3 days | 5 days | unknown: beamtime allocation not confirmed |")
    assert cc.check(architecture(feas=ok), 7) == []
    below = FEAS.replace("| 5% | reachable |", "| 5% | below the noise floor |")
    assert any("below the noise floor" in p for p in cc.check(architecture(feas=below), 7))
    assert any("verdict must be" in p for p in cc.check(architecture(feas=FEAS.replace("reachable |\n| Beamtime", "fine |\n| Beamtime")), 7))
    assert any("Verdict" in p for p in cc.check(architecture(feas=FEAS.split("**Verdict.**")[0]), 7))


@pytest.mark.parametrize("name,stage", [("argument_template.md", 6), ("architecture_template.md", 7)])
def test_unfilled_templates_fail(name: str, stage: int) -> None:
    assert len(cc.check((SKILL / "templates" / name).read_text(encoding="utf-8"), stage)) >= 5


def test_bad_stage_raises() -> None:
    with pytest.raises(ValueError):
        cc.check("", 5)


def test_cli_exit_codes(tmp_path: Path) -> None:
    script = str(SKILL / "scripts/claim_check.py")
    good = tmp_path / "06_argument.md"
    good.write_text(argument(), encoding="utf-8")
    bad = tmp_path / "07_architecture.md"
    bad.write_text("# empty", encoding="utf-8")

    def run(*a: str) -> int:
        return subprocess.run([sys.executable, script, *a], capture_output=True, text=True, check=False).returncode

    assert run("--stage", "6", str(good)) == 0
    assert run(str(good)) == 0  # stage from file name
    assert run(str(bad)) == 1
    assert run() == 2
    assert run("--stage", "6", str(tmp_path / "nope.md")) == 2
    assert run("--stage", "5", str(good)) == 2
    land = tmp_path / "04.md"
    land.write_text("## Sources\n1. Smith, doi:10.1000/x\n", encoding="utf-8")
    cited = tmp_path / "06_cited.md"
    cited.write_text(argument(Context="Known results exist [1]."), encoding="utf-8")
    assert run("--stage", "6", str(cited), "--landscape", str(land)) == 0
    assert run("--stage", "6", str(cited)) == 1
    prim = tmp_path / "01.md"
    prim.write_text(FRAGS, encoding="utf-8")
    obs = tmp_path / "06_obs.md"
    obs.write_text(argument(Context="Our own logs drift after day 3 (F1)."), encoding="utf-8")
    assert run("--stage", "6", str(obs), "--primitives", str(prim)) == 0
    obs.write_text(argument(Context="Our own logs drift after day 3 (F5)."), encoding="utf-8")
    assert run("--stage", "6", str(obs), "--primitives", str(prim)) == 1


FORMS = "a number or threshold, an event-order criterion, or a named absent observable"


@pytest.mark.parametrize("path", ["SKILL.md", "templates/architecture_template.md", "templates/claim_schema.md"])
def test_docs_state_the_same_three_refuted_if_forms(path: str) -> None:
    assert FORMS in (SKILL / path).read_text(encoding="utf-8")


def test_template_example_forms_pass_the_checker() -> None:
    tmpl = (SKILL / "templates/architecture_template.md").read_text(encoding="utf-8")
    examples = re.search(r"Example forms: (.*?)\.\]", tmpl)
    assert examples
    for clause in examples.group(1).split("; "):
        text = architecture(HYP.replace("Lead time is below 30 s in more than 5% of runs.", clause[0].upper() + clause[1:] + "."))
        assert cc.check(text, 7) == [], clause


@pytest.mark.parametrize("path", ["SKILL.md", "templates/architecture_template.md", "templates/claim_schema.md"])
def test_docs_do_not_demand_a_number_only(path: str) -> None:
    text = (SKILL / path).read_text(encoding="utf-8").lower()
    assert "a missing number is not" not in text
    assert "numeric threshold" not in text


def test_published_stage6_command_passes_landscape_and_primitives() -> None:
    cmd = next(ln for ln in (SKILL / "SKILL.md").read_text(encoding="utf-8").splitlines() if "claim_check.py" in ln and "--stage 6" in ln)
    assert "--landscape" in cmd and "--primitives" in cmd


SEL = "## Portfolio\n**Primary.** C2\n**Backup 1.** C1\n**Backup 2.** none\n"
CANDS = "### C1: first\n\n**Operation.** x\n\n### C2: Spectral gap precursor\n\n**Operation.** y\n\n## Portfolio note\nn\n"


def test_primary_must_equal_stage5_and_have_a_stage3_card() -> None:
    assert cc.check(argument(), 6, selection=SEL, candidates=CANDS) == []
    # a backup substituted for the selected primary
    backup = argument().replace("C2: Spectral gap precursor", "C1: first")
    assert any("Stage 5 selected C2" in p for p in cc.check(backup, 6, selection=SEL, candidates=CANDS))
    # C99 has no card, and is not the selected primary either
    ghost = argument().replace("C2: Spectral gap precursor", "C99: ghost")
    out = cc.check(ghost, 6, selection=SEL, candidates=CANDS)
    assert any("C99" in p and "Stage 5 selected C2" in p for p in out)
    assert any("no '### C99:' card" in p for p in out)
    # selection primary is C99 as well: still needs a card
    assert any("no '### C99:' card" in p for p in cc.check(ghost, 6, selection=SEL.replace("C2", "C99"), candidates=CANDS))
    assert any("no readable" in p for p in cc.check(argument(), 6, selection="## Portfolio\nnothing\n"))


def test_direct_locator_must_be_in_the_landscape_sources() -> None:
    new = argument(Context="Rheo-XPCS resolves two-time correlations (https://example.org/new-paper).")
    out = cc.check(new, 6, landscape=LANDSCAPE)
    assert any("example.org/new-paper" in p and "Stage 4 first" in p for p in out)
    assert cc.check(new, 6) == []  # nothing to resolve against without --landscape
    listed = "## Sources\n1. New, https://example.org/new-paper\n"
    assert cc.check(new, 6, landscape=listed) == []
    assert cc.check(argument(Context="Resolves correlations (https://example.org/new-paper), UNVERIFIED."), 6, landscape=LANDSCAPE) == []
    # a DOI written as a resolver URL matches the bare DOI in Sources; an unlisted DOI or arXiv id does not
    assert cc.check(argument(Context="Resolves correlations (https://doi.org/10.1000/x)."), 6, landscape=LANDSCAPE) == []
    assert any("10.1000/zzz" in p for p in cc.check(argument(Context="Resolves correlations (doi:10.1000/zzz)."), 6, landscape=LANDSCAPE))
    assert any("2301.01234" in p for p in cc.check(argument(Context="Resolves correlations (arXiv:2301.01234)."), 6, landscape=LANDSCAPE))
    assert cc.check(argument(Context="Resolves correlations (arXiv:2301.01234)."), 6, landscape=LANDSCAPE + "4. Lee, arXiv:2301.01234\n") == []


INSIGHT = SEVEN["Central insight"]


def _anchored(claim: str = HYP, primary: str = "C2", insight: str = INSIGHT) -> str:
    return architecture(claim + f"\n**Primary.** {primary}\n**Central insight.** {insight}")


def test_stage7_carries_primary_and_central_insight_from_stage6() -> None:
    arg = argument()
    assert cc.check(_anchored(), 7, argument=arg) == []
    assert cc.check(_anchored(insight="  " + INSIGHT.replace(" because ", "\n because ")), 7, argument=arg) == []  # whitespace only
    assert any("Primary is C1" in p for p in cc.check(_anchored(primary="C1"), 7, argument=arg))
    changed = "FIFO batching should raise throughput because queues drain faster."
    assert any("verbatim" in p for p in cc.check(_anchored(insight=changed), 7, argument=arg))
    assert any("**Primary.**" in p for p in cc.check(architecture(HYP), 7, argument=arg))
    assert any("**Central insight.**" in p for p in cc.check(architecture(HYP + "\n**Primary.** C2"), 7, argument=arg))
    assert cc.check(architecture(HYP), 7) == []  # anchors are only checked when 06 is supplied


def test_cli_selection_candidates_argument(tmp_path: Path) -> None:
    script = str(SKILL / "scripts/claim_check.py")

    def run(*a: str) -> int:
        return subprocess.run([sys.executable, script, *a], capture_output=True, text=True, check=False).returncode

    arg, sel, cands, a07 = (tmp_path / n for n in ("06_argument.md", "05_selection.md", "03_candidates.md", "07_architecture.md"))
    arg.write_text(argument(), encoding="utf-8")
    sel.write_text(SEL, encoding="utf-8")
    cands.write_text(CANDS, encoding="utf-8")
    a07.write_text(_anchored(), encoding="utf-8")
    assert run("--stage", "6", str(arg), "--selection", str(sel), "--candidates", str(cands)) == 0
    sel.write_text(SEL.replace("C2", "C1"), encoding="utf-8")
    assert run("--stage", "6", str(arg), "--selection", str(sel), "--candidates", str(cands)) == 1
    assert run("--stage", "7", str(a07), "--argument", str(arg)) == 0
    a07.write_text(_anchored(primary="C1"), encoding="utf-8")
    assert run("--stage", "7", str(a07), "--argument", str(arg)) == 1
    assert run("--stage", "7", str(a07), "--argument", str(tmp_path / "nope.md")) == 2


def test_central_claim_must_have_exactly_one_id_line() -> None:
    two = HYP.replace("**ID.** K1\n", "**ID.** K1\n**ID.** K2\n")
    assert any("2 **ID.** fields" in p for p in cc.check(architecture(two), 7))
    assert any("**ID.**" in p for p in cc.check(architecture(HYP.replace("**ID.** K1\n", "")), 7))
    assert not any("**ID.** lines" in p for p in cc.check(architecture(HYP), 7))


FULL_CLAIM = (
    "**Primary.** C2\n**Central insight.** " + SEVEN["Central insight"] + "\n" + HYP
    + "\n**Fails if.** The derived limit does not recover the Maxwell result.\n**Evaluation criteria.** Onset delayed by at least 60 s."
)


def test_every_required_section_and_field_is_read_exactly_once() -> None:
    """A conflicting duplicate of any section or field must be a finding, whatever the original says."""
    good6, good7 = argument(), architecture(FULL_CLAIM)
    assert cc.check(good6, 6) == [] and cc.check(good7, 7, argument=good6) == []
    for name in cc.STAGE6_SECTIONS:
        out = cc.check(good6 + f"\n## {name}\nA conflicting second version.\n", 6)
        assert any(f"duplicate section '## {name}'" in p for p in out), name
    for name in cc.STAGE7_SECTIONS:
        out = cc.check(good7 + f"\n## {name}\nA conflicting second version.\n", 7, argument=good6)
        assert any(f"duplicate section '## {name}'" in p for p in out), name
    for name in cc.CLAIM_FIELDS:
        dup = good7.replace("\n## Aims", f"\n**{name}.** K2 conflicting second value\n\n## Aims", 1)
        assert any(f"has 2 **{name}.** fields" in p for p in cc.check(dup, 7, argument=good6)), name
    # one-per-section lines and tables
    assert any("2 **Verdict.** fields" in p for p in cc.check(good7.replace("**Verdict.** reachable", "**Verdict.** reachable\n**Verdict.** below the noise floor"), 7))
    assert any("more than one 'Needed:'" in p for p in cc.check(good7.replace("## Weakest assumption", "Needed: no, because x y z.\n\n## Weakest assumption"), 7))
    assert any("Aims has more than one table" in p for p in cc.check(good7.replace("## Dependency check", AIMS + "\n## Dependency check"), 7))
    # inputs read from other stages
    assert any("more than one '**Primary.**'" in p for p in cc.check(good6, 6, selection=SEL + "**Primary.** C1\n", candidates=CANDS))
    assert any("2 '### C2:' cards" in p for p in cc.check(good6, 6, selection=SEL, candidates=CANDS + "### C2: again\n"))
    assert any("04_landscape.md: duplicate section '## Sources'" in p for p in cc.check(good6, 6, landscape=LANDSCAPE + "\n## Sources\n1. x\n"))
    assert any("01_primitives.md: duplicate section '## Fragments'" in p for p in cc.check(good6, 6, primitives=FRAGS + "\n## Fragments\n| F9 | x |\n"))
    assert any("06_argument.md: duplicate section '## Primary idea'" in p for p in cc.check(good7, 7, argument=good6 + "\n## Primary idea\nC1: other\n"))


def test_comments_and_fences_do_not_satisfy_declarations() -> None:
    # Stage 6: the only '## Primary idea' sits in a fenced example
    fenced = argument().replace("## Primary idea\nC2: Spectral gap precursor", "```\n## Primary idea\nC2: Spectral gap precursor\n```")
    assert any("Primary idea" in p for p in cc.check(fenced, 6))
    commented = argument().replace("## 3. Consequence", "<!--\n## 3. Consequence", 1).replace("## 4. Knowledge gap", "-->\n## 4. Knowledge gap", 1)
    assert any("missing section '## 3. Consequence'" in p for p in cc.check(commented, 6))
    # Stage 7: the central claim fields inside a comment
    assert any("Type must be" in p for p in cc.check(architecture("<!-- " + HYP + " -->"), 7))
    # cross-artifact reads
    fenced_cards = "```\n" + CANDS + "```\n"
    assert any("no '### C2:' card" in p for p in cc.check(argument(), 6, selection=SEL, candidates=fenced_cards))
    commented_sel = "<!--\n" + SEL + "-->\n"
    assert any("no readable" in p for p in cc.check(argument(), 6, selection=commented_sel))
    assert any("no numbered '## Sources' list" in p for p in cc.check(argument(Context="Known results [1]."), 6, landscape="```\n## Sources\n1. a, UNVERIFIED\n```\n"))
    assert any("not a row of the Stage 1" in p for p in cc.check(argument(Context="Our logs drift (F1)."), 6, primitives="```\n" + FRAGS + "```\n"))
    fenced_arg = "```\n" + argument() + "```\n"
    out = cc.check(_anchored(), 7, argument=fenced_arg)
    assert any("no live '## Primary idea'" in p for p in out) and any("no live '## 5. Central insight'" in p for p in out)


def test_unterminated_comment_or_fence_is_reported() -> None:
    assert any("this file: an HTML comment is never closed" in p for p in cc.check(argument() + "\n<!-- open", 6))
    assert any("this file: a fenced code block is never closed" in p for p in cc.check(architecture(HYP) + "\n```\n", 7))
    for label, kw in (("04_landscape.md", "landscape"), ("01_primitives.md", "primitives"), ("05_selection.md", "selection"), ("03_candidates.md", "candidates")):
        assert any(f"{label}: a fenced code block is never closed" in p for p in cc.check(argument(), 6, **{kw: "x\n```\nopen"})), label
    assert any("06_argument.md: an HTML comment is never closed" in p for p in cc.check(architecture(HYP), 7, argument="<!-- open"))


def test_primary_is_read_from_the_portfolio_section_only() -> None:
    # C2 appears only in Score notes; the live Portfolio says C1
    sel = "## Score notes\n**Primary.** C2 was close.\n\n## Portfolio\n**Primary.** C1\n**Backup 1.** C2\n"
    out = cc.check(argument(), 6, selection=sel, candidates=CANDS)
    assert any("Stage 5 selected C1" in p for p in out)
    # no Portfolio section at all: a Primary elsewhere does not count
    assert any("'## Portfolio' has no readable" in p for p in cc.check(argument(), 6, selection="## Score notes\n**Primary.** C2\n"))
    assert any("05_selection.md: duplicate section '## Portfolio'" in p for p in cc.check(argument(), 6, selection=SEL + "\n## Portfolio\n**Primary.** C2\n"))
    assert any("'## Portfolio' has more than one" in p for p in cc.check(argument(), 6, selection=SEL + "**Primary.** C1\n"))
