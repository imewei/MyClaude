"""Tests for research-spark's workspace_check.py (whole-workspace gate)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

PLUGIN = Path(__file__).resolve().parents[2] / "plugins" / "research-suite"
SCRIPT = PLUGIN / "skills" / "research-spark" / "scripts" / "workspace_check.py"

_spec = importlib.util.spec_from_file_location("workspace_check", SCRIPT)
assert _spec is not None and _spec.loader is not None
wc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wc)

STUB = '''import json, os, sys
from pathlib import Path
with open(os.environ["STUB_LOG"], "a", encoding="utf-8") as f:
    f.write(json.dumps([Path(__file__).name] + sys.argv[1:]) + "\\n")
marker = Path(__file__).with_name("exit")
code = int(marker.read_text()) if marker.is_file() else 0
if code:
    print("stub finding")
sys.exit(code)
'''
STUB_PATHS = [
    "skills/spark-articulator/scripts/spark_check.py",
    "skills/landscape-scanner/scripts/landscape_check.py",
    "skills/landscape-scanner/scripts/rank_ideas.py",
    "skills/falsifiable-claim/scripts/claim_check.py",
    "skills/experiment-designer/scripts/evidence_check.py",
    "skills/premortem-critique/scripts/review_check.py",
    "skills/_research-commons/scripts/style_lint.py",
]


def make_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "proj"
    (ws / "artifacts").mkdir(parents=True)
    (ws / "_state.yaml").write_text("schema: 2\nstale: []\n", encoding="utf-8")
    for name in wc.ARTIFACTS.values():
        (ws / "artifacts" / name).write_text("# stub\n", encoding="utf-8")
    return ws


@pytest.fixture
def stub_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "plugin"
    for rel in STUB_PATHS:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(STUB, encoding="utf-8")
    monkeypatch.setenv("STUB_LOG", str(tmp_path / "calls.jsonl"))
    return root


def calls(tmp_path: Path) -> list[list[str]]:
    return [json.loads(ln) for ln in (tmp_path / "calls.jsonl").read_text().splitlines()]


def test_all_pass_runs_stages_in_order_with_cross_artifact_flags(tmp_path: Path, stub_root: Path):
    ws = make_workspace(tmp_path)
    assert wc.check(ws, stub_root) == []
    a = lambda n: str(ws / "artifacts" / wc.ARTIFACTS[n])
    checks = [c for c in calls(tmp_path) if c[0] != "style_lint.py"]
    assert checks == [
        ["spark_check.py", "--stage", "1", a(1)],
        ["spark_check.py", "--stage", "2", a(2), "--primitives", a(1)],
        ["spark_check.py", "--stage", "3", a(3), "--primitives", a(1), "--map", a(2)],
        ["landscape_check.py", "--candidates", a(3), a(4)],
        ["rank_ideas.py", "--landscape", a(4), a(5)],
        ["claim_check.py", "--stage", "6", a(6), "--landscape", a(4), "--primitives", a(1), "--selection", a(5), "--candidates", a(3)],
        ["claim_check.py", "--stage", "7", a(7), "--argument", a(6)],
        ["evidence_check.py", "--architecture", a(7), "--landscape", a(4), a(8)],
        ["review_check.py", "--gate", "--architecture", a(7), "--selection", a(5), "--state", str(ws / "_state.yaml"), a(9)],
    ]
    linted = [c[-1] for c in calls(tmp_path) if c[0] == "style_lint.py"]
    assert linted == [a(n) for n in range(1, 10)]


def test_failing_stage_is_reported_with_its_number(tmp_path: Path, stub_root: Path):
    ws = make_workspace(tmp_path)
    (stub_root / "skills/experiment-designer/scripts/exit").write_text("1")
    problems = wc.check(ws, stub_root)
    assert problems == ["stage 8 [evidence_check]: stub finding"]


def test_gate_failure_is_stage_nine(tmp_path: Path, stub_root: Path):
    ws = make_workspace(tmp_path)
    (stub_root / "skills/premortem-critique/scripts/exit").write_text("1")
    assert all(p.startswith("stage 9 [review_check --gate]") for p in wc.check(ws, stub_root))


def test_usage_error_exit_is_reported_not_swallowed(tmp_path: Path, stub_root: Path):
    ws = make_workspace(tmp_path)
    (stub_root / "skills/landscape-scanner/scripts/exit").write_text("2")
    problems = wc.check(ws, stub_root)
    assert any(p.startswith("stage 4 ") and "usage or unreadable" in p for p in problems)
    assert any(p.startswith("stage 5 ") for p in problems)


def test_missing_artifact_fails_its_stage_and_dependents(tmp_path: Path, stub_root: Path):
    ws = make_workspace(tmp_path)
    (ws / "artifacts" / "03_candidates.md").unlink()
    stages = {int(p.split()[1]) for p in wc.check(ws, stub_root)}
    assert stages == {3, 4, 6}


def test_main_exit_codes(tmp_path: Path, stub_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    ws = make_workspace(tmp_path)
    orig = wc.check
    monkeypatch.setattr(wc, "check", lambda w: orig(w, stub_root))
    assert wc.main(["wc", str(ws)]) == 0
    (stub_root / "skills/falsifiable-claim/scripts/exit").write_text("1")
    assert wc.main(["wc", str(ws)]) == 1
    assert "FAILED at stage(s) 6, 7" in capsys.readouterr().out
    assert wc.main(["wc"]) == 2
    assert wc.main(["wc", str(tmp_path / "nowhere")]) == 2


# --- one coherent nine-artifact workspace ---------------------------------
# Toy idea: a sensor signal drifts after day 3; the primary idea C1 tests whether
# sensor aging explains it. Ids are consistent across artifacts: F1-F8
# (01), D1-D3 (02), C1-C5 (03), sources [1]-[14] (04), primary C1 and backup
# C2 (05), central claim K1 (07, 08), aims 1-3 (07, 09).

UNC = """## Weakest assumption
- Assumption: The drift is a property of the sensor, not of the sample.
- Collapses the idea if wrong: yes
- Cheapest test: Rerun the logged drift on a spare sensor from another batch.
- Changes direction if resolved: yes
"""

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


def _card(n: int, op: str, extra: str = "") -> str:
    return (
        f"### C{n}: idea {n}{extra}\n\n**Operation.** {op}\n**Problem.** p{n}\n**Insight.** i{n}\n"
        f"**Contribution.** c{n}\n**Evidence required.** e{n}\n**Greatest uncertainty.** u{n}\n**Fragments.** F1, F2\n\n"
    )


P3 = (
    "# 03\n\n"
    + "".join(_card(i + 1, op, " (unconventional)" if i == 0 else "") for i, op in enumerate(["Challenge", "Explain", "Reframe", "Predict", "Challenge"]))
    + "## Portfolio note\n\nC1 looks most promising.\n"
)


def _block(cid: str) -> str:
    return f"""### {cid}: Some title
**Verdict.** PARTIAL
**Closest work.**

| Work | Locator | What they did | What remains different |
|---|---|---|---|
| Smith 2019 | https://doi.org/10.1000/s1 | Resolved the bulk case | Not the confined regime |

**Gap type.** Mechanistic
**Why consequential.** The cause decides which intervention can work, so a wrong guess wastes a year.
**Evidence against novelty, assumptions or feasibility.** Smith 2019 covers the bulk case; none found for confinement after the strings above.

"""


P4 = f"""# Landscape: demo

## Search log
- Search tool: Semantic Scholar
- Window: 1974-2026; foundational plus recent
- Foundational: pre-2000 reviews and seminal papers, strings `glass transition review 1990s`
- Strings run, one per line:
  - `confined colloid aging`
  - `glassy dynamics under confinement`

## Pass A: orientation

### Terminology map
| User's word | Community term | Source |
|---|---|---|
| slowing | aging | https://doi.org/10.1000/s2 |

### Frameworks and controversies
- Mode-coupling theory versus activated hopping, https://doi.org/10.1000/s3

### Standard evaluation methods and baselines
| Method | Judged on | Source |
|---|---|---|
| Bulk rheology | G', G'' crossover | https://doi.org/10.1000/s4 |

## Pass B: adversarial novelty

Shortlist: C1, C2, C3

{_block("C1")}{_block("C2")}{_block("C3")}
## Sources
{chr(10).join(f"{i}. Author {i}, https://doi.org/10.1000/s{i}" for i in range(1, 15))}

Read past the abstract: 1, 2, 3

{UNC}"""

_CRIT = ("significance", "novelty", "feasibility", "testability", "mechanistic", "resource", "broader")
P5 = f"""# Selection: demo

## Hard rejection
| Candidate | Essential data inaccessible | Unacceptable ethics | Unresolved novelty | Cannot produce meaningful evidence | Rejected |
|---|---|---|---|---|---|
| C1 | no | no | no | no | no |
| C2 | no | no | no | no | no |
| C3 | no | no | yes | no | yes |

## Scores

| Candidate | Significance (20) | Novelty (20) | Feasibility (15) | Testability (15) | Mechanistic depth (10) | Resource alignment (10) | Broader impact (10) | Weighted /100 | Band |
|---|---|---|---|---|---|---|---|---|---|
| C1 | 5 | 4 | 4 | 4 | 3 | 3 | 3 | 78 | Promising |
| C2 | 4 | 4 | 3 | 3 | 3 | 3 | 3 | 68 | Promising |
| C3 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 100 | Strong |

## Score notes
{chr(10).join(f"- {c} {k}: Pass B PARTIAL, evidence in closest work." for c in ("C1", "C2", "C3") for k in _CRIT)}

## Portfolio
**Primary.** C1
**Backup 1.** C2

{UNC}"""


SEVEN = {
    "Context": "Sensor signals drift slowly in confined samples (https://doi.org/10.1000/s1) [1].",
    "Limitation": "Bulk rheology cannot separate sensor aging from sample aging (https://doi.org/10.1000/s4) [4].",
    "Consequence": "Batches are discarded because the drift is noticed too late.",
    "Knowledge gap": "It is unknown whether the drift in our own logs is the sensor or the sample (F1).",
    "Central insight": "The drift should follow sensor age rather than sample age because the heated run shows none (F4).",
    "Evidence": "We will compare drift onset against sensor age on a spare sensor from another batch.",
    "Contribution": "Process control could correct the drift 30 s earlier on slurry batches.",
}
P6 = (
    "# 06\n\n## Primary idea\nC1: idea 1\n\n"
    + "\n\n".join(f"## {i}. {k}\n{v}" for i, (k, v) in enumerate(SEVEN.items(), 1))
    + f"\n\n## Pitch\n{' '.join(SEVEN.values())}\n\n{UNC}"
)

HYP = "**ID.** K1\n**Primary.** C1\n**Central insight.** " + SEVEN["Central insight"] + "\n**Type.** hypothesis\n**Claim.** The drift onset follows sensor age.\n**Refuted if.** Drift onset on the spare sensor differs by more than 5% from the logged sensor age."
AIMS = """| Aim | Purpose | Question | Hypothesis or proposition | Methodology | Data | Success criteria | Limitations | Alternative strategy |
|---|---|---|---|---|---|---|---|---|
| Aim 1 | Characterize | Does the drift track sensor age? | H1 | Replay logs | Two years of logs | Onset within 5% of sensor age | One batch | Use a spare sensor |
| Aim 2 | Explain | Why does it track age? | P1 | Aging model | Literature | Limit recovered | Idealized | Fit instead |
| Aim 3 | Validate | Does it generalize? | H2 | Second batch | New batches | Lead time above 30 s | Small n | Report as exploratory |
"""
FEAS = """| Quantity | Estimate | Floor or budget | Verdict |
|---|---|---|---|
| Drift vs noise | 1 order of magnitude | 5% | reachable |
| Spare sensors | 3 units | 5 units | reachable |

**Verdict.** reachable
"""
P7 = f"""# 07

## Overarching objective
Explain the drift from sensor age.

## Central question
Does the drift onset follow sensor age?

## Central claim
{HYP}

## Aims
{AIMS}
## Dependency check
If Aim 1 is negative, Aim 2 still yields a theory.

## Feasibility screen
{FEAS}
## Theory track
Needed: yes, because Aim 2 explains a mechanism in a formalizable system.

{UNC}"""

P8 = """# Evidence

## Claim-to-evidence matrix

| Claim | Claim type | Evidence required | Supporting evidence | Refuting evidence | Alternative explanations | Minimum meaningful outcome |
|---|---|---|---|---|---|---|
| K1: The drift onset follows sensor age (hypothesis) | explains | Mechanistic evidence and competing explanations | Onset tracks age on the spare sensor | Onset differs by more than 5% from sensor age | Sample aging; thermal drift | Lead time of at least 30 s |
| K2: The method beats the crossover predictor | improves | Comparison with baselines | Higher AUC than G'/G'' predictor | AUC within 0.02 of baseline | Tuned thresholds on test data | AUC gain of 0.05 |

## Design table

| Independent variable or intervention | Dependent variable or metric | Control or baseline | Alternative explanation this control rules out |
|---|---|---|---|
| Sensor age 10 to 100 days | Drift onset vs age; expected 5% match | Bulk rheology | Drift follows the sample, not the sensor |
| Heated run | Same metric; expected no drift above 0.2 | Bulk rheology | Thermal drift mimics sensor aging |

## Pilot

A 2 hour replay of one logged batch to check the drift amplitude is above the noise floor. A null result moves the effect size to unknown.

## Falsifiability check

### K1

- Refuted if: Drift onset on the spare sensor differs by more than 5% from the logged sensor age.
- Direct: pass, the onset mismatch contradicts the claim by itself
- Achievable: pass, 10 ms resolution is available
- Pre-specified: pass, threshold 5% fixed before data
- Distinguishing: pass, the null predicts no age dependence

""" + UNC

AIM_LINES = {
    1: "if log replay cannot date the onset, pivot to a spare sensor run, which relaxes reliance on historical logs.",
    2: "if the aging model fails, pivot to a fitted correction, which relaxes mechanistic depth.",
    3: "if the second batch is unavailable, pivot to a held-out split, which relaxes batch independence.",
}


def p9(aims=(1, 2, 3), primary="C1: idea 1", fatal="none unresolved", loopbacks="- done: Stage 4, 04_landscape.md: reran Pass B with the closest work added") -> str:
    route = "\n".join(f"- Aim {n}: {AIM_LINES[n if n in AIM_LINES else 1]}" for n in aims)
    rows = {
        "Domain expert": ("The limitation in 06 section 2 affects few users.", "minor", "scope change: state it as motivation only"),
        "Novelty skeptic": ("A 2025 study reports the drift (UNVERIFIED).", "fatal", "loop-back to stage 4: rerun Pass B"),
        "Theorist": ("The aging model may absorb a missing term.", "major", "validation step: out-of-distribution test"),
        "Methodologist": ("Beam heating mimics the drift.", "major", "validation step: dark control"),
        "Statistician": ("Saturation near the transition.", "major", "validation step: attenuator sweep"),
        "Feasibility reviewer": ("Two beamtimes are needed.", "minor", "accepted risk"),
        "Funding reviewer": ("Why now is thin.", "minor", "scope change: cite sensor availability"),
        "Impact reviewer": ("Adoption path unclear.", "minor", "accepted risk"),
    }
    table = "\n".join(f"| {p} | {o} | {s} | {r} |" for p, (o, s, r) in rows.items())
    narrative = " ".join(["In month three the measured drift shifted by 0.3 against a predicted 1.5 and we blamed the sensor batch."] * 5)
    return f"""# Stage 9

Reviewed artifacts: 01_primitives.md through 08_evidence.md.

Primary idea: {primary}.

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

{narrative}

### Clusters

| Cluster | Root cause | Cheapest early signal | Change made |
|---|---|---|---|
| Underconstrained prediction | theoretical error | onset below half of predicted by month 4 | theory review milestone in 08_evidence.md |
| Unvalidated closure | measurement artifact | out-of-distribution failure in month 2 | pilot row added |

## Kill switch

Freeze sensor aging with a spare unit at a fixed age; if the drift still appears the mechanism is wrong.

## Bottleneck route

{route}

## Decision

- Decision: Refine
- Highest-priority uncertainty: whether the drift follows the sensor
- Next action: run the spare-sensor test

{UNC}"""




STATE_OK = (
    "schema: 2\nidea_slug: sensor_drift\ncurrent_stage: 9\nstages_completed: [1, 2, 3, 4, 5, 6, 7, 8, 9]\n"
    "core_complete: false\nprimary_idea: C1\nstale: []\ntracks: {theory: pending, prototype: pending}\n"
    'top_uncertainty: "whether the drift follows the sensor"\nlast_updated: 2026-04-18T14:22:00\n'
    'overrides:\n  - "Stage 4 read 4 sources past the abstract"\n'
)


def coherent(tmp_path: Path, **override: Any) -> Path:
    """Write the nine-artifact workspace; `override` replaces whole artifacts by file name key."""
    texts = {
        1: P1, 2: P2, 3: P3, 4: P4, 5: P5, 6: P6, 7: P7, 8: P8, 9: p9(),
    }
    ws = tmp_path / "coherent"
    (ws / "artifacts").mkdir(parents=True)
    for n, text in texts.items():
        (ws / "artifacts" / wc.ARTIFACTS[n]).write_text(override.get(f"a{n}", text), encoding="utf-8")
    (ws / "_state.yaml").write_text(override.get("state", STATE_OK), encoding="utf-8")
    for rel in override.get("files", ()):
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_text("x\n", encoding="utf-8")
    return ws


def failing_stages(ws: Path) -> set[int]:
    return {int(p.split()[1]) for p in wc.check(ws)}


def test_coherent_workspace_passes_every_stage_and_the_gate(tmp_path: Path):
    import subprocess
    import sys

    ws = coherent(tmp_path)
    assert wc.check(ws) == []
    r = subprocess.run([sys.executable, str(SCRIPT), str(ws)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout
    assert "workspace check passed" in r.stdout


def test_state_with_empty_tracks_and_no_optional_keys_passes(tmp_path: Path):
    state = STATE_OK.replace("{theory: pending, prototype: pending}", "{}").split("last_updated")[0]
    assert "overrides" not in state
    assert wc.check(coherent(tmp_path, state=state)) == []


def test_done_tracks_pass_with_their_outputs_and_skipped_tracks_need_none(tmp_path: Path):
    done = STATE_OK.replace("{theory: pending, prototype: pending}", "{theory: done, prototype: done}")
    ws = coherent(tmp_path / "d", state=done)
    assert any("T1_theory.md" in p for p in wc.check(ws))
    full = coherent(
        tmp_path / "f", state=done,
        files=("artifacts/T1_theory.md", "artifacts/T2_formalism.tex", "artifacts/T3_prototype.md", "code/run.py"),
    )
    assert wc.check(full) == []
    skipped = STATE_OK.replace("{theory: pending, prototype: pending}", "{theory: skipped (no time, sorry), prototype: pending}")
    assert wc.check(coherent(tmp_path / "s", state=skipped)) == []
    block = STATE_OK.replace("tracks: {theory: pending, prototype: pending}", "tracks:\n  theory: done\n  prototype: pending")
    assert any("T1_theory.md" in p for p in wc.check(coherent(tmp_path / "b", state=block)))


def _swap(text: str, old: str, new: str) -> str:
    assert old in text, old
    return text.replace(old, new)


def _wrap_decision(text: str, opener: str, closer: str) -> str:
    a, b = text.index("## Decision"), text.index("## Weakest assumption")
    return text[:a] + opener + text[a:b] + closer + text[b:]


MUTATIONS: dict[str, tuple[dict[str, Any], int]] = {
    "fabricated C9 in the 04 shortlist": ({"a4": _swap(_swap(P4, "Shortlist: C1, C2, C3", "Shortlist: C1, C2, C9"), "### C3:", "### C9:")}, 4),
    "backup as the 06 primary": ({"a6": _swap(P6, "C1: idea 1", "C2: idea 2")}, 6),
    "unlisted URL in 06": ({"a6": P6.replace("https://doi.org/10.1000/s1", "https://doi.org/10.1000/not-in-04")}, 6),
    "changed K1 text in 08": ({"a8": _swap(P8, "K1: The drift onset follows sensor age (hypothesis)", "K1: The drift onset follows sample age (hypothesis)")}, 8),
    "review covering only Aim 99": ({"a9": p9(aims=(99,))}, 9),
    "non-empty stale": ({"state": STATE_OK.replace("stale: []", "stale: [06, 07, 08]")}, 9),
    "state primary_idea C2 against selected C1": ({"state": STATE_OK.replace("primary_idea: C1", "primary_idea: C2")}, 9),
    "current_stage 4 with all nine complete": ({"state": STATE_OK.replace("current_stage: 9", "current_stage: 4")}, 9),
    "schema 2.5": ({"state": STATE_OK.replace("schema: 2", "schema: 2.5")}, 9),
    "schema 2.0": ({"state": STATE_OK.replace("schema: 2", "schema: 2.0")}, 9),
    "review Primary idea C2 against selected C1": ({"a9": p9(primary="C2: idea 2")}, 9),
    "primary_idea names two ids": ({"state": STATE_OK.replace("primary_idea: C1", 'primary_idea: "C1 and C2"')}, 9),
    "state key quoted stale non-empty": ({"state": STATE_OK.replace("stale: []", '"stale": [06]')}, 9),
    "stale key missing": ({"state": STATE_OK.replace("stale: []\n", "")}, 9),
    "repeated stage ids": ({"state": STATE_OK.replace("8, 9]", "8, 9, 9]")}, 9),
    "state top_uncertainty differs from the review": ({"state": STATE_OK.replace("the drift follows the sensor", "something else")}, 9),
    "duplicate state key": ({"state": STATE_OK + "stale: []\n"}, 9),
    "unknown track key": ({"state": STATE_OK.replace("prototype: pending", "extra: pending")}, 9),
    "unknown track status": ({"state": STATE_OK.replace("theory: pending", "theory: finished")}, 9),
    "core_complete true without a draft": ({"state": STATE_OK.replace("core_complete: false", "core_complete: true")}, 9),
    "review without a Primary idea header line": ({"a9": p9().replace("Primary idea: C1: idea 1.\n", "")}, 9),
    "review with two Primary idea lines": ({"a9": p9().replace("Primary idea: C1: idea 1.\n", "Primary idea: C1: idea 1.\n\nPrimary idea: C1: idea 1.\n")}, 9),
    "duplicate Highest-priority uncertainty line": ({"a9": p9().replace("- Next action:", "- Highest-priority uncertainty: whether the drift follows the sensor\n- Next action:")}, 9),
    "unparseable aim id in 07 (caught by the Stage 9 gate; claim_check accepts it)": ({"a7": _swap(P7, "| Aim 2 |", "| Aim two |")}, 9),
    "quoted state value with an escape the loader rejects": ({"state": STATE_OK.replace('"whether the drift follows the sensor"', '"whether \\q"')}, 9),
    "tracks bare null": ({"state": STATE_OK.replace("tracks: {theory: pending, prototype: pending}", "tracks:")}, 9),
    "review Decision only inside an HTML comment": ({"a9": _wrap_decision(p9(), "<!--\n", "-->\n")}, 9),
    "review Decision only inside a fence": ({"a9": _wrap_decision(p9(), "```text\n", "```\n")}, 9),
    "second conflicting Decision section in the review": ({"a9": p9() + "\n## Decision\n\n- Decision: Abandon\n- Highest-priority uncertainty: x\n- Next action: stop\n"}, 9),
    "duplicate Aim line in the review route": ({"a9": p9(aims=(1, 1, 2, 3))}, 9),
    "theory done with no files": ({"state": STATE_OK.replace("theory: pending", "theory: done")}, 9),
    "prototype done with no files": ({"state": STATE_OK.replace("prototype: pending", "prototype: done")}, 9),
    "prototype done without T2": ({"state": STATE_OK.replace("prototype: pending", "prototype: done"), "files": ("artifacts/T3_prototype.md", "code/run.py")}, 9),
}


@pytest.mark.parametrize("name", list(MUTATIONS))
def test_mutation_fails_at_the_right_stage(tmp_path: Path, name: str):
    override, stage = MUTATIONS[name]
    stages = failing_stages(coherent(tmp_path, **override))
    # later stages may cascade, but the first failing stage is the one that was broken
    assert stages and min(stages) == stage, (name, sorted(stages))


# --- real scripts: the published interfaces accept these flags -------------


def test_real_checkers_accept_the_published_flags_and_report_per_stage(tmp_path: Path):
    ws = make_workspace(tmp_path)
    problems = wc.check(ws)
    assert not any("usage or unreadable" in p for p in problems), problems
    assert {int(p.split()[1]) for p in problems} == set(range(1, 10))


def test_real_gate_fails_on_stale_state_even_if_review_were_valid(tmp_path: Path):
    ws = make_workspace(tmp_path)
    (ws / "_state.yaml").write_text("schema: 2\nstale: [06, 07]\n", encoding="utf-8")
    assert any(p.startswith("stage 9 ") and "stale" in p for p in wc.check(ws))


def test_real_run_from_cli_exits_one_on_template_stubs(tmp_path: Path):
    import subprocess
    import sys

    ws = make_workspace(tmp_path)
    r = subprocess.run([sys.executable, str(SCRIPT), str(ws)], capture_output=True, text=True, cwd=tmp_path, check=False)
    assert r.returncode == 1 and "not eligible for assembly" in r.stdout
