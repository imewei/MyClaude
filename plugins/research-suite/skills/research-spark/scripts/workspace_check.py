"""
workspace_check.py
One whole-workspace check for a research-spark project before the concept note
is assembled. Runs, in order, the published check of every core stage against
<workspace>/artifacts with its cross-artifact flags, then the Stage 9 gate
against `_state.yaml`:

  1 spark_check --stage 1                       01_primitives.md
  2 spark_check --stage 2 --primitives          02_map.md
  3 spark_check --stage 3 --primitives --map    03_candidates.md
  4 landscape_check --candidates                04_landscape.md
  5 rank_ideas --landscape                      05_selection.md
  6 claim_check --stage 6 (+ landscape, primitives, selection, candidates)
  7 claim_check --stage 7 --argument            07_architecture.md
  8 evidence_check --architecture --landscape  08_evidence.md
  9 review_check --gate --architecture --selection --state  09_review.md

plus `style_lint --strict` on every artifact. The Stage 9 gate also reads
`_state.yaml` through the strict loader in _research-commons/state_io.py
(schema, current_stage, stages 1-9, empty stale list, primary_idea equal to the
Stage 5 primary, core_complete, tracks and their output files, overrides,
last_updated, and top_uncertainty equal to the review's Highest-priority
uncertainty line), so every state finding is reported as stage 9. Each check runs through its own
CLI, so this script tracks whatever interface the stage skill publishes. Every
failure is reported with its stage number. A missing artifact fails its stage
and skips the checks that need it. Exit 0 only when every check passes, which
includes an empty `stale:` list and the Stage 9 gate.

Usage:
    python workspace_check.py <workspace>
    (<workspace> is the project folder holding _state.yaml)
Exit codes: 0 all pass, 1 findings, 2 usage or missing workspace.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ARTIFACTS = {
    1: "01_primitives.md",
    2: "02_map.md",
    3: "03_candidates.md",
    4: "04_landscape.md",
    5: "05_selection.md",
    6: "06_argument.md",
    7: "07_architecture.md",
    8: "08_evidence.md",
    9: "09_review.md",
}
TIMEOUT_S = 120

def steps(root: Path, ws: Path) -> list[tuple[int, str, list[str], list[str]]]:
    """(stage, label, argv after the interpreter, artifact names the command reads)."""
    a = {n: str(ws / "artifacts" / name) for n, name in ARTIFACTS.items()}
    sk = root / "skills"
    spark = str(sk / "spark-articulator/scripts/spark_check.py")
    claim = str(sk / "falsifiable-claim/scripts/claim_check.py")
    return [
        (1, "spark_check", [spark, "--stage", "1", a[1]], [ARTIFACTS[1]]),
        (2, "spark_check", [spark, "--stage", "2", a[2], "--primitives", a[1]], [ARTIFACTS[2], ARTIFACTS[1]]),
        (3, "spark_check", [spark, "--stage", "3", a[3], "--primitives", a[1], "--map", a[2]], [ARTIFACTS[3], ARTIFACTS[1], ARTIFACTS[2]]),
        (
            4,
            "landscape_check",
            [str(sk / "landscape-scanner/scripts/landscape_check.py"), "--candidates", a[3], a[4]],
            [ARTIFACTS[4], ARTIFACTS[3]],
        ),
        (
            5,
            "rank_ideas",
            [str(sk / "landscape-scanner/scripts/rank_ideas.py"), "--landscape", a[4], a[5]],
            [ARTIFACTS[5], ARTIFACTS[4]],
        ),
        (
            6,
            "claim_check",
            [claim, "--stage", "6", a[6], "--landscape", a[4], "--primitives", a[1], "--selection", a[5], "--candidates", a[3]],
            [ARTIFACTS[n] for n in (6, 4, 1, 5, 3)],
        ),
        (7, "claim_check", [claim, "--stage", "7", a[7], "--argument", a[6]], [ARTIFACTS[7], ARTIFACTS[6]]),
        (
            8,
            "evidence_check",
            [str(sk / "experiment-designer/scripts/evidence_check.py"), "--architecture", a[7], "--landscape", a[4], a[8]],
            [ARTIFACTS[8], ARTIFACTS[7], ARTIFACTS[4]],
        ),
        (
            9,
            "review_check --gate",
            [
                str(sk / "premortem-critique/scripts/review_check.py"),
                "--gate",
                "--architecture",
                a[7],
                "--selection",
                a[5],
                "--state",
                str(ws / "_state.yaml"),
                a[9],
            ],
            [ARTIFACTS[9], ARTIFACTS[7], ARTIFACTS[5], "../_state.yaml"],
        ),
    ]


def _run(argv: list[str]) -> tuple[int, str]:
    try:
        r = subprocess.run(
            [sys.executable, *argv], capture_output=True, text=True, timeout=TIMEOUT_S, check=False
        )
    except subprocess.TimeoutExpired:
        return 2, f"timed out after {TIMEOUT_S}s"
    return r.returncode, (r.stdout + r.stderr).strip()


def check(ws: Path, plugin_root: Path | None = None) -> list[str]:
    """All findings, each prefixed `stage N`."""
    root = plugin_root or Path(__file__).resolve().parents[3]
    problems: list[str] = []
    artifacts = ws / "artifacts"

    def fail(stage: int, label: str, out: str) -> None:
        for line in (out.splitlines() or ["failed with no output"]):
            problems.append(f"stage {stage} [{label}]: {line}")

    for stage, label, argv, needs in steps(root, ws):
        missing = [n for n in needs if not (artifacts / n).is_file()]
        if missing:
            fail(stage, label, f"cannot run, missing: {', '.join(missing)}")
            continue
        code, out = _run(argv)
        if code != 0:
            fail(stage, label, out if code == 1 else f"exit {code} (usage or unreadable input): {out}")
        lint = root / "skills/_research-commons/scripts/style_lint.py"
        code, out = _run([str(lint), "--strict", str(artifacts / ARTIFACTS[stage])])
        if code != 0:
            fail(stage, "style_lint --strict", out)
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1].startswith("-"):
        print(__doc__)
        return 2
    ws = Path(argv[1])
    if not (ws / "_state.yaml").is_file():
        print(f"{ws}: no _state.yaml; pass the project folder holding it", file=sys.stderr)
        return 2
    problems = check(ws)
    for p in problems:
        print(p)
    if problems:
        stages = sorted({int(p.split()[1]) for p in problems})
        print(f"workspace check FAILED at stage(s) {', '.join(map(str, stages))}; not eligible for assembly")
        return 1
    print("workspace check passed: stages 1-9 checkers, style lint, empty stale list and the Stage 9 gate")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
