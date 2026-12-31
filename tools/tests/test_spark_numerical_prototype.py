"""Smoke tests for the invocation shapes that numerical-prototype/SKILL.md publishes."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[2] / "plugins/research-suite/skills/numerical-prototype"


def _run(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SKILL / "scripts" / script), *args], capture_output=True, text=True, check=False)


def test_published_convergence_command_runs(tmp_path: Path) -> None:
    model = tmp_path / "model.py"
    model.write_text("def run(dt):\n    return 1.0 + 2.0 * dt**2\n", encoding="utf-8")
    # shape copied from SKILL.md: module first, then --values with its list
    r = _run("convergence_study.py", str(model), "--values", "0.1", "0.05", "0.025", "--expected-order", "2")
    assert r.returncode in (0, 1), r.stderr  # 2 means usage error
    assert "empirical_order" in r.stdout


def test_skill_publishes_module_before_values() -> None:
    cmd = next(ln for ln in (SKILL / "SKILL.md").read_text(encoding="utf-8").splitlines() if "convergence_study.py" in ln and "--values" in ln)
    assert re.search(r"convergence_study\.py\s+<module\.py>\s+--values", cmd), cmd


def test_published_limit_recovery_command_runs(tmp_path: Path) -> None:
    mod = tmp_path / "limit.py"
    mod.write_text("def sim():\n    return [1.0, 2.0]\n\ndef ref():\n    return [1.0, 2.0]\n", encoding="utf-8")
    r = _run("limit_recovery_check.py", str(mod))
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize(("steps", "values", "reason"), [
    ("4 2 1", "101 102 104", "do not shrink"),       # the differences grow
    ("4 2 1", "101 102 103", "do not shrink"),       # order 0: Richardson divides by zero
])
def test_convergence_study_rejects_a_diverging_series(tmp_path: Path, steps: str, values: str, reason: str) -> None:
    table = dict(zip(map(float, steps.split()), map(float, values.split()), strict=True))
    (tmp_path / "model.py").write_text(f"def run(dt):\n    return {table}[dt]\n")
    out = _run("convergence_study.py", str(tmp_path / "model.py"), "--values", *steps.split()).stdout
    assert '"converged": false' in out and reason in out, out


@pytest.mark.parametrize(("steps", "order"), [
    ("0.01 0.005 0.002 0.001", 2),  # the docstring's steps: ratios 2.5 and 2
    ("1.009 1.001 1", 1),           # ratios close to 1, and far from the limit
    ("0.4 0.2 0.1", 1.5),
])
def test_convergence_study_recovers_order_and_limit_for_any_ratios(tmp_path: Path, steps: str, order: float) -> None:
    (tmp_path / "model.py").write_text(f"def run(dt):\n    return 3.0 + dt**{order}\n")
    result = json.loads(_run("convergence_study.py", str(tmp_path / "model.py"), "--values", *steps.split()).stdout)
    assert result["empirical_order"] == pytest.approx(order, rel=1e-6)
    assert result["richardson_estimate"] == pytest.approx(3.0, rel=1e-6)
    assert result["converged"] is (steps != "1.009 1.001 1")
