"""Smoke tests for the invocation shapes that numerical-prototype/SKILL.md publishes."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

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
