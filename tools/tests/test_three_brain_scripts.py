"""Run the dev-suite skill self-checks (three-brain-tui, three-brain-gui, herdr-flow, jev-skill-router) under `make verify` and CI."""

import subprocess
import sys
from pathlib import Path

import pytest

SKILLS = Path(__file__).parents[2] / "plugins/dev-suite/skills"
CHECKS = [
    "three-brain-tui/scripts/test-tree-fingerprint.sh",
    "three-brain-gui/scripts/test-tree-fingerprint.sh",
    "herdr-flow/scripts/test-flow.sh",
    "jev-skill-router/scripts/selftest.py",
]


@pytest.mark.skipif(sys.platform != "linux", reason="the self-checks assume GNU tools")
@pytest.mark.parametrize("check", CHECKS)
def test_three_brain_self_check(check):
    result = subprocess.run(
        [sys.executable if check.endswith(".py") else "bash", str(SKILLS / check)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
