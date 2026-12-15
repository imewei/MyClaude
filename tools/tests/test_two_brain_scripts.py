"""Run the dev-suite skill self-checks (two-brain-tui, two-brain-gui, three-brain-tui, three-brain-gui, three-brain-flow, two-brain-flow, jev-skill-router) under `make verify` and CI."""

import subprocess
import sys
from pathlib import Path

import pytest

SKILLS = Path(__file__).parents[2] / "plugins/dev-suite/skills"
CHECKS = [
    "two-brain-tui/scripts/test-tree-fingerprint.sh",
    "two-brain-gui/scripts/test-tree-fingerprint.sh",
    "three-brain-tui/scripts/test-tree-fingerprint.sh",
    "three-brain-gui/scripts/test-tree-fingerprint.sh",
    "three-brain-flow/scripts/test-flow.sh",
    "two-brain-flow/scripts/test-flow.sh",
    "jev-skill-router/scripts/selftest.py",
]


@pytest.mark.skipif(sys.platform != "linux", reason="the self-checks assume GNU tools")
@pytest.mark.parametrize("check", CHECKS)
def test_dev_suite_self_check(check):
    result = subprocess.run(
        [sys.executable if check.endswith(".py") else "bash", str(SKILLS / check)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
