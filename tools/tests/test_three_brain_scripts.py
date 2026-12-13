"""Run the three-brain-tui and three-brain-gui shell self-checks under `make verify` and CI."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SKILLS = Path(__file__).parents[2] / "plugins/dev-suite/skills"
NEEDS_JQ = pytest.mark.skipif(shutil.which("jq") is None, reason="jq not installed")
CHECKS = [
    pytest.param("three-brain-tui/scripts/test-find-agents.sh", marks=NEEDS_JQ),
    "three-brain-tui/scripts/test-tree-fingerprint.sh",
    "three-brain-gui/scripts/test-tree-fingerprint.sh",
]


@pytest.mark.skipif(sys.platform != "linux", reason="the self-checks assume GNU tools")
@pytest.mark.parametrize("check", CHECKS)
def test_three_brain_self_check(check):
    result = subprocess.run(
        ["bash", str(SKILLS / check)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
