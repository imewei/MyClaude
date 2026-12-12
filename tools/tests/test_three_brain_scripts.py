"""Run the three-brain shell self-checks so `make verify` and CI catch regressions."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[2] / "plugins/dev-suite/skills/three-brain/scripts"


@pytest.mark.skipif(sys.platform != "linux", reason="the scripts target Linux clusters")
@pytest.mark.skipif(shutil.which("jq") is None, reason="jq not installed")
@pytest.mark.parametrize("name", ["test-find-agents.sh", "test-tree-fingerprint.sh"])
def test_three_brain_self_check(name):
    result = subprocess.run(
        ["bash", str(SCRIPTS / name)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
