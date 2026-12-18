"""Run the dev-suite skill self-checks (the six herdr-* skills, jev-skill-router) under `make verify` and CI.

The herdr-* checks use fake CLIs; they test the scripts, not a live Herdr.
"""

import subprocess
import sys
from pathlib import Path

import pytest

SKILLS = Path(__file__).parents[2] / "plugins/dev-suite/skills"
CHECKS = [
    "herdr-review/scripts/test-tree-fingerprint.sh",
    "herdr-tui-review/scripts/test-tree-fingerprint.sh",
    "herdr-build/scripts/test-herdr-flow.sh",
    "herdr-plan/scripts/test-herdr-flow.sh",
    "herdr-tui-build/scripts/test-transport-herdr.sh",
    "herdr-tui-plan/scripts/test-transport-herdr.sh",
    "jev-skill-router/scripts/selftest.py",
    "jev-agent-router/scripts/selftest_agents.py",
]


@pytest.mark.skipif(sys.platform != "linux", reason="the self-checks assume GNU tools")
@pytest.mark.parametrize("check", CHECKS)
def test_dev_suite_self_check(check):
    result = subprocess.run(
        [sys.executable if check.endswith(".py") else "bash", str(SKILLS / check)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
