"""Run the daily-research-journal self-check under `make verify` and CI."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SELFTEST = (
    Path(__file__).parents[2]
    / "plugins/research-suite/skills/daily-research-journal/scripts/drj_selftest.py"
)


def run(engine: str | None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "DRJ_TEST_ENGINE"}
    if engine:
        env["DRJ_TEST_ENGINE"] = engine
    return subprocess.run(
        [sys.executable, str(SELFTEST)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )


@pytest.mark.skipif(
    sys.platform == "win32", reason="the helper locks its state with fcntl"
)
def test_self_check_with_stub_engine():
    result = run(None)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(
    not os.environ.get("DRJ_TEST_ENGINE"),
    reason="set DRJ_TEST_ENGINE to a claude-obsidian checkout to test the real engine",
)
def test_self_check_with_real_engine():
    result = run(os.environ["DRJ_TEST_ENGINE"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "engine: real" in result.stdout
