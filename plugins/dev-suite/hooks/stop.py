#!/usr/bin/env python3
"""Stop hook for dev-suite.

A herdr-plan / herdr-build run keeps its state in <repo>/.claude/flow/<slug>/state.json.
If the session tries to stop while a run is mid-loop (a review round is open, or the last
round was ruled blocking and the cap is not reached), block the stop once and point the
lead at `herdr-flow.sh next`. The second stop is always allowed (`stop_hook_active`), so a
legitimate pause, such as a trust dialog the user must answer, is never trapped.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from _hook_io import read_payload, untrusted

FRESH_SECONDS = 6 * 3600  # an older run is abandoned, not in progress


def flow_root(cwd: str) -> Path | None:
    if os.environ.get("HERDR_FLOW_ROOT"):
        return Path(os.environ["HERDR_FLOW_ROOT"])
    try:
        common = subprocess.run(
            ["git", "-C", cwd, "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return Path(common).parent / ".claude" / "flow"


def mid_loop(state: dict, cap: int) -> bool:
    if state.get("open"):
        return True
    rulings = state.get("rulings") or []
    if not rulings or rulings[-1].get("verdict") != "blocking":
        return False
    scope = state.get("scope", "")
    return int((state.get("rounds") or {}).get(scope, 0)) < cap


def active_runs(root: Path, cap: int) -> list[str]:
    runs = []
    for f in sorted(root.glob("*/state.json")):
        try:
            if time.time() - f.stat().st_mtime > FRESH_SECONDS:
                continue
            if mid_loop(json.loads(f.read_text(encoding="utf-8")), cap):
                runs.append(f.parent.name)
        except (OSError, ValueError):
            continue
    return runs


def main() -> None:
    try:
        payload = read_payload()
        if payload.get("stop_hook_active") is True:
            json.dump({}, sys.stdout)
            return
        cwd = payload.get("cwd") or os.getcwd()
        root = flow_root(str(cwd))
        cap = int(os.environ.get("HERDR_FLOW_ROUNDS", "20"))
        runs = active_runs(root, cap) if root and root.is_dir() else []
        if not runs:
            json.dump({}, sys.stdout)
            return
        names = ", ".join(untrusted(r) for r in runs)
        json.dump(
            {
                "decision": "block",
                "reason": (
                    f"herdr run {names} is mid-loop (a review round is open or was ruled "
                    "blocking). Run `herdr-flow.sh next <slug>` and do what its NEXT line says. "
                    "Stop only on a STOP-USER line, and send a PushNotification first. "
                    "If the user asked you to pause, say so and stop."
                ),
            },
            sys.stdout,
        )
    except Exception as e:
        print(f"Stop hook error: {e}", file=sys.stderr)
        json.dump({}, sys.stdout)


if __name__ == "__main__":
    main()
