#!/usr/bin/env python3
"""Stop hook for dev-suite.

A herdr-plan / herdr-build run keeps its state in <repo>/.claude/flow/<slug>/state.json.
If the session tries to stop while a run's stored next move is ACT (the lead owes a move),
block the stop once and point the lead at it. A WAIT (background wait in flight) lets the stop
through only while that wait can still be running: the waits time out after 15 minutes at most,
and the lead then runs `collect`, which stores a fresh move. A WAIT older than WAIT_SECONDS means
the wait ended and nobody collected, so it blocks like an ACT. A STOP-USER line never blocks. The
second stop is always allowed (`stop_hook_active`), so a legitimate pause, such as a trust dialog
the user must answer, is never trapped.

The flow root is found the way herdr-flow.sh finds it: HERDR_FLOW_ROOT from the environment,
then from the HERDR_FLOW_CONFIG file (default ~/.config/herdr-flow/env), then <repo>/.claude/flow.
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from _hook_io import read_payload, untrusted

FRESH_SECONDS = 6 * 3600  # an older run is abandoned, not in progress
WAIT_SECONDS = 20 * 60  # `hc wait --timeout 900` and `herdr agent wait --timeout 600000` end sooner than this


def git(cwd: str, *args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", cwd, "rev-parse", *args],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def configured_root() -> Path | None:
    """HERDR_FLOW_ROOT as herdr-flow.sh resolves it: the environment wins over the config file."""
    if os.environ.get("HERDR_FLOW_ROOT"):
        return Path(os.environ["HERDR_FLOW_ROOT"])
    cfg = Path(os.environ.get("HERDR_FLOW_CONFIG") or Path.home() / ".config" / "herdr-flow" / "env")
    value = ""
    try:
        for line in cfg.read_text(encoding="utf-8").splitlines():
            if m := re.match(r"\s*(?:export\s+)?HERDR_FLOW_ROOT=(.*)", line):
                value = os.path.expandvars(m.group(1).strip().strip("'\""))  # the last assignment wins
    except (OSError, ValueError):
        return None
    return Path(value).expanduser() if value else None


def repo_flow_root(cwd: str, common: Path) -> Path:
    """<main repo>/.claude/flow; the main repo is main_repo() of herdr-flow.sh: the parent of a
    `.git` common dir, else the work tree (a submodule or a --separate-git-dir checkout)."""
    top = common.parent if common.name == ".git" else Path(git(cwd, "--show-toplevel") or common.parent)
    return top / ".claude" / "flow"


def age(f: Path) -> float:
    return time.time() - f.stat().st_mtime


def owes_move(kind: object, seconds: float) -> bool:
    """ACT always; WAIT once its background wait has had time to end with nothing collected since;
    STOP-USER (a legitimate hand-off) and anything unknown never."""
    return kind == "ACT" or (kind == "WAIT" and seconds > WAIT_SECONDS)


def another_session(owner: object) -> bool:
    """True when a run names its lead and that is not this session. All sessions in a repository share
    these files, so without this one session's run would block the others. No owner (older state): unknown.
    shortcut: bare pane IDs can repeat on two cluster nodes; that only blocks one extra stop."""
    return bool(owner) and owner != (os.environ.get("HC_TERMINAL_ID") or os.environ.get("HERDR_PANE_ID"))


def mid_loop(state: dict, seconds: float) -> bool:
    """True when the lead owes the next move. herdr-flow.sh stores that move as state["next"].
    A run from before that field existed has no stored move and never blocks."""
    nxt = state.get("next")
    return isinstance(nxt, dict) and not another_session(state.get("owner")) and owes_move(nxt.get("kind"), seconds)


def review_run(f: Path) -> list[str]:
    """herdr-review / herdr-tui-review keep no engine: the lead writes `next: ACT|WAIT|STOP-USER ...`
    in <git common dir>/herdr-review-state.md after every step (inside .git, so the reviewers'
    tree fingerprint never sees it change), and this reads it the same way."""
    try:
        seconds = age(f)
        if seconds > FRESH_SECONDS:
            return []
        state = dict(re.findall(r"^(owner|next):[ \t]*(\S*)", f.read_text(encoding="utf-8"), re.MULTILINE))
        if owes_move(state.get("next"), seconds) and not another_session(state.get("owner")):
            return ["review"]
    except (OSError, ValueError):
        pass
    return []


def flow_runs(root: Path) -> list[str]:
    runs = []
    for f in sorted(root.glob("*/state.json")):
        try:
            if age(f) <= FRESH_SECONDS and mid_loop(json.loads(f.read_text(encoding="utf-8")), age(f)):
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
        cwd = str(payload.get("cwd") or os.getcwd())
        common_dir = git(cwd, "--path-format=absolute", "--git-common-dir")
        common = Path(common_dir) if common_dir else None
        root = configured_root() or (repo_flow_root(cwd, common) if common else None)
        # the review skills write inside .git; <root>/review-state.md is the same file under a test root
        review_files = ([common / "herdr-review-state.md"] if common else []) + ([root / "review-state.md"] if root else [])
        runs = list(dict.fromkeys(r for f in review_files for r in review_run(f)))
        runs += flow_runs(root) if root else []
        if not runs:
            json.dump({}, sys.stdout)
            return
        names = ", ".join(untrusted(r) for r in runs)
        json.dump(
            {
                "decision": "block",
                "reason": (
                    f"herdr run {names} has a move you owe (its NEXT line is ACT, or a WAIT whose background wait has ended). For herdr-plan/-build "
                    "run `herdr-flow.sh next <slug>` and do what it says (collect first if a WAIT); for a review run read "
                    ".git/herdr-review-state.md. Yield only to a background wait (WAIT) or at "
                    "a STOP-USER line, and send a PushNotification first (or print the reason "
                    "as your last line). If the user asked you to pause, say so and stop."
                ),
            },
            sys.stdout,
        )
    except Exception as e:
        print(f"Stop hook error: {e}", file=sys.stderr)
        json.dump({}, sys.stdout)


if __name__ == "__main__":
    main()
