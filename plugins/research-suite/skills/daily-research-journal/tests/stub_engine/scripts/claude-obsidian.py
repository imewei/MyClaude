#!/usr/bin/env python3
"""Stand-in for the claude-obsidian CLI, for the offline self-check only.

It implements just what drj.py calls (doctor, lint, workflow inspect/apply) with the real
engine's exit codes, so the pipeline can be tested where the engine is not installed. It
checks none of the engine's workflow gates: those are tested against the real engine.
"""

import hashlib
import json
import sys
from pathlib import Path


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str]) -> int:
    vault = Path(argv[argv.index("--vault") + 1])
    if argv[0] == "doctor":
        ok = all((vault / d).is_dir() for d in (".obsidian", "wiki", ".raw"))
        report = {
            "ok": ok,
            "checks": {"wiki": (vault / "wiki").is_dir()},
            "legacy_layout": not (vault / ".claude-obsidian.json").is_file(),
            "version": "3.1.0",
        }
        print(json.dumps(report))
        return 0 if ok else 1
    if argv[0] == "lint":
        print(json.dumps({"summary": {"category_counts": {"dead_links": 0}}}))
        return 0
    bundle_path = Path(argv[2])
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    for w in bundle["writes"]:
        if not w["path"].startswith(("wiki/", ".raw/")):
            print(f"ERR WRITE_SCOPE_VIOLATION: {w['path']}", file=sys.stderr)
            return 2
        target = vault / w["path"]
        if (sha(target.read_bytes()) if target.is_file() else None) != bundle[
            "expected_hashes"
        ][w["path"]]:
            print(
                f"ERR EXPECTED_HASH_MISMATCH: {w['path']} changed since the operation was drafted",
                file=sys.stderr,
            )
            return 75
    approval = sha(bundle_path.read_bytes())
    if argv[1] == "inspect":
        print(
            json.dumps(
                {
                    "approval_sha256": approval,
                    "workflow_complete": True,
                    "workflow_findings": [],
                    "changed_paths": [w["path"] for w in bundle["writes"]],
                }
            )
        )
        return 0
    if argv[argv.index("--approved-plan-sha256") + 1] != approval:
        print("ERR PLAN_CHANGED", file=sys.stderr)
        return 2
    for w in bundle["writes"]:
        (vault / w["path"]).parent.mkdir(parents=True, exist_ok=True)
        (vault / w["path"]).write_text(w["content"], encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
