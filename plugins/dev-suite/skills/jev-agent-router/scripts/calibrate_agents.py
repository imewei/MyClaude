#!/usr/bin/env python3
"""Collect live Jev replies for a labelled agent set, then sweep with the skill router's tool.

  collect  one live route per labelled intent (ids and scores are saved, never paths)
  sweep    python3 ../../jev-skill-router/scripts/calibrate.py sweep --set ../references/calibration-set.json --raw ../references/calibration-raw.jsonl
  compare  python3 ../../jev-skill-router/scripts/calibrate.py compare --set <set> --candidate review=0.85

Labelled set: a JSON list of {"intent", "expect": ROUTE|NO_SKILL|REVIEW, "accept": [ids],
"split": tune|held}. The sweep needs no key; collect makes live requests.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import route_agents as ra

r: Any = ra.r
cal: Any = importlib.import_module("calibrate") if r is not None else None
REFS = HERE.parent / "references"


def collect(args: argparse.Namespace) -> int:
    if r is None:
        print("jev-skill-router is missing", file=sys.stderr)
        return 1
    agents = ra.build_catalog(
        ra.claude_agent_sources(args.config, args.project),
        frozenset(args.exclude),
        args.no_edit_tools,
    )
    cfg = replace(ra.agent_defaults(), model=args.model, timeout=args.timeout)
    return cal.collect_into(args, agents, ra.route, cfg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect", help="live: one route per labelled intent")
    c.add_argument("--set", type=Path, default=REFS / "calibration-set.json")
    c.add_argument("--out", type=Path, help="default: the raw file named after --set")
    c.add_argument("--model", default="jev-1.14.0", help="pin a version, not latest")
    c.add_argument("--timeout", type=float, default=30.0)
    c.add_argument("--only", type=int, nargs="+", help="item indexes to run")
    c.add_argument("--run", type=int, default=0, help="repeat number (0 is the set)")
    c.add_argument(
        "--exclude", nargs="+", default=[], help="agent names or ids to leave out"
    )
    c.add_argument(
        "--no-edit-tools",
        action="store_true",
        help="rank only agents without Write or Edit, as route_agents.py does",
    )
    c.add_argument(
        "--config",
        type=Path,
        default=Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude"),
    )
    c.add_argument("--project", type=Path, default=Path.cwd())
    c.set_defaults(func=collect)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
