#!/usr/bin/env python3
"""Calibrate route.py's thresholds against a labelled set.

  collect  one live route per labelled intent; the raw verify reply is saved, so each
           request is made once (rerunning skips intents already recorded)
  sweep    replay the saved replies under other thresholds, offline

Labelled set: a JSON list of {"intent", "expect": ROUTE|NO_SKILL|REVIEW, "accept": [ids],
"split": tune|held}. Tune on the "tune" half only; read the "held" half once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import route as r

HERE = Path(__file__).resolve().parent.parent / "references"
GRID = [round(0.05 * k, 2) for k in range(20)]  # 0.00 .. 0.95
GRADES = (
    "correct",
    "wrong_route",
    "needless_route",
    "missed_route",
    "other_error",
    "unavailable",
)
WRONG_LOAD_COST = (
    3  # a wrong ROUTE loads a skill; a REVIEW only falls back to the agent
)


def load_raw(path: Path) -> list[dict[str, Any]]:
    """Saved replies. A truncated last line (an interrupted write) is dropped, not fatal."""
    if not path.exists():
        return []
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    records = []
    for n, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if n != len(lines) - 1:
                raise
    return records


def intent_hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def foreign(items: list[dict[str, Any]], recs: list[dict[str, Any]]) -> bool:
    """True when a saved reply belongs to a different intent than the label at its index.
    Replies saved before hashes were recorded carry none, so an in-range one is matched
    by index alone; an index outside the labels is always foreign."""
    return any(
        not 0 <= rec["i"] < len(items)
        or rec.get("h", intent_hash(items[rec["i"]]["intent"]))
        != intent_hash(items[rec["i"]]["intent"])
        for rec in recs
    )


def collect_into(
    args: argparse.Namespace,
    catalog: list[Any],
    route_fn: Callable[..., dict[str, Any]],
    cfg: r.Config,
) -> int:
    """One live route per labelled intent into args.out; a request with no reply is
    not recorded (a rerun retries it) and makes the exit status 1."""
    items = json.loads(args.set.read_text())
    args.out = args.out or default_out(args.set)
    if not catalog:
        print("the catalogue is empty: nothing collected", file=sys.stderr)
        return 1
    wanted = list(range(len(items)) if args.only is None else dict.fromkeys(args.only))
    if any(not 0 <= i < len(items) for i in wanted):
        print(f"--only needs indexes 0 to {len(items) - 1}", file=sys.stderr)
        return 2
    saved = load_raw(args.out)
    if foreign(items, saved):
        print(f"{args.out} holds replies for a different set", file=sys.stderr)
        return 2
    if any(rec.get("eligible", len(catalog)) != len(catalog) for rec in saved):
        print(
            f"the catalogue changed since {args.out} was written: use a new --out",
            file=sys.stderr,
        )
        return 2
    done = {(rec["i"], rec["run"]) for rec in saved}
    failed = 0
    text = args.out.read_text() if args.out.exists() else ""
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) != len(saved) or (text and not text.endswith("\n")):
        # an interrupted write: keep the verified records, drop the broken tail
        args.out.write_text("".join(line + "\n" for line in lines[: len(saved)]))
    with args.out.open("a") as out:
        for i in wanted:
            if (i, args.run) in done:
                continue
            trace: dict[str, Any] = {}
            res = route_fn(
                items[i]["intent"],
                catalog,
                lambda: r.http_transport(cfg.timeout),
                cfg,
                trace,
            )
            if res["outcome"] == "UNAVAILABLE" and res["source"] != "local":
                failed += 1
                print(i, res["outcome"], res["reason"], file=sys.stderr)
                continue
            # Ids and scores only: candidate paths hold the home directory.
            rec = {
                "i": i,
                "run": args.run,
                "h": intent_hash(items[i]["intent"]),
                "eligible": len(catalog),
                "outcome": (
                    "NO_SKILL" if res["outcome"] == "NO_AGENT" else res["outcome"]
                ),
                "reason": res["reason"],
                **trace,
            }
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(i, res["outcome"], res["reason"], file=sys.stderr)
    return 1 if failed else 0


def collect(args: argparse.Namespace) -> int:
    skills = r.build_catalog(
        r.claude_sources(args.config, args.project),
        r.SELECTORS | frozenset(args.exclude),
    )
    cfg = replace(r.Config(), model=args.model, timeout=args.timeout)
    return collect_into(args, skills, r.route, cfg)


def default_out(set_path: Path) -> Path:
    """The raw file that belongs to a labelled set: calibration-set-X.json -> calibration-raw-X.jsonl."""
    return set_path.with_name(set_path.name.replace("-set", "-raw")).with_suffix(
        ".jsonl"
    )


def replay(rec: dict[str, Any], cfg: r.Config) -> tuple[str, str | None]:
    """Outcome and routed skill id for one recorded reply under cfg."""
    if "answers" not in rec:
        return (
            rec["outcome"],
            None,
        )  # local gate or UNAVAILABLE: thresholds do not apply
    by_key = {
        key: r.Skill(sid, sid, "", "", "") for key, sid in rec["shortlist"].items()
    }
    outcome, _, extra = r.decide(rec["answers"], list(rec["shortlist"]), by_key, cfg)
    return outcome, extra.get("skill")


def grade(item: dict[str, Any], outcome: str, skill: str | None) -> str:
    if outcome == "UNAVAILABLE":
        return "unavailable"
    if outcome == "ROUTE":
        if item["expect"] != "ROUTE":
            return "needless_route"
        return "correct" if skill in item["accept"] else "wrong_route"
    if outcome == item["expect"]:
        return "correct"
    return "missed_route" if item["expect"] == "ROUTE" else "other_error"


def score(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]], cfg: r.Config
) -> dict[str, int]:
    tally: dict[str, int] = dict.fromkeys(GRADES, 0)
    for item, rec in pairs:
        tally[grade(item, *replay(rec, cfg))] += 1
    return tally


def with_(cfg: r.Config, name: str, value: float) -> r.Config:
    return replace(cfg, **{name: value})  # type: ignore[arg-type]


def cost(tally: dict[str, int]) -> int:
    loads = tally["wrong_route"] + tally["needless_route"]
    return WRONG_LOAD_COST * loads + tally["missed_route"] + tally["other_error"]


TUNED = tuple(name for name in r.THRESHOLDS if name != "pair")


def tune(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> r.Config:
    """Coordinate descent, one threshold at a time. Ties keep the value nearest the
    current one, so a threshold that changes nothing is left where it was."""
    cfg = r.Config()
    for _ in range(3):
        before = cfg
        for name in TUNED:
            current = getattr(cfg, name)
            best = min(
                GRID,
                key=lambda v: (
                    cost(score(pairs, with_(cfg, name, v))),
                    abs(v - current),
                ),
            )
            cfg = with_(cfg, name, best)
        if cfg == before:
            break
    return cfg


def sweep(args: argparse.Namespace) -> int:
    items = json.loads(args.set.read_text())
    saved = load_raw(args.raw)
    if foreign(items, saved):
        print(f"{args.raw} holds replies for a different set", file=sys.stderr)
        return 2
    recs = {rec["i"]: rec for rec in saved if rec["run"] == 0}
    pairs = [(items[i], recs[i]) for i in sorted(recs)]
    routable = [(it, rec) for it, rec in pairs if it["expect"] == "ROUTE"]
    in_shortlist = sum(
        bool(set(it["accept"]) & set(rec.get("shortlist", {}).values()))
        for it, rec in routable
    )
    halves = {
        s: [(it, rec) for it, rec in pairs if it["split"] == s]
        for s in ("tune", "held")
    }
    tuned = tune(halves["tune"])
    thresholds = {name: getattr(tuned, name) for name in r.THRESHOLDS}
    # A threshold is inert when no value on the grid changes any tuning-half outcome.
    inert = [
        name
        for name in TUNED
        if len(
            {
                tuple(replay(rec, with_(tuned, name, v)) for _, rec in halves["tune"])
                for v in GRID
            }
        )
        == 1
    ]
    report = {
        "intents": len(pairs),
        "missing": len(items) - len(pairs),
        "models": sorted({rec.get("model", "none") for rec in recs.values()}),
        "shortlist_recall": f"{in_shortlist}/{len(routable)}",
        "tuned": thresholds,
        "changed": {
            name: [getattr(r.Config(), name), value]
            for name, value in thresholds.items()
            if value != getattr(r.Config(), name)
        },
        "inert": inert,
        "default": {s: score(p, r.Config()) for s, p in halves.items()},
        "after": {s: score(p, tuned) for s, p in halves.items()},
    }
    print(json.dumps(report, indent=2))
    return 0


def compare(args: argparse.Namespace) -> int:
    """Score every run-0 reply of a set under fixed configs; nothing is tuned."""
    items = json.loads(args.set.read_text())
    raw = args.raw or default_out(args.set)
    saved = load_raw(raw)
    if foreign(items, saved):
        print(f"{raw} holds replies for a different set", file=sys.stderr)
        return 2
    first: dict[int, dict[str, Any]] = {}
    for rec in saved:
        if rec["run"] == 0:
            first.setdefault(rec["i"], rec)
    pairs = [(items[i], first[i]) for i in sorted(first)]
    configs = {"default": r.Config()}
    for spec in args.candidate:
        cfg = r.Config()
        for part in spec.split(","):
            name, _, text = part.partition("=")
            try:
                value = float(text)
            except ValueError:
                value = float("nan")
            if name not in r.THRESHOLDS or not r._prob(value):
                print(
                    f"bad candidate {part!r}: NAME in {r.THRESHOLDS}, VALUE 0 to 1",
                    file=sys.stderr,
                )
                return 2
            cfg = with_(cfg, name, value)
        configs[spec] = cfg
    report = {name: score(pairs, cfg) for name, cfg in configs.items()}
    print(
        json.dumps(
            {
                "intents": len(pairs),
                "missing": len(items) - len(pairs),
                "scores": report,
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate route.py thresholds against a labelled set."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect", help="live: one route per labelled intent")
    c.add_argument("--set", type=Path, default=HERE / "calibration-set.json")
    c.add_argument("--out", type=Path, help="default: the raw file named after --set")
    c.add_argument("--model", default="jev-1.14.0", help="pin a version, not latest")
    c.add_argument("--timeout", type=float, default=30.0)
    c.add_argument("--only", type=int, nargs="+", help="item indexes to run")
    c.add_argument("--run", type=int, default=0, help="repeat number (0 is the set)")
    c.add_argument("--exclude", nargs="+", default=[], help="skill ids to leave out")
    c.add_argument(
        "--config",
        type=Path,
        default=Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude"),
    )
    c.add_argument("--project", type=Path, default=Path.cwd())
    c.set_defaults(func=collect)
    s = sub.add_parser("sweep", help="offline: tune on one half, report both")
    s.add_argument("--set", type=Path, default=HERE / "calibration-set.json")
    s.add_argument("--raw", type=Path, default=HERE / "calibration-raw.jsonl")
    s.set_defaults(func=sweep)
    k = sub.add_parser(
        "compare", help="offline: score a whole set under fixed thresholds, no tuning"
    )
    k.add_argument("--set", type=Path, default=HERE / "calibration-set.json")
    k.add_argument("--raw", type=Path, help="default: the raw file named after --set")
    k.add_argument(
        "--candidate",
        nargs="+",
        default=[],
        metavar="NAME=VALUE[,NAME=VALUE]",
        help="thresholds to try against the skill router's defaults",
    )
    k.set_defaults(func=compare)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
