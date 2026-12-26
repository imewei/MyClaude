#!/usr/bin/env python3
"""daily-research-journal: journal RSS in NetNewsWire -> screened candidates -> one reviewed vault ingest.

Usage: drj.py <command> [options]

  config init | show | set KEY JSON   settings, kept outside the plugin and outside the vault
  doctor                              is everything ready? (changes nothing)
  feeds discover | list | set TIER URL...
  fetch [--all] [--from-dir DIR]      retrieve the feeds that are due, one call per feed
  screen                              normalise, match the 40 topics, deduplicate, pick what to read
  read [--from-dir DIR]               retrieve the picked articles and grade the evidence
  plan PLAN.json                      build the ingest bundle and have the engine inspect it
  apply --approved SHA256             apply the inspected bundle, verify, then record it
  dismiss KEY... [--reason TEXT]      drop candidates judged irrelevant
  mark-read [--undo]                  mark this run's handled articles as read in NetNewsWire (opt-in)
  status                              coverage, pending queue, last run

Exit codes: 0 ok · 1 not ready or refused · 2 usage.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import sys
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))

import drj_nnw as nnw
import drj_topics as tp
import drj_vault as vt

SKILL = Path(__file__).resolve().parent.parent
TEMPLATE = SKILL / "references" / "config.template.json"
STATUS_ORDER = (
    "FAILED",
    "MALFORMED",
    "SATURATED",
    "STALE_SUSPECTED",
    "UNKNOWN",
    "OBSERVED",
)
SEEN_CAP = 2000


class Stop(RuntimeError):
    """A refusal with a message for the user; nothing further is done."""


def config_path() -> Path:
    return (
        Path(
            os.environ.get("DRJ_CONFIG_DIR") or "~/.config/daily-research-journal"
        ).expanduser()
        / "config.json"
    )


def state_dir() -> Path:
    if os.environ.get("DRJ_STATE_DIR"):
        return Path(os.environ["DRJ_STATE_DIR"]).expanduser()
    # The Hermes port of this skill keeps a different state.json in this folder: use it only if
    # an earlier version of this helper already did.
    folder = Path("~/.local/state/daily-research-journal").expanduser()
    try:
        ours = "items" in json.loads((folder / "state.json").read_text("utf-8"))
    except (OSError, ValueError):
        ours = False
    return folder if ours else folder.with_name("daily-research-journal-claude")


def load_config() -> dict[str, Any]:
    cfg: dict[str, Any] = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    if not config_path().is_file():
        raise Stop(
            f"no configuration at {config_path()}: run setup (drj.py config init)"
        )
    cfg.update(json.loads(config_path().read_text(encoding="utf-8")))
    return cfg


def save_json(path: Path, data: Any) -> None:
    """Atomic write: an interrupted run leaves the old file, never half of a new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def load_state() -> dict[str, Any]:
    path = state_dir() / "state.json"
    if path.is_file():
        state = dict(json.loads(path.read_text(encoding="utf-8")))
        shorten_dois(state["items"])
        return state
    return {"schema": 1, "feeds": {}, "items": {}, "current_run": None}


def shorten_dois(items: dict[str, Any]) -> None:
    """Correct DOIs saved up to 4.1.6 with the rest of the publisher's link still attached."""
    renamed = {}
    for key, item in list(items.items()):
        doi = nnw.identify("", item["url"])["doi"] if item.get("doi") else None
        if doi and item["doi"].startswith(f"{doi}/") and f"doi:{doi}" not in items:
            renamed[key] = f"doi:{doi}"
            items[f"doi:{doi}"] = items.pop(key) | {"key": f"doi:{doi}", "doi": doi}
    for item in items.values():
        if item.get("possible_duplicate_of") in renamed:
            item["possible_duplicate_of"] = renamed[item["possible_duplicate_of"]]


@contextlib.contextmanager
def locked() -> Iterator[None]:
    """One writer at a time on this machine. It does not see another device editing the vault."""
    if config_path().is_file():
        vault = json.loads(config_path().read_text(encoding="utf-8")).get("vault")
        if vault and state_dir().resolve().is_relative_to(
            Path(vault).expanduser().resolve()
        ):
            raise Stop(
                f"the state folder {state_dir()} is inside the vault: move DRJ_STATE_DIR out of it"
            )
    state_dir().mkdir(parents=True, exist_ok=True)
    with open(state_dir() / "lock", "w", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise Stop("another daily-research-journal run holds the lock") from e
        yield


def now(cfg: dict[str, Any]) -> datetime:
    """Current time in the configured zone (DRJ_NOW overrides it, for tests)."""
    zone = ZoneInfo(cfg["timezone"]) if cfg.get("timezone") else None
    fixed = os.environ.get("DRJ_NOW")
    return (
        datetime.fromisoformat(fixed).astimezone(zone)
        if fixed
        else datetime.now(zone).astimezone(zone)
    )


def vault_and_engine(cfg: dict[str, Any]) -> tuple[Path, vt.Engine]:
    """The readiness gate every run passes first. It never adopts or repairs a vault."""
    if not cfg.get("vault"):
        raise Stop("vault is not set: run setup")
    vault, engine = (
        Path(cfg["vault"]).expanduser(),
        vt.Engine(cfg.get("engine_root", "")),
    )
    problems, _ = vt.readiness(engine, vault)
    if problems:
        raise Stop(
            "the vault is not ready, nothing was done:\n  - " + "\n  - ".join(problems)
        )
    return vault, engine


def run_dir(state: dict[str, Any]) -> Path:
    if not state.get("current_run"):
        raise Stop("no run in progress: start with fetch")
    return state_dir() / "runs" / str(state["current_run"])


def feeds_by(cfg: dict[str, Any], field: str) -> dict[str, dict[str, Any]]:
    return {
        f[field]: f
        for f in cfg.get("feeds", [])
        if f.get("enabled", True) and f.get("tier") in ("A", "B", "C")
    }


def client(cfg: dict[str, Any]) -> nnw.NnwClient:
    return nnw.NnwClient(list(cfg.get("nnw_command") or []))


# --- config, doctor, feeds -------------------------------------------------------------------


def cmd_config(args: argparse.Namespace) -> None:
    path = config_path()
    if args.action == "init":
        if not path.is_file():
            save_json(path, {})
        print(f"configuration: {path}\nstate: {state_dir()}")
        return
    user = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if args.action == "set":
        if args.key not in json.loads(TEMPLATE.read_text(encoding="utf-8")):
            raise Stop(f"unknown setting {args.key!r}")
        try:
            user[args.key] = json.loads(args.value)
        except ValueError:
            user[args.key] = args.value
        save_json(path, user)
    print(
        json.dumps(
            {
                k: v
                for k, v in load_config().items()
                if k != "feeds" or args.action == "show"
            },
            indent=1,
            ensure_ascii=False,
        )
    )


def cmd_doctor(args: argparse.Namespace) -> None:
    failed = False

    def line(ok: bool | None, text: str) -> None:
        nonlocal failed
        failed |= ok is False
        print(f"{'ok  ' if ok else 'warn' if ok is None else 'FAIL'}  {text}")

    line(
        sys.version_info >= (3, 11),
        f"Python {sys.version.split()[0]} (the engine needs 3.11 or newer)",
    )
    try:
        cfg = load_config()
    except Stop as e:
        line(False, str(e))
        raise SystemExit(1) from None
    line(
        bool(cfg.get("vault")) and Path(cfg["vault"]).expanduser().is_dir(),
        f"vault folder: {cfg.get('vault') or '(not set)'}",
    )
    try:
        engine = vt.Engine(cfg.get("engine_root", ""))
        line(True, f"claude-obsidian engine: {engine.root}")
        if cfg.get("vault"):
            problems, warnings = vt.readiness(engine, Path(cfg["vault"]).expanduser())
            for p in problems:
                line(False, p)
            for w in warnings:
                line(None, w)
            if not problems:
                line(True, "vault is adopted and both ledgers read")
    except vt.VaultError as e:
        line(False, str(e))
    line(
        bool(cfg.get("nnw_command")),
        f"NetNewsWire MCP command: {' '.join(cfg.get('nnw_command') or []) or '(not set)'}",
    )
    if args.nnw and cfg.get("nnw_command"):
        try:
            with client(cfg) as c:
                line(
                    True,
                    f"NetNewsWire answers: {len(nnw.parse_feeds(c.call('list_feeds')))} subscriptions",
                )
                if not c.accepts("search_articles", "feedUrls"):
                    line(
                        None,
                        "this server lacks the feed filters of github.com/imewei/netnewswire-mcp:"
                        " runs are slower, large feeds are cut at 200 and mark-read is unavailable",
                    )
        except nnw.NnwError as e:
            line(False, str(e))
    approved = feeds_by(cfg, "url")
    line(
        bool(approved),
        f"{len(approved)} approved journal feed(s)"
        + (
            ""
            if approved
            else ": none approved, so nothing is scanned (feeds discover, then feeds set)"
        ),
    )
    raise SystemExit(1 if failed else 0)


def cmd_feeds(args: argparse.Namespace) -> None:
    cfg = load_config()
    inventory_path = state_dir() / "feeds-inventory.json"
    if args.action == "discover":
        with client(cfg) as c:
            inventory = nnw.parse_feeds(c.call("list_feeds"))
        save_json(inventory_path, inventory)
        tiers = {f["url"]: f.get("tier", "") for f in cfg.get("feeds", [])}
        for f in inventory:
            flag = "MALFORMED" if f["malformed"] else tiers.get(f["url"], "-")
            print(f"{flag}\t{f['name']}\t{f['folder']}\t{f['url']}")
        print(
            f"{len(inventory)} subscriptions, {sum(f['malformed'] for f in inventory)} malformed; saved to {inventory_path}"
        )
    elif args.action == "set":
        if not inventory_path.is_file():
            raise Stop("no inventory yet: run feeds discover")
        known = {
            f["url"]: f
            for f in json.loads(inventory_path.read_text(encoding="utf-8"))
            if not f["malformed"]
        }
        missing = [u for u in args.urls if u not in known]
        if missing:
            raise Stop(
                "not an exact URL of a well-formed subscription: " + ", ".join(missing)
            )
        user = json.loads(config_path().read_text(encoding="utf-8"))
        feeds = {f["url"]: f for f in user.get("feeds", [])}
        for u in args.urls:
            feeds[u] = {
                **feeds.get(u, {}),
                "name": known[u]["name"],
                "url": u,
                "tier": args.tier,
                "enabled": args.tier != "D",
            }
        user["feeds"] = sorted(feeds.values(), key=lambda f: (f["tier"], f["name"]))
        save_json(config_path(), user)
        print(f"{len(args.urls)} feed(s) set to tier {args.tier}")
    else:
        for f in cfg.get("feeds", []):
            print(
                f"{f.get('tier')}\t{'on' if f.get('enabled', True) else 'off'}\t{f['name']}\t{f['url']}"
            )


# --- fetch -----------------------------------------------------------------------------------


def cmd_fetch(args: argparse.Namespace) -> None:
    cfg = load_config()
    vault_and_engine(cfg)
    state, moment = load_state(), now(cfg)
    feeds = feeds_by(cfg, "url")
    if not feeds:
        raise Stop(
            "no approved journal feeds: discovery mode only (feeds discover, then feeds set). Nothing is scanned."
        )
    # UTC: local time repeats an hour when daylight saving ends
    stamp = moment.astimezone(UTC)
    while (state_dir() / "runs" / f"{stamp:%Y%m%dT%H%M%S}").exists():
        stamp += timedelta(seconds=1)  # an earlier run's folder is never written over
    run_id = f"{stamp:%Y%m%dT%H%M%S}"
    rdir = state_dir() / "runs" / run_id
    (rdir / "raw").mkdir(parents=True, exist_ok=True)
    (rdir / "drafts").mkdir(exist_ok=True)
    run: dict[str, Any] = {
        "id": run_id,
        "started": moment.isoformat(),
        "feeds": [],
        "searches": [],
    }
    if args.from_dir:
        for n, path in enumerate(sorted(Path(args.from_dir).glob("*.json"))):
            data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            if "records" in data:  # the same shape check as a live call
                nnw.parse_records(json.dumps(data["records"]))
            kind = "searches" if "query" in data else "feeds"
            if kind == "feeds" and data.get("feed_url") not in feeds:
                raise Stop(f"{path.name}: feed_url is not an approved feed")
            save_json(rdir / "raw" / f"{n:03d}.json", data)
            run[kind].append(f"{n:03d}.json")
    else:
        due = []
        for url, f in feeds.items():
            last = state["feeds"].get(url, {}).get("last_success")
            interval = int(cfg["tier_interval_days"][f["tier"]])
            if (
                args.all
                or not last
                or (moment.date() - date.fromisoformat(last[:10])).days >= interval
            ):
                due.append(url)
        with client(cfg) as c:
            n = 0
            limit = min(int(cfg["feed_limit"]), c.max_limit())
            run["feed_limit"] = limit
            # without the filter, hits in other feeds use up the search limit
            scope = (
                {"feedUrls": list(feeds)}
                if c.accepts("search_articles", "feedUrls")
                else {}
            )
            for url in due:
                data = {"feed_url": url}
                try:
                    data["records"] = nnw.parse_records(
                        c.call(
                            "get_articles",
                            feedUrl=url,
                            limit=limit,
                            unreadOnly=False,
                        )
                    )
                except nnw.NnwError as e:
                    data["error"] = str(e)
                save_json(rdir / "raw" / f"{n:03d}.json", data)
                run["feeds"].append(f"{n:03d}.json")
                n += 1
            for phrase in list(cfg["search_phrases"])[
                : int(cfg["max_search_calls_per_run"])
            ]:
                data = {"query": phrase}
                try:
                    data["records"] = nnw.parse_records(
                        c.call(
                            "search_articles",
                            query=phrase,
                            limit=int(cfg["search_limit"]),
                            **scope,
                        )
                    )
                except nnw.NnwError as e:
                    data["error"] = str(e)
                save_json(rdir / "raw" / f"{n:03d}.json", data)
                run["searches"].append(f"{n:03d}.json")
                n += 1
        print(f"{len(due)} of {len(feeds)} approved feeds were due")
    save_json(rdir / "run.json", run)
    state["current_run"] = run_id
    save_json(state_dir() / "state.json", state)
    print(
        f"run {run_id}: {len(run['feeds'])} feed result(s), {len(run['searches'])} search result(s) in {rdir}"
    )


# --- screen ----------------------------------------------------------------------------------


def reconcile(state: dict[str, Any], filed: Callable[[str, str], bool]) -> int:
    """The source ledger is the record of what is filed: pending items found there are committed."""
    fixed = 0
    for item in state["items"].values():
        if item["status"] == "pending" and filed(item["key"], item["url"]):
            item["status"], fixed = "committed", fixed + 1
    return fixed


def is_revision(rec: dict[str, Any], old: dict[str, Any] | None) -> bool:
    """A later preprint version than any recorded for this item (none recorded counts as v1)."""
    if old is None or not rec["arxiv_version"]:
        return False
    have = [int(v[1:]) for v in old.get("versions", [])]
    return int(rec["arxiv_version"][1:]) > max(have, default=1)


def cmd_screen(_: argparse.Namespace) -> None:
    cfg = load_config()
    vault, engine = vault_and_engine(cfg)
    state, moment = load_state(), now(cfg)
    rdir = run_dir(state)
    run = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
    topics = tp.load_topics(
        Path(cfg["topics_file"]).expanduser()
        if cfg.get("topics_file")
        else SKILL / "references" / "topics.tsv"
    )
    by_url, by_name = feeds_by(cfg, "url"), feeds_by(cfg, "name")
    items: dict[str, dict[str, Any]] = state["items"]
    filed = vt.filed_check(engine, vt.ledger_sources(vault))
    reconciled = reconcile(state, filed)
    titles = {
        i["title_key"]: k
        for k, i in items.items()
        if len(i.get("title_key", "").split()) >= 4
    }
    counts = dict.fromkeys(
        (
            "new",
            "duplicate",
            "in_vault",
            "older_than_window",
            "no_match",
            "outside_allowlist",
            "malformed",
            "new_versions",
            "failed_searches",
        ),
        0,
    )
    revised: list[str] = run.get("revised", [])
    # [feed URL, article id] pairs still to be marked read
    to_mark: list[list[str]] = state.setdefault("to_mark", [])
    explore: list[dict[str, Any]] = []
    coverage = []
    today = moment.date()

    def consider(rec: dict[str, Any], tier: str, from_search: bool) -> None:
        counts["malformed"] += rec["malformed"]
        key = rec["key"]
        rec["sources"] = [[rec["feed_url"], a] for a in rec["nnw_ids"]]
        if key in items:
            old = items[key]
            pairs = sources(old)
            old["sources"] = pairs + [p for p in rec["sources"] if p not in pairs]
            old["nnw_ids"] = sorted(set(old["nnw_ids"]) | set(rec["nnw_ids"]))
            if is_revision(rec, old):
                old.setdefault("versions", []).append(rec["arxiv_version"])
                old["new_version"] = rec["arxiv_version"]
                counts["new_versions"] += 1
                if old["status"] == "committed":  # pending ones are listed by `read`
                    page = old.get("page") or "no page recorded"
                    revised.append(
                        f"new_version\t{rec['arxiv_version']}\t{key}\t{old['title']}\t{page}"
                    )
            counts["duplicate"] += 1
            return
        rec |= {
            "tier": tier,
            "from_search": from_search,
            "discovered": today.isoformat(),
            "status": "pending",
            "attempts": 0,
        }
        rec |= {
            "evidence": None,
            "versions": [rec["arxiv_version"]] if rec["arxiv_version"] else [],
        }
        if filed(key, rec["url"]):
            items[key] = rec | {"status": "committed"}
            counts["in_vault"] += 1
            return
        rec["topics_title"] = tp.match(topics, rec["match_title"])
        rec["topics_body"] = tp.match(topics, rec["summary"]) if rec["summary"] else {}
        rec["cls"] = tp.classify(
            rec["topics_title"], rec["topics_body"], tier, from_search
        )
        rec["score"] = tp.score(topics, rec["topics_title"], rec["topics_body"], tier)
        other = titles.get(rec["title_key"])
        if other and other != key:
            rec["possible_duplicate_of"] = (
                other  # same title, different identity: kept apart for review
            )
        if not rec["cls"] and rec["malformed"] and rec["nnw_ids"]:
            # its id is marked seen, so read it now: the cut-off text may hold the topic
            rec["cls"], rec["recover"] = "uncertain", True
        if rec["cls"]:
            items[key] = rec
            titles.setdefault(rec["title_key"], key)
            counts["new"] += 1
        elif tier in ("A", "B") and rec["nnw_ids"]:
            explore.append(rec)
        else:
            counts["no_match"] += 1

    for name in run["feeds"]:
        data = json.loads((rdir / "raw" / name).read_text(encoding="utf-8"))
        url = data["feed_url"]
        fstate = state["feeds"].setdefault(url, {"seen": [], "last_success": None})
        fstate["last_attempt"] = moment.isoformat()
        if "error" in data:
            fstate["status"] = "FAILED"
            coverage.append(
                {
                    "feed": by_url[url]["name"],
                    "status": "FAILED",
                    "flags": ["FAILED"],
                    "detail": data["error"][:200],
                }
            )
            continue
        records = [nnw.normalize(r, url) for r in data["records"]]
        first_scan, seen = not fstate["last_success"], set(fstate["seen"])
        dates = sorted(r["published"] for r in records if r["published"])
        flags = []
        if any(r["malformed"] for r in records):
            flags.append("MALFORMED")
        limit = int(run.get("feed_limit", cfg["feed_limit"]))
        # saved results do not say which limit cut them: 200 is the upstream server's
        if len(records) >= limit or ("feed_limit" not in run and len(records) == 200):
            flags.append(
                "SATURATED"
            )  # the limit cuts silently: older unseen articles may exist
        if dates and (today - date.fromisoformat(dates[-1])).days > int(
            cfg["stale_after_days"]
        ):
            flags.append("STALE_SUSPECTED")
        if not dates:
            flags.append("UNKNOWN")
        fresh = 0
        for raw, rec in zip(data["records"], records, strict=True):
            ids = rec["nnw_ids"]
            if raw.get("read") is True and ids and [url, ids[0]] in to_mark:
                to_mark.remove([url, ids[0]])  # the user read it: not ours to undo
            if ids and ids[0] in seen and not is_revision(rec, items.get(rec["key"])):
                continue
            fresh += 1
            cutoff = today - timedelta(days=int(cfg["initial_lookback_days"]))
            if (
                first_scan
                and rec["published"]
                and date.fromisoformat(rec["published"]) < cutoff
            ):
                counts["older_than_window"] += 1
            else:
                consider(rec, by_url[url]["tier"], False)
                if raw.get("read") is False and cfg["mark_read"] is True:
                    to_mark += [[url, a] for a in ids if [url, a] not in to_mark]
            fstate["seen"] += ids
        fstate["seen"] = fstate["seen"][-SEEN_CAP:]
        fstate["last_success"] = moment.isoformat()
        fstate["latest_published"] = dates[-1] if dates else None
        fstate["status"] = next(
            s for s in STATUS_ORDER if s in flags or s == "OBSERVED"
        )
        coverage.append(
            {
                "feed": by_url[url]["name"],
                "status": fstate["status"],
                "flags": flags,
                "records": len(records),
                "unseen": fresh,
                "latest": fstate["latest_published"],
            }
        )
    search_failures: list[str] = []
    for name in run["searches"]:
        data = json.loads((rdir / "raw" / name).read_text(encoding="utf-8"))
        if "error" in data:
            counts["failed_searches"] += 1
            search_failures.append(
                f"SEARCH_FAILED   {data['query']}  {data['error'][:200]}"
            )
        for raw in data.get("records", []):
            feed = (
                by_url.get(raw["feedUrl"])
                if raw.get("feedUrl")
                else by_name.get(str(raw.get("feed", "")))
            )
            if not feed:
                counts["outside_allowlist"] += 1
                continue
            rec = nnw.normalize(raw, feed["url"])
            seen_ids = state["feeds"].get(feed["url"], {}).get("seen", [])
            screened = bool(rec["nnw_ids"]) and rec["nnw_ids"][0] in seen_ids
            if is_revision(rec, items.get(rec["key"])) or (
                rec["key"] not in items and not screened
            ):
                consider(rec, feed["tier"], True)

    for i in (
        items.values()
    ):  # an exploratory pick that could not be read is not carried forward
        if i["status"] == "pending" and i.get("cls") == "explore" and not i["evidence"]:
            i |= {"status": "dismissed", "dismissed": "explore-not-read"}
    seed = int(run["id"].replace("T", ""))
    waiting = [
        i
        for i in items.values()
        if i["status"] == "pending"
        and not i["evidence"]
        and i["attempts"] < 3
        and i.get("cls")
    ]
    pool = {
        c: [
            i["key"]
            for i in sorted(waiting, key=lambda i: (-i["score"], i["key"]))
            if i["cls"] == c
        ]
        for c in tp.CLASSES[:3]
    }
    pool["explore"] = sorted({r["key"] for r in explore})
    picked = tp.allocate(
        pool, int(cfg["max_article_reads_per_run"]), dict(cfg["read_shares"]), seed
    )
    for rec in explore:
        if rec["key"] in picked:
            items[rec["key"]] = rec | {"cls": "explore"}
        else:
            counts["no_match"] += 1
    run |= {
        "coverage": coverage,
        "counts": counts,
        "to_read": picked,
        "seed": seed,
        "reconciled": reconciled,
        "revised": revised,
    }
    run["deferred"] = len(waiting) - sum(1 for i in waiting if i["key"] in picked)
    save_json(rdir / "run.json", run)
    save_json(state_dir() / "state.json", state)
    for c in coverage:
        print(
            f"{c['status']:<16}{c['feed']}  "
            + json.dumps(
                {k: v for k, v in c.items() if k not in ("feed", "status")},
                ensure_ascii=False,
            )
        )
    for line in [*search_failures, *revised]:
        print(line)
    print("counts: " + json.dumps(counts))
    by_class = {c: sum(1 for k in picked if items[k]["cls"] == c) for c in tp.CLASSES}
    print(
        f"to read: {len(picked)} of budget {cfg['max_article_reads_per_run']} {json.dumps(by_class)} (exploratory sample seed {seed}); deferred to a later run: {run['deferred']}"
    )


# --- read ------------------------------------------------------------------------------------


def read_one(c: nnw.NnwClient, aid: str, feed_url: str | None) -> dict[str, Any]:
    """One article from its own feed only: another feed's article can have the same id."""
    scoped = feed_url and c.accepts("read_article", "feedUrl")
    where = {"feedUrl": feed_url} if scoped else {}
    return dict(json.loads(c.call("read_article", articleId=aid, **where)))


def sources(item: dict[str, Any]) -> list[list[str]]:
    """[feed URL, article id] pairs; [] when an older version merged ids without their feeds."""
    if "sources" in item or len(item["nnw_ids"]) > 1:
        return list(item.get("sources", []))
    return [[item["feed_url"], a] for a in item["nnw_ids"]]


def cmd_read(args: argparse.Namespace) -> None:
    cfg = load_config()
    vault, engine = vault_and_engine(cfg)
    state = load_state()
    rdir = run_dir(state)
    run = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
    if "to_read" not in run:
        raise Stop("screen has not run for this run")
    topics = tp.load_topics(
        Path(cfg["topics_file"]).expanduser()
        if cfg.get("topics_file")
        else SKILL / "references" / "topics.tsv"
    )
    items: dict[str, dict[str, Any]] = state["items"]
    filed = vt.filed_check(engine, vt.ledger_sources(vault))
    known: list[str] = []
    (rdir / "content").mkdir(exist_ok=True)
    supplied = {}
    if args.from_dir:
        for path in Path(args.from_dir).glob("*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            supplied[str(data["id"])] = data["article"]
    todo = [
        k
        for k in run["to_read"]
        if k in items and items[k]["status"] == "pending" and not items[k]["evidence"]
    ]
    unread: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    with contextlib.ExitStack() as stack:
        c = None if args.from_dir or not todo else stack.enter_context(client(cfg))
        for key in todo:
            item = items[key]
            article: dict[str, Any] = {}
            aid = None
            item["attempts"] += 1
            item.pop("read_error", None)
            # a merged duplicate has one id per feed it came from; "" is an unknown feed
            pairs = sources(item)
            paired = {a for _, a in pairs}
            pairs += [["", a] for a in item["nnw_ids"] if a not in paired]
            for feed_url, aid in pairs:
                try:
                    article = dict(read_one(c, aid, feed_url) if c else supplied[aid])
                    scoped = feed_url and c and c.accepts("read_article", "feedUrl")
                    if c and not scoped and not item["malformed"]:
                        other = nnw.normalize({**article, "id": aid})
                        if other["title_key"] != item["title_key"]:
                            article = {}  # another feed's article has the same id
                            raise ValueError("the id led to a different article")
                    item.pop("read_error", None)
                    break
                except (nnw.NnwError, ValueError, KeyError) as e:
                    item["read_error"] = (
                        f"{str(e)[:160]}; any content is the feed's own summary from the list call"
                    )
            # a cut record's summary is too little to judge it by: keep it for another attempt
            if not article and (item.get("recover") or not item["summary"]):
                unread.append(item)
                continue  # stays pending; three failed attempts take it out of the read queue
            if item["problems"]:  # recover what the list record lost
                fixed = nnw.normalize(
                    {**article, "id": aid, "summary": ""}, item["feed_url"]
                )
                if not fixed["malformed"]:
                    for field in (
                        "title",
                        "match_title",
                        "title_key",
                        "url",
                        "date_raw",
                        "published",
                    ):
                        item[field] = fixed[field] or item[field]
                    item["feed"] = fixed["feed"] or item["feed"]
                    item["problems"], item["malformed"], item["recovered"] = (
                        fixed["problems"],
                        False,
                        True,
                    )
            if item.get("recover") and item["malformed"]:
                item["read_error"] = "the article came back without usable fields"
                unread.append(item)
                continue
            item["authors"] = str(article.get("authors") or "")[:300]
            text = nnw.article_text(article) or nnw.article_text(
                {"summary": item["summary"]}
            )
            ids = nnw.identify(aid or "", item["url"], text[:5000])
            better = f"doi:{ids['doi']}" if ids["doi"] else None
            if (
                better
                and better != key
                and key.split(":")[0] in ("url", "title", "pii")
            ):
                del items[key]
                if better in items:  # its other copies wait with it
                    twin = items[better]
                    twin["nnw_ids"] = sorted({*twin["nnw_ids"], *item["nnw_ids"]})
                    if pairs := sources(twin) + sources(item):
                        twin["sources"] = pairs
                if better in items or filed(better, item["url"]):
                    known.append(f"filed\t{better}\t{item['title']}")
                    continue  # the same publication is already tracked or filed under its DOI
                item["key"], item["doi"], key = better, ids["doi"], better
                items[key] = item
            # named after the publication, so a later `read` cannot reuse another paper's file
            content = (
                rdir
                / "content"
                / f"{hashlib.sha256(key.encode()).hexdigest()[:16]}.txt"
            )
            content.write_text(text + "\n", encoding="utf-8")
            item["content"], item["evidence"] = (
                str(content),
                nnw.evidence_level(text, item["title"]),
            )
            item["topics_title"] = tp.match(topics, item["match_title"])
            item["topics_body"] = tp.match(topics, text)
            was = item["cls"]
            found = tp.classify(
                item["topics_title"],
                item["topics_body"],
                item["tier"],
                item["from_search"],
            )
            item["cls"] = found or was
            item["score"] = tp.score(
                topics, item["topics_title"], item["topics_body"], item["tier"]
            )
            if not found and (was == "explore" or item.get("recover")):
                reason = (
                    "explore-no-match" if was == "explore" else "recovered-no-match"
                )
                item["status"], item["dismissed"] = "dismissed", reason
                dropped.append(item)
                continue
            page = f"{cfg['paper_folder']}/{vt.page_name(item['title'], key)}.md"
            if (vault / page).exists() or any(
                i.get("page") == page for k, i in items.items() if k != key
            ):
                page = f"{page[:-3]} ({vt.page_name('', key)[-24:]}).md"
            item["page"] = page
    save_json(state_dir() / "state.json", state)
    ready = sorted(
        (i for i in items.values() if i["status"] == "pending" and i["evidence"]),
        key=lambda i: (-i["score"], i["key"]),
    )
    notes = 0
    print("role\tevidence\tscore\tclass\ttopics\tkey")
    for i in ready:
        role = "queue"
        if i["evidence"] == "E1" and notes < int(cfg["max_paper_notes_per_run"]):
            role, notes = "note", notes + 1
        extra = {
            k: i[k]
            for k in ("possible_duplicate_of", "new_version", "recovered", "read_error")
            if i.get(k)
        }
        print(
            f"{role}\t{i['evidence']}\t{i['score']:.1f}\t{i['cls']}\t{','.join(sorted({**i['topics_body'], **i['topics_title']}))}\t{i['key']}"
        )
        print(
            f"\ttitle: {i['title']}\n\tfeed: {i['feed']}  published: {i['published'] or 'unknown'} (raw: {i['date_raw'] or 'none'})"
        )
        print(
            f"\turl: {i['url'] or 'none'}  doi: {i.get('doi') or 'none'}  authors: {i.get('authors') or 'not in the feed'}\n"
            f"\tcontent: {i['content']}\n\tpage: {i['page']}"
            + (f"\n\tnote: {json.dumps(extra)}" if extra else "")
        )
    for i in unread:  # nothing retrieved: a reading-queue line at most
        print(
            f"unread\tE0\t{i['score']:.1f}\t{i['cls']}\t\t{i['key']}\n\ttitle: {i['title']}\n\tfeed: {i['feed']}  url: {i['url'] or 'none'}"
            f"\n\tnote: {json.dumps({'read_error': i.get('read_error', 'no article id'), 'attempts': f'{i["attempts"]} of 3'})}"
        )
    for i in dropped:
        print(f"dropped\tno topic in its text\t{i['title']}")
    for line in [*known, *run.get("revised", [])]:
        print(line)
    late = [
        i
        for i in items.values()
        if i["status"] == "pending"
        and not i["evidence"]
        and i.get("cls")
        and i["key"] not in run["to_read"]
        and i["attempts"] < 3
    ]
    for i in sorted(late, key=lambda i: (-i["score"], i["key"])):
        print(
            f"deferred\tnot read\t{i['score']:.1f}\t{i['cls']}\t\t{i['key']}\n\ttitle: {i['title']}\n\tfeed: {i['feed']}  url: {i['url'] or 'none'}"
        )
    print(
        f"read budget {cfg['max_article_reads_per_run']}: {len(todo)} read attempt(s) in this call; "
        f"{len(ready)} with content ({notes} 'note' rows, {len(ready) - notes} 'queue' rows), "
        f"{len(unread)} unread, {len(dropped)} dropped by the helper, "
        f"{sum(1 for k in todo if k in items and items[k].get('recovered'))} recovered; "
        f"{len(late)} over budget ('deferred' rows, read in a later run). Drafts go in {rdir / 'drafts'}"
    )


# --- plan, apply -----------------------------------------------------------------------------


def cmd_plan(args: argparse.Namespace) -> None:
    cfg = load_config()
    vault, engine = vault_and_engine(cfg)
    state, moment = load_state(), now(cfg)
    rdir = run_dir(state)
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))

    def draft(name: str) -> str:
        path = Path(name) if Path(name).is_absolute() else rdir / "drafts" / name
        return path.read_text(encoding="utf-8")

    entries = list(plan.get("papers", []))
    if len(entries) > int(cfg["max_paper_notes_per_run"]):
        raise Stop(
            f"{len(entries)} paper notes exceed max_paper_notes_per_run ({cfg['max_paper_notes_per_run']})"
        )
    problems, papers = [], []
    utc_date, local_date = (
        moment.astimezone(UTC).date().isoformat(),
        moment.date().isoformat(),
    )
    for entry in entries:
        item = state["items"].get(entry["key"])
        if not item or item["status"] != "pending" or not item.get("page"):
            problems.append(
                f"{entry['key']}: not a pending candidate with retrieved content"
            )
            continue
        note = draft(entry["note"])
        problems += [
            f"{entry['note']}: {p}"
            for p in vt.check_note(
                note, "source", item["evidence"], bool(entry.get("external_evidence"))
            )
        ]
        kind, loc = nnw.locator(item["key"], item["url"])
        head = [
            f"Title: {item['title']}",
            f"Feed: {item['feed']}",
            f"URL: {item['url'] or 'none'}",
            f"DOI: {item['doi'] or 'none'}",
        ]
        head += [
            f"Published: {item['published'] or 'unknown'} (as given: {item['date_raw'] or 'none'})"
        ]
        head += [
            f"Retrieved: {utc_date} from NetNewsWire article {', '.join(item['nnw_ids']) or 'unknown'}",
            f"Evidence level: {item['evidence']}",
        ]
        body = Path(item["content"]).read_text(encoding="utf-8")
        papers.append(
            {
                "key": item["key"],
                "title": item["title"],
                "url": item["url"],
                "page": item["page"],
                "note": note,
                "kind": kind,
                "locator": loc,
                "capture": "\n".join(head) + "\n\n" + body,
            }
        )
    digest = draft(plan["digest"])
    problems += [f"{plan['digest']}: {p}" for p in vt.check_note(digest, "session")]
    if problems:
        raise Stop(
            "the drafts are not ready, nothing was built:\n  - "
            + "\n  - ".join(problems)
        )
    operation_id = f"drj-{moment.astimezone(UTC).strftime('%Y%m%dT%H%M%S')}"
    try:
        bundle = vt.build_bundle(
            vault,
            engine,
            operation_id=operation_id,
            utc_date=utc_date,
            local_date=local_date,
            papers=papers,
            digest_page=f"{cfg['digest_folder']}/{local_date} Research Digest.md",
            digest_text=digest,
            hot_text=draft(plan["hot_file"]) if plan.get("hot_file") else None,
        )
        save_json(rdir / "bundle.json", bundle)
        lint_before = engine.lint_total(vault)
        report = vt.inspect(engine, vault, rdir / "bundle.json")
    except vt.VaultError as e:
        raise Stop(str(e)) from e
    run = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
    run["plan"] = {
        "operation_id": operation_id,
        "approval": report["approval_sha256"],
        "keys": [p["key"] for p in papers],
        "lint_before": lint_before,
    }
    save_json(rdir / "run.json", run)
    print(
        f"inspected, nothing written yet. Operation {operation_id} ({bundle['operation_type']}) in vault {vault}"
    )
    for w in bundle["writes"]:
        print(f"  {w['mode']:<8}{w['path']}")
    print(f"approval: {report['approval_sha256']}")


def cmd_apply(args: argparse.Namespace) -> None:
    cfg = load_config()
    vault, engine = vault_and_engine(cfg)
    state, moment = load_state(), now(cfg)
    rdir = run_dir(state)
    run = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
    plan = run.get("plan")
    if not plan or plan.get("applied"):
        raise Stop("there is no inspected plan waiting: run plan")
    bundle = json.loads((rdir / "bundle.json").read_text(encoding="utf-8"))
    try:
        vt.apply(engine, vault, rdir / "bundle.json", args.approved)
    except vt.VaultError as e:
        raise Stop(str(e)) from e
    wrong = vt.verify(vault, bundle)
    if wrong:
        raise Stop(
            "applied, but these files do not read back as written (nothing was marked as filed): "
            + ", ".join(wrong)
        )
    for key in plan["keys"]:
        state["items"][key] |= {
            "status": "committed",
            "operation_id": plan["operation_id"],
            "committed": moment.date().isoformat(),
        }
    plan["applied"] = moment.isoformat()
    lint_after = engine.lint_total(vault)
    save_json(state_dir() / "state.json", state)
    save_json(rdir / "run.json", run)
    print(
        f"applied and read back: operation {plan['operation_id']}, {len(plan['keys'])} paper note(s), {len(bundle['writes'])} file(s) written"
    )
    if plan["lint_before"] is None or lint_after is None:
        print("lint: the report could not be read, so new issues were not checked")
    else:
        print(f"lint findings: {plan['lint_before']} before, {lint_after} after")


def cmd_dismiss(args: argparse.Namespace) -> None:
    state = load_state()
    unknown = [
        k for k in args.keys if state["items"].get(k, {}).get("status") != "pending"
    ]
    if unknown:
        raise Stop("not pending: " + ", ".join(unknown))
    for k in args.keys:
        state["items"][k] |= {"status": "dismissed", "dismissed": args.reason}
    save_json(state_dir() / "state.json", state)
    print(f"dismissed {len(args.keys)}")


def cmd_mark_read(args: argparse.Namespace) -> None:
    """Mark what was screened and is no longer queued, each article once and in its own feed."""
    cfg, state = load_config(), load_state()
    if cfg["mark_read"] is not True and not args.undo:
        raise Stop(
            "marking is off: the user turns it on with `config set mark_read true`"
        )
    rdir = run_dir(state)
    run = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
    waiting = {
        a
        for i in state["items"].values()
        if i["status"] == "pending"
        for a in i["nnw_ids"]
    }
    todo: dict[str, list[str]] = {}
    if args.undo:
        todo = run.get("marked_read", {})
    else:
        if "to_read" not in run:
            raise Stop("screen has not run for this run")
        if run.get("plan") and not run["plan"].get("applied"):
            raise Stop("this run's plan has not been applied: nothing was marked")
        approved = feeds_by(cfg, "url")
        for url, aid in state.get("to_mark", []):
            if url in approved and aid not in waiting:
                todo.setdefault(url, []).append(aid)
    if not todo:
        print("nothing to mark")
        return
    marked = failed = 0
    settled = {(u, a) for u, ids in todo.items() for a in ids} if args.undo else set()
    with client(cfg) as c:
        if not c.accepts("mark_articles", "feedUrl"):
            raise Stop(
                "this server cannot limit marking to one feed: use github.com/imewei/netnewswire-mcp"
            )
        if not args.undo:  # saved first, so an interrupted call can still be undone
            earlier = run.get("marked_read", {})
            run["marked_read"] = {
                u: sorted({*earlier.get(u, []), *todo.get(u, [])})
                for u in {*earlier, *todo}
            }
            save_json(rdir / "run.json", run)
        for url, ids in todo.items():
            for n in range(0, len(ids), 200):  # the tool's own limit
                try:
                    reply = c.call(
                        "mark_articles",
                        articleIds=ids[n : n + 200],
                        action="unread" if args.undo else "read",
                        feedUrl=url,
                    )
                    settled |= {(url, a) for a in ids[n : n + 200]}
                except nnw.NnwError as e:
                    failed += 1
                    reply = str(e)  # a partial failure still says how many were marked
                    print(f"MARK_FAILED\t{url}\t{e}")
                count = re.search(r"Marked (\d+)", reply)
                marked += int(count.group(1)) if count else 0
    # done, or undone for good: only a batch that failed is tried again
    state["to_mark"] = [p for p in state.get("to_mark", []) if tuple(p) not in settled]
    save_json(state_dir() / "state.json", state)
    if args.undo and not failed:
        del run["marked_read"]
        save_json(rdir / "run.json", run)
    print(
        f"marked {'unread' if args.undo else 'read'}: {marked} of {sum(map(len, todo.values()))} article(s) in {len(todo)} feed(s), {failed} failed call(s)"
    )


def cmd_status(_: argparse.Namespace) -> None:
    cfg, state = load_config(), load_state()
    items = state["items"].values()
    print(
        "items: "
        + json.dumps(
            {
                s: sum(1 for i in items if i["status"] == s)
                for s in ("pending", "committed", "dismissed")
            }
        )
    )
    names = {f["url"]: f["name"] for f in cfg.get("feeds", [])}
    for url, f in state["feeds"].items():
        print(
            f"{f.get('status', 'UNKNOWN'):<16}{names.get(url, url)}  last success {str(f.get('last_success'))[:10]}, latest article {f.get('latest_published')}"
        )
    never = [
        f["name"]
        for f in feeds_by(cfg, "url").values()
        if f["url"] not in state["feeds"]
    ]
    if never:
        print(f"never scanned: {', '.join(never)}")
    for i in sorted(
        (i for i in items if i["status"] == "pending"), key=lambda i: -i.get("score", 0)
    )[:20]:
        print(
            f"pending\t{i['evidence'] or 'unread'}\t{i.get('score', 0):.1f}\t{i['key']}\t{i['title'][:90]}"
        )
    print(f"current run: {state.get('current_run')}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="drj.py", description=(__doc__ or "").split("\n")[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("config")
    p.add_argument("action", choices=["init", "show", "set"])
    p.add_argument("key", nargs="?")
    p.add_argument("value", nargs="?")
    sub.add_parser("doctor").add_argument(
        "--nnw",
        action="store_true",
        help="also start the NetNewsWire server and list feeds",
    )
    p = sub.add_parser("feeds")
    p.add_argument("action", choices=["discover", "list", "set"])
    p.add_argument("tier", nargs="?", choices=["A", "B", "C", "D"])
    p.add_argument("urls", nargs="*")
    p = sub.add_parser("fetch")
    p.add_argument(
        "--all", action="store_true", help="scan every approved feed, due or not"
    )
    p.add_argument(
        "--from-dir", help="use saved tool results instead of calling the server"
    )
    sub.add_parser("screen")
    sub.add_parser("read").add_argument("--from-dir")
    sub.add_parser("plan").add_argument("plan")
    sub.add_parser("apply").add_argument("--approved", required=True)
    p = sub.add_parser("dismiss")
    p.add_argument("keys", nargs="+")
    p.add_argument("--reason", default="judged not relevant")
    sub.add_parser("mark-read").add_argument(
        "--undo", action="store_true", help="mark them unread again"
    )
    sub.add_parser("status")
    args = parser.parse_args(argv)
    if (
        args.command == "config"
        and args.action == "set"
        and (args.key is None or args.value is None)
    ):
        parser.error("config set needs KEY and a JSON value")
    if (
        args.command == "feeds"
        and args.action == "set"
        and not (args.tier and args.urls)
    ):
        parser.error("feeds set needs a tier (A, B, C or D) and at least one feed URL")
    handler = globals()[f"cmd_{args.command.replace('-', '_')}"]
    try:
        if args.command in ("config", "doctor", "status") or (
            args.command == "feeds" and args.action == "list"
        ):
            handler(args)
        else:
            with locked():
                handler(args)
    except (Stop, nnw.NnwError, vt.VaultError) as e:
        print(f"drj: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
