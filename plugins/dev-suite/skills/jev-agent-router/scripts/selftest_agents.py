#!/usr/bin/env python3
"""Offline self-check for route_agents.py: no key, no network, a fake Jev.

Run: python3 selftest_agents.py
The fake Jev is the one jev-skill-router's selftest uses; it is loaded from that skill.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SIBLING = HERE.parents[1] / "jev-skill-router" / "scripts"
sys.path.insert(0, str(HERE))
import route_agents as ra

r = ra.r
# A different module name: ours is also called selftest and would shadow the sibling's.
spec = importlib.util.spec_from_file_location("skill_selftest", SIBLING / "selftest.py")
assert spec and spec.loader
skill_selftest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(skill_selftest)
Fake = skill_selftest.Fake

passed = failed = 0
SECRETISH = (
    "tok" + "en: " + "abcdefgh" + "12345678"
)  # built here so scanners stay quiet


def check(name: str, ok: bool) -> None:
    global passed, failed
    passed, failed = passed + bool(ok), failed + (not ok)
    print(("ok   " if ok else "FAIL ") + name)


def agent(folder: Path, name: str, front: str, body: str = "You are an agent.") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.md"
    path.write_text(f"---\n{front}\n---\n\n{body}\n")
    return path


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="jev-agent-selftest-"))
    config, project = tmp / "claude", tmp / "project"

    # --- frontmatter: the three ways `tools` is written ---
    def tools_of(value: str) -> str:
        path = agent(tmp / "t", "x", f"name: x\ndescription: Does x.\ntools: {value}")
        found = ra.read_agent(path, "")
        return found.tools if found else "NONE"

    check("tools as a comma list", tools_of("Read, Grep, Bash") == "Read, Grep, Bash")
    check("tools as an inline array", tools_of('["Write", "Read"]') == "Write, Read")
    path = agent(
        tmp / "t", "y", "name: y\ndescription: Does y.\ntools:\n  - Read\n  - Edit"
    )
    found = ra.read_agent(path, "")
    check("tools as a dash list", found is not None and found.tools == "Read, Edit")
    lone_agent = ra.read_agent(agent(tmp / "t", "z", "name: z\ndescription: Z."), "")
    readonly = ra.read_agent(
        agent(tmp / "t", "w", "name: w\ndescription: W.\ntools: Read, Grep, Bash"), ""
    )
    check(
        "unlisted tools mean edit access",
        lone_agent is not None and ra.has_edit_tools(lone_agent),
    )
    check(
        "a read-only tool list has none",
        readonly is not None and not ra.has_edit_tools(readonly),
    )

    twin = agent(tmp / "twin", "dup", "name: dup\ndescription: Twin of itself.")
    os.symlink(twin, tmp / "twin/dup-alias.md")
    pair = [("demo:", twin), ("", tmp / "twin/dup-alias.md")]
    check(
        "an excluded entry does not hide its symlinked alias",
        [a.id for a in ra.build_catalog(pair, frozenset({"demo:dup"}))] == ["dup"]
        and [a.id for a in ra.build_catalog(pair, frozenset())] == ["demo:dup"],
    )
    ranker = {"q": {"type": "choice", "criteria": {"c0": "a", "c1": "b"}}}
    crashed = False
    try:
        r.ask(
            lambda _p: {
                "model": "m",
                "answers": {
                    "q": {
                        "type": "choice",
                        "choice": [],
                        "confidence": 0.9,
                        "probabilities": {"c0": 0.6, "c1": 0.4},
                    }
                },
            },
            "m",
            "hi",
            ranker,
        )
    except r.Unavailable:
        pass
    except TypeError:
        crashed = True
    check("a list as the choice is invalid_response, not a crash", not crashed)

    # --- discovery: Claude Code layout ---
    on, off = tmp / "cache/on", tmp / "cache/off"
    agent(
        on / "agents",
        "builder",
        "name: builder\ndescription: Builds things.\ntools: Read, Write\nmodel: sonnet",
    )
    agent(
        on / "agents",
        "auditor",
        "name: auditor\ndescription: Audits code.\ntools: Read, Grep\nmodel: opus",
        f"{SECRETISH} to log in",
    )
    agent(
        on / "agents",
        "pass-only",
        "name: pass-only\ndescription: Use only as one of a review's fan-out passes, never standalone.",
    )
    agent(on / "agents", "empty", "name: empty\ndescription:")
    agent(on / "extra", "listed", "name: listed\ndescription: Listed in the manifest.")
    agent(
        off / "agents", "disabled", "name: disabled\ndescription: In a disabled plugin."
    )
    (on / ".claude-plugin").mkdir(parents=True)
    (on / ".claude-plugin/plugin.json").write_text(
        json.dumps({"agents": ["./agents/builder.md", "./extra", "../outside"]})
    )
    agent(tmp / "outside", "escape", "name: escape\ndescription: Outside the plugin.")
    agent(
        project / ".claude/agents", "proj", "name: proj\ndescription: A project agent."
    )
    agent(config / "agents", "mine", "name: mine\ndescription: A user agent.")
    (config / "plugins").mkdir(parents=True)
    (config / "plugins/installed_plugins.json").write_text(
        json.dumps(
            {
                "plugins": {
                    "demo@market": [{"installPath": str(on)}],
                    "gone@market": [{"installPath": str(off)}],
                }
            }
        )
    )
    (config / "settings.json").write_text(
        json.dumps({"enabledPlugins": {"demo@market": True, "gone@market": False}})
    )
    sources = ra.claude_agent_sources(config, project)
    catalog = ra.build_catalog(sources, frozenset())
    ids = [a.id for a in catalog]
    check(
        "plugin agents get a plugin: prefix",
        "demo:auditor" in ids and "demo:builder" in ids,
    )
    check(
        "agents named in the manifest are found once",
        ids.count("demo:builder") == 1 and "demo:listed" in ids,
    )
    check("a manifest path outside the plugin is ignored", "demo:escape" not in ids)
    check("a disabled plugin is skipped", not any(i.startswith("gone:") for i in ids))
    check("project and user agents keep bare names", "proj" in ids and "mine" in ids)
    check("a fan-out-only agent is not offered", "demo:pass-only" not in ids)
    check("an agent without a description is not offered", "demo:empty" not in ids)
    by_id = {a.id: a for a in catalog}
    check(
        "tools and model are kept",
        by_id["demo:auditor"].tools == "Read, Grep"
        and by_id["demo:auditor"].model == "opus",
    )
    check(
        "a secret-looking body excerpt is dropped", by_id["demo:auditor"].excerpt == ""
    )
    check(
        "--exclude drops by name or id",
        {
            a.id for a in ra.build_catalog(sources, frozenset({"auditor", "mine"}))
        }.isdisjoint({"demo:auditor", "mine"}),
    )
    no_edit = {a.id for a in ra.build_catalog(sources, frozenset(), no_edit=True)}
    check(
        "--no-edit-tools keeps read-only agents only",
        "demo:auditor" in no_edit
        and "demo:builder" not in no_edit
        and "mine" not in no_edit,
    )

    # --- tools as Claude Code reads them: memory, disallowedTools, worker-only agents ---
    def made(name: str, front: str) -> Any:
        return ra.read_agent(agent(tmp / "m", name, f"name: {name}\n{front}"), "")

    keeper = made(
        "keeper", "description: Keeps notes.\ntools: Read, Grep\nmemory: project"
    )
    check(
        "memory adds the Write and Edit that Claude Code grants for it",
        keeper is not None
        and keeper.tools == "Read, Grep, Write, Edit"
        and ra.has_edit_tools(keeper),
    )
    plain = made("plain", "description: Reads only.\ntools: Read, Grep")
    check(
        "no memory field leaves a read-only list read-only",
        plain is not None and not ra.has_edit_tools(plain),
    )
    locked = made(
        "locked", "description: Reviews.\ndisallowedTools: Write, Edit, NotebookEdit"
    )
    check(
        "all tools minus the edit tools is read-only, and is shown that way",
        locked is not None
        and not ra.has_edit_tools(locked)
        and ra.shown_tools(locked) == "all except Write, Edit, NotebookEdit",
    )
    half = made("half", "description: Edits some.\ndisallowedTools: Write")
    check(
        "removing only Write still leaves Edit",
        half is not None and ra.has_edit_tools(half),
    )
    check(
        "an agent used exclusively by one skill is not offered",
        made("helper", "description: Teaches. Used exclusively by the teach skill.")
        is None,
    )
    found_agents = subprocess.run(
        [
            sys.executable,
            str(HERE / "route_agents.py"),
            "catalog",
            "--roots",
            str(tmp / "m"),
            "--exclude",
            "keeper",
            "kepper",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    listing = json.loads(found_agents.stdout)
    check(
        "--exclude names that match no agent are listed",
        listing["exclude_not_found"] == ["kepper"],
    )

    # --- routing with a fake Jev ---
    def run(
        want: str,
        intent: str = "Audit the numerics of a solver, read-only.",
        **kw: float,
    ) -> tuple[dict[str, Any], Any]:
        fake = Fake(want, **kw)
        return ra.route(intent, catalog, lambda: fake), fake

    out, fake = run("demo:auditor")
    check(
        "ROUTE names the agent, not a skill",
        out["outcome"] == "ROUTE"
        and out["agent"] == "demo:auditor"
        and "skill" not in out,
    )
    check(
        "ROUTE reports the agent's tools and model",
        out["agent_tools"] == "Read, Grep" and out["agent_model"] == "opus",
    )
    check(
        "candidates carry tools and model",
        all("tools" in c and "model" in c for c in out["candidates"]),
    )
    check("a normal run is two requests", out["requests"] == 2 and len(fake.calls) == 2)
    final = fake.calls[-1]["questions"]
    listed = next(
        v for v in final["route"]["criteria"].values() if v.startswith("demo:auditor:")
    )
    check("the final question shows the tools", "[tools: Read, Grep]" in listed)
    check(
        "the final question says agent, not skill",
        "subagent" in final["route"]["instructions"]
        and "skill" not in final["route"]["instructions"].lower(),
    )
    first = fake.calls[0]["questions"]["rank"]["criteria"]
    check(
        "the first ranking sends no tools or body",
        not any("[tools:" in v for v in first.values()),
    )
    check(
        "only intent and descriptions are sent",
        set(fake.calls[0]["state"]) == {"request"},
    )

    out, _ = run(r.NO_SKILL, need=0.1)
    check(
        "an ordinary reply gives NO_AGENT",
        out["outcome"] == "NO_AGENT" and out["agent"] is None,
    )
    out, _ = run(r.REVIEW, review=0.9)
    check(
        "an unsure Jev gives REVIEW",
        out["outcome"] == "REVIEW" and out["agent"] is None,
    )
    out, _ = run("demo:auditor", need=0.1)
    check(
        "a weak need for a specialist is not a ROUTE",
        out["outcome"] == "REVIEW" and out["reason"] == "uncertain_need",
    )

    out, _ = run("demo:auditor", review=0.8)
    check(
        "needs_review 0.8 still routes under the agent default",
        out["outcome"] == "ROUTE" and ra.agent_defaults().review == 0.85,
    )
    out, _ = run("demo:auditor", review=0.9)
    check(
        "needs_review 0.9 is REVIEW with the reason clarification_required",
        out["outcome"] == "REVIEW"
        and out["reason"] == "clarification_required"
        and out.get("review_kind") == "unclear",
    )

    out, _ = run("demo:auditor", review=0.85)
    check(
        "a needs_review score equal to the threshold is REVIEW",
        out["outcome"] == "REVIEW" and out["reason"] == "clarification_required",
    )

    out = ra.route("ok", catalog, lambda: Fake("x"))
    check(
        "a bare acknowledgement is NO_AGENT with no request",
        out["outcome"] == "NO_AGENT" and out["requests"] == 0,
    )
    out = ra.route(f"use {SECRETISH}", catalog, lambda: Fake("x"))
    check(
        "a secret in the intent sends nothing",
        out["reason"] == "sensitive_request" and out["requests"] == 0,
    )
    out = ra.route("x" * 3000, catalog, lambda: Fake("x"))
    check("a long intent is refused", out["reason"] == "intent_too_long")
    out = ra.route("Audit the solver.", [], lambda: Fake("x"))
    check(
        "an empty catalogue is UNAVAILABLE",
        out["outcome"] == "UNAVAILABLE" and out["reason"] == "no_agents",
    )

    fake = Fake("demo:auditor")
    fake.fail_on = 2
    out = ra.route("Audit the solver.", catalog, lambda: fake)
    check(
        "a failed request is UNAVAILABLE with its reason",
        out["outcome"] == "UNAVAILABLE" and out["reason"] == "http_503",
    )
    fake = Fake("demo:auditor")
    fake.mangle = True
    out = ra.route("Audit the solver.", catalog, lambda: fake)
    check(
        "a malformed reply is UNAVAILABLE",
        out["outcome"] == "UNAVAILABLE" and out["reason"] == "invalid_response",
    )

    # --- command line ---
    script = HERE / "route_agents.py"
    env = {"PATH": "/usr/bin:/bin", "CLAUDE_CONFIG_DIR": str(config)}
    done = subprocess.run(
        [sys.executable, str(script), "route", "--intent", "Audit the solver."],
        capture_output=True,
        text=True,
        cwd=project,
        env=env,
        check=False,
    )
    check(
        "no key means UNAVAILABLE missing_api_key",
        json.loads(done.stdout)["reason"] == "missing_api_key",
    )
    done = subprocess.run(
        [sys.executable, str(script), "catalog", "--no-edit-tools"],
        capture_output=True,
        text=True,
        cwd=project,
        env=env,
        check=False,
    )
    check(
        "catalog lists what would be ranked",
        {a["id"] for a in json.loads(done.stdout)["agents"]} == no_edit,
    )
    raw = tmp / "raw.jsonl"
    done = subprocess.run(
        [
            sys.executable,
            str(HERE / "calibrate_agents.py"),
            "collect",
            "--only",
            "0",
            "--out",
            str(raw),
            "--config",
            str(config),
        ],
        capture_output=True,
        text=True,
        cwd=project,
        env=env,
        check=False,
    )
    emptied = subprocess.run(
        [
            sys.executable,
            str(HERE / "calibrate_agents.py"),
            "collect",
            "--only",
            "0",
            "--out",
            str(tmp / "emptied.jsonl"),
            "--config",
            str(config),
            "--no-edit-tools",
            "--exclude",
            *sorted(no_edit),
        ],
        capture_output=True,
        text=True,
        cwd=project,
        env=env,
        check=False,
    )
    check(
        "collect --no-edit-tools filters the catalogue it ranks",
        emptied.returncode == 1 and "catalogue is empty" in emptied.stderr,
    )
    check(
        "a collect with no key fails and records nothing",
        done.returncode == 1
        and "missing_api_key" in done.stderr
        and (not raw.exists() or raw.stat().st_size == 0),
    )

    # --- the shared collect routine, with a stub in place of Jev ---
    cal: Any = importlib.import_module("calibrate")
    labelled = tmp / "calibration-set-x.json"
    labelled.write_text(
        json.dumps(
            [
                {"intent": "one", "expect": "ROUTE", "accept": ["a"], "split": "tune"},
                {"intent": "two", "expect": "ROUTE", "accept": ["a"], "split": "held"},
            ]
        )
    )

    def stub(outcome: str, source: str = "jev") -> Any:
        def route_fn(
            intent: str, _catalog: Any, _make: Any, _cfg: Any, trace: Any
        ) -> Any:
            trace.update(model="m", shortlist={}, answers={})
            return {"outcome": outcome, "reason": "stub", "source": source}

        return route_fn

    def collect_with(route_fn: Any, catalog: Any = (1,), **kw: Any) -> int:
        args = argparse.Namespace(set=labelled, out=None, only=None, run=0, **kw)
        return int(cal.collect_into(args, list(catalog), route_fn, ra.agent_defaults()))

    outfile = tmp / "calibration-raw-x.jsonl"
    check(
        "the default raw file is named after the set",
        cal.default_out(labelled) == outfile,
    )
    check(
        "a failed request is not recorded and exits 1",
        collect_with(stub("UNAVAILABLE")) == 1 and cal.load_raw(outfile) == [],
    )
    check("an empty catalogue collects nothing", collect_with(stub("ROUTE"), ()) == 1)
    outfile.write_text(
        '{"i": 0, "run": 0, "h": "'
        + cal.intent_hash("one")
        + '", "outcome": "ROUTE"}\n{"i": 1, "ru'
    )
    check(
        "a truncated last line is dropped and the file stays parseable",
        collect_with(stub("NO_AGENT")) == 0
        and [x["i"] for x in cal.load_raw(outfile)] == [0, 1]
        and [x["outcome"] for x in cal.load_raw(outfile)][1] == "NO_SKILL",
    )
    outfile.write_text('{"i": 0, "run": 0, "h": "wrong", "outcome": "ROUTE"}\n')
    check("replies from another set are refused", collect_with(stub("ROUTE")) == 2)
    outfile.unlink()
    args_dup = argparse.Namespace(set=labelled, out=None, only=[1, 1], run=0)
    cal.collect_into(args_dup, [1], stub("ROUTE"), ra.agent_defaults())
    check("a repeated --only index is run once", len(cal.load_raw(outfile)) == 1)
    labels = json.loads(labelled.read_text())
    saved_ok = cal.load_raw(outfile)
    check(
        "replies saved for another label order are foreign",
        not cal.foreign(labels, saved_ok) and cal.foreign(labels[::-1], saved_ok),
    )
    check(
        "an index outside the labels is foreign, including a negative one",
        cal.foreign(labels[:1], [{"i": 1, "run": 0}])
        and cal.foreign(labels, [{"i": -1, "run": 0}])
        and cal.foreign(labels, [{"i": -3, "run": 0}]),
    )
    stale = tmp / "stale.jsonl"
    stale.write_text(json.dumps({"i": 5, "run": 0, "outcome": "ROUTE"}) + "\n")
    codes = [
        cal.compare(argparse.Namespace(set=labelled, raw=stale, candidate=[])),
        cal.sweep(argparse.Namespace(set=labelled, raw=stale)),
        cal.collect_into(
            argparse.Namespace(set=labelled, out=stale, only=None, run=0),
            [1],
            stub("ROUTE"),
            ra.agent_defaults(),
        ),
    ]
    check(
        "compare, sweep and collect all refuse an out-of-range reply",
        codes == [2, 2, 2],
    )
    other = tmp / "other.jsonl"
    other.write_text(
        json.dumps({"i": 0, "run": 0, "eligible": 7, "outcome": "ROUTE"}) + "\n"
    )
    check(
        "collect refuses to resume into a file from a different catalogue size",
        cal.collect_into(
            argparse.Namespace(set=labelled, out=other, only=None, run=0),
            [1],
            stub("ROUTE"),
            ra.agent_defaults(),
        )
        == 2,
    )
    lone = tmp / "lone/jev-agent-router/scripts"
    lone.mkdir(parents=True)
    shutil.copy(script, lone / "route_agents.py")
    done = subprocess.run(
        [sys.executable, str(lone / "route_agents.py"), "catalog"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    check(
        "a missing skill router is reported, not a crash",
        json.loads(done.stdout)["reason"] == "skill_router_missing",
    )

    shutil.rmtree(tmp, ignore_errors=True)
    twin_probs = {"c0": 0.6, "c1": 0.35, r.NO_SKILL: 0.05, r.REVIEW: 0.0}
    twins = {
        "route": {"choice": "c0", "confidence": 0.6, "probabilities": twin_probs},
        "needs_specialist": {"noul": 0.9},
        "needs_review": {"noul": 0.1},
        "fit_c0": {"noul": 0.9},
        "fit_c1": {"noul": 0.9},
    }
    twin_agents = {k: ra.Agent(k, k, "", "", "") for k in ("c0", "c1")}
    check(
        "the agent router leaves the near-duplicate exception off",
        ra.agent_defaults().pair == 0.0
        and r.decide(twins, ["c0", "c1"], twin_agents, ra.agent_defaults())[:2]
        == ("REVIEW", "low_confidence")
        and r.decide(twins, ["c0", "c1"], twin_agents, r.Config())[0] == "ROUTE",
    )

    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
