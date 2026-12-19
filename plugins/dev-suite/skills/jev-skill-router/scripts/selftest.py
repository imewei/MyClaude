#!/usr/bin/env python3
"""Offline self-check for route.py: a fake Jev transport, no network, no API key.

Run: python3 selftest.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import route as r

passed = failed = 0
SECRETISH = (
    "tok" + "en: " + "abcdefgh" + "12345678"
)  # built here so secret scanners stay quiet


def check(name: str, ok: bool) -> None:
    global passed, failed
    passed, failed = passed + bool(ok), failed + (not ok)
    print(("ok   " if ok else "FAIL ") + name)


def skill(folder: Path, name: str, front: str, body: str = "Body text.") -> None:
    (folder / name).mkdir(parents=True)
    (folder / name / "SKILL.md").write_text(
        f"---\n{front}\n---\n\n# {name}\n\n{body}\n"
    )


class Fake:
    """Answers like Jev. `want` is the skill id to favour; sentinels are named directly."""

    def __init__(
        self, want: str, need: float = 0.9, review: float = 0.1, fit: float = 0.9
    ) -> None:
        self.want, self.need, self.review, self.fit = want, need, review, fit
        self.calls: list[dict[str, Any]] = []
        self.fail_on: int | None = None
        self.mangle = False

    def __call__(self, payload: dict[str, Any]) -> Any:
        self.calls.append(payload)
        if self.fail_on == len(self.calls):
            raise r.Unavailable("http_503")
        answers: dict[str, Any] = {}
        for name, question in payload["questions"].items():
            if question["type"] == "noul":
                value = {
                    "needs_specialist": self.need,
                    "needs_review": self.review,
                }.get(name)
                if value is None:  # a fit question: high only for the wanted skill
                    wanted = (
                        question["instructions"]
                        .split("Candidate: ")[1]
                        .startswith(self.want + ":")
                    )
                    value = self.fit if wanted else 0.1
                answers[name] = {"type": "noul", "noul": value}
                continue
            keys = list(question["criteria"])
            hit = [
                k
                for k in keys
                if k == self.want or question["criteria"][k].startswith(self.want + ":")
            ]
            top = hit[0] if hit else r.NO_MATCH if r.NO_MATCH in keys else r.REVIEW
            rest = 0.1 / (len(keys) - 1)
            probs = {k: 0.9 if k == top else rest for k in keys}
            answers[name] = {
                "type": "choice",
                "choice": top,
                "confidence": 0.9,
                "probabilities": probs,
            }
        if self.mangle:
            del answers[next(iter(answers))]
        return {
            "model": "jev-test",
            "answers": answers,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="jev-selftest-"))
    config, project = tmp / "claude", tmp / "project"

    # --- frontmatter ---
    meta, body = r.split_frontmatter(
        '---\nname: a\ndescription: |\n  First line.\n  Second line.\nother: "quoted: yes"\n---\nBody\n'
    )
    check(
        "block-scalar description is parsed",
        meta["description"] == "First line. Second line.",
    )
    check(
        "quotes are stripped and the body is split off",
        meta["other"] == "quoted: yes" and body == "Body\n",
    )
    check(
        "folded continuation lines are joined",
        r.split_frontmatter("---\ndescription: one\n  two\n---\n")[0]["description"]
        == "one two",
    )
    check(
        "a file without frontmatter has no metadata",
        r.split_frontmatter("# title\n") == ({}, "# title\n"),
    )

    # --- discovery: Claude Code layout ---
    on, off = tmp / "cache/on", tmp / "cache/off"
    skill(
        on / "skills",
        "alpha",
        "name: alpha\ndescription: Rotate and merge PDF files.",
        f"{SECRETISH} to log in",
    )
    skill(
        on / "skills",
        "hidden",
        "name: hidden\ndescription: Internal.\ndisable-model-invocation: true",
    )
    skill(
        on / "skills",
        "using-superpowers",
        "name: using-superpowers\ndescription: Picks skills.",
    )
    skill(on / "skills", "nodesc", "name: nodesc")
    skill(
        on / "extra",
        "beta",
        "name: beta\ndescription: >-\n  Query spreadsheets\n  and CSV files.",
    )
    skill(off / "skills", "gamma", "name: gamma\ndescription: Disabled plugin skill.")
    skill(tmp / "shared", "delta", "name: delta\ndescription: Debug failing tests.")
    (on / ".claude-plugin").mkdir()
    (on / ".claude-plugin/plugin.json").write_text(
        json.dumps({"skills": ["./extra/beta", "../off/skills"]})
    )
    (config / "plugins").mkdir(parents=True)
    (config / "skills").mkdir()
    (project / ".claude/skills").mkdir(parents=True)
    os.symlink(tmp / "shared/delta", config / "skills/delta")
    os.symlink(tmp / "shared/delta", project / ".claude/skills/delta")
    (config / "plugins/installed_plugins.json").write_text(
        json.dumps(
            {
                "plugins": {
                    "on@m": [{"installPath": str(on)}],
                    "off@m": [{"installPath": str(off)}],
                }
            }
        )
    )
    (config / "settings.json").write_text(
        json.dumps({"enabledPlugins": {"on@m": True, "off@m": False}})
    )
    skills = r.build_catalog(r.claude_sources(config, project), r.SELECTORS)
    ids = [s.id for s in skills]
    check(
        "plugin skills get plugin:name ids, user skills bare names",
        ids == ["delta", "on:alpha", "on:beta"],
    )
    check(
        "disabled plugin, non-invocable, selector and undescribed skills are left out",
        not {"off:gamma", "on:hidden", "on:using-superpowers", "on:nodesc"} & set(ids),
    )
    check("a manifest path outside the plugin is ignored", "on:gamma" not in ids)
    alpha = next(s for s in skills if s.id == "on:alpha")
    check("an excerpt that looks like a secret is not kept", alpha.excerpt == "")
    check(
        "the excerpt is the body, not the frontmatter",
        "description" not in skills[0].excerpt and "delta" in skills[0].excerpt,
    )

    # --- routing ---
    fake = Fake("on:beta")
    out = r.route(
        "merge these csv exports into one sheet",
        skills,
        lambda: fake,
        r.Config(batch=2, shortlist=1),
    )
    check(
        "multi-batch: the skill in the last batch is routed",
        out["outcome"] == "ROUTE" and out["skill"] == "on:beta",
    )
    check(
        "multi-batch: one request per batch plus one final",
        out["requests"] == 3 == len(fake.calls),
    )
    first, last = fake.calls[0], fake.calls[-1]
    rank = first["questions"]["rank"]
    check(
        "payload shape matches the API",
        set(first) == {"model", "state", "questions"}
        and first["state"] == {"request": "merge these csv exports into one sheet"}
        and rank["type"] == "choice"
        and isinstance(rank["criteria"], dict)
        and r.NO_MATCH in rank["criteria"],
    )
    check(
        "the final request asks need, review, route and one fit per candidate",
        set(last["questions"])
        == {"route", "needs_specialist", "needs_review", "fit_c0", "fit_c2"},
    )
    check("the routed path is returned", out["path"].endswith("extra/beta/SKILL.md"))

    fake = Fake("on:beta")
    fake.fail_on = 2
    out = r.route(
        "merge these csv exports", skills, lambda: fake, r.Config(batch=2, shortlist=1)
    )
    check(
        "a failed batch gives UNAVAILABLE, not NO_SKILL",
        out["outcome"] == "UNAVAILABLE"
        and out["reason"] == "http_503"
        and out["skill"] is None,
    )
    check("no final request after a failed batch", len(fake.calls) == 2)

    fake = Fake("on:beta")
    fake.mangle = True
    out = r.route("merge these csv exports", skills, lambda: fake)
    check(
        "a reply with a missing answer gives UNAVAILABLE",
        (out["outcome"], out["reason"]) == ("UNAVAILABLE", "invalid_response"),
    )

    def bad(_payload: dict[str, Any]) -> Any:
        return {
            "model": "m",
            "answers": {
                "rank": {
                    "type": "choice",
                    "choice": "c0",
                    "confidence": 2,
                    "probabilities": {"c0": 1.0},
                }
            },
        }

    out = r.route("merge these csv exports", skills, lambda: bad, r.Config(shortlist=1))
    check(
        "a reply with the wrong options gives UNAVAILABLE",
        out["reason"] == "invalid_response",
    )

    def serve(reply: Any) -> Any:
        def send(_payload: Any) -> Any:
            return reply

        return send

    odd_choices: list[Any] = [[], {}, ["c0"], 7]
    for odd in odd_choices:
        reply = {
            "model": "m",
            "answers": {
                "q": {
                    "type": "choice",
                    "choice": odd,
                    "confidence": 0.9,
                    "probabilities": {"c0": 0.6, "c1": 0.4},
                }
            },
        }
        question = {"q": {"type": "choice", "criteria": {"c0": "a", "c1": "b"}}}
        try:
            r.ask(serve(reply), "m", "hi", question)
            rejected = False
        except r.Unavailable:
            rejected = True
        except TypeError:
            rejected = False
        check(f"a choice of {odd!r} is invalid_response, not a crash", rejected)

    real = tmp / "alias/real"
    real.mkdir(parents=True)
    (real / "SKILL.md").write_text(
        "---\nname: eps\ndescription: Alias test.\n---\nbody"
    )
    os.symlink(real, tmp / "alias/link")
    pair = [("demo:", real / "SKILL.md"), ("", tmp / "alias/link/SKILL.md")]
    check(
        "an excluded entry does not hide its symlinked alias",
        [s.id for s in r.build_catalog(pair, frozenset({"demo:eps"}))] == ["eps"]
        and [s.id for s in r.build_catalog(pair, frozenset())] == ["demo:eps"],
    )

    fake = Fake("on:beta")
    out = r.route(f"use {SECRETISH} to log in", skills, lambda: fake)
    check(
        "a secret-looking request is never sent",
        (out["reason"], out["source"], len(fake.calls))
        == ("sensitive_request", "local", 0),
    )
    out = r.route("  Thanks!  ", skills, lambda: fake)
    check(
        "an acknowledgement is answered locally",
        (out["outcome"], out["source"], len(fake.calls)) == ("NO_SKILL", "local", 0),
    )
    out = r.route("fix it", skills, lambda: fake)
    check("a short instruction is not treated as trivial", out["source"] == "jev")
    out = r.route("x" * 2001, skills, lambda: fake)
    check(
        "an over-long intent is refused, not truncated",
        out["reason"] == "intent_too_long",
    )
    check(
        "an empty catalogue is UNAVAILABLE",
        r.route("merge csv files", [], lambda: fake)["reason"] == "no_skills",
    )

    out = r.route("merge these csv exports", skills, lambda: Fake("on:beta", fit=0.2))
    check(
        "a poor fit is REVIEW with candidates listed",
        (out["outcome"], out["reason"]) == ("REVIEW", "poor_candidate_fit")
        and out["candidates"][0]["id"],
    )
    out = r.route("merge these csv exports", skills, lambda: Fake("on:beta", need=0.5))
    check("an uncertain need is REVIEW", out["reason"] == "uncertain_need")
    out = r.route(
        "merge these csv exports", skills, lambda: Fake("on:beta", review=0.8)
    )
    check("an ambiguous request is REVIEW", out["reason"] == "clarification_required")
    out = r.route("what is a git worktree?", skills, lambda: Fake(r.NO_SKILL, need=0.1))
    check(
        "no skill needed is NO_SKILL from Jev",
        (out["outcome"], out["source"]) == ("NO_SKILL", "jev"),
    )
    out = r.route("what is a git worktree?", skills, lambda: Fake(r.NO_SKILL, need=0.6))
    check(
        "no-skill choice with a real need is REVIEW",
        out["reason"] == "inconsistent_need",
    )

    saved = os.environ.pop("TYPESAFE_API_KEY", None)
    out = r.route("merge these csv exports", skills, lambda: r.http_transport(1.0))
    check(
        "without an API key the router is UNAVAILABLE",
        out["reason"] == "missing_api_key",
    )
    if saved is not None:
        os.environ["TYPESAFE_API_KEY"] = saved

    # --- command line ---
    os.environ["CLAUDE_CONFIG_DIR"] = str(config)
    here = os.getcwd()
    os.chdir(project)
    try:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = r.main(["route", "--intent", "ok", "--loaded", "on:beta"])
        reply = json.loads(printed.getvalue())
        check(
            "the command line prints one JSON reply",
            code == 0 and reply["outcome"] == "NO_SKILL",
        )
        check(
            "--loaded removes a skill from the catalogue",
            reply["catalog"]["eligible"] == 2,
        )
        check(
            "--roots replaces the default folders",
            [
                s.id
                for s in r.build_catalog(
                    [("", f) for f in r.skill_files(tmp / "shared")], r.SELECTORS
                )
            ]
            == ["delta"],
        )
        desc = "description: Review a change for defects before it is merged."
        skill(tmp / "rv", "code-review", f"name: code-review\n{desc}")
        skill(tmp / "rv", "ponytail-review", f"name: ponytail-review\n{desc}")
        review = [
            ("dev-suite:", tmp / "rv/code-review/SKILL.md"),
            ("ponytail:", tmp / "rv/ponytail-review/SKILL.md"),
        ]
        check(
            "duplicate review skills are left out when dev-suite:code-review is present",
            [s.id for s in r.build_catalog(review, r.SELECTORS)]
            == ["dev-suite:code-review"],
        )
        check(
            "they stay when dev-suite:code-review is absent or excluded",
            [s.id for s in r.build_catalog(review[1:], r.SELECTORS)]
            == ["ponytail:ponytail-review"]
            and [s.id for s in r.build_catalog(review, frozenset({r.KEEP_REVIEW}))]
            == ["ponytail:ponytail-review"],
        )
        import calibrate as c

        rec = {
            "outcome": "REVIEW",
            "shortlist": {"c0": "alpha"},
            "answers": {
                "route": {
                    "choice": "c0",
                    "confidence": 0.9,
                    "probabilities": {"c0": 0.9, r.NO_SKILL: 0.05, r.REVIEW: 0.05},
                },
                "needs_specialist": {"noul": 0.9},
                "needs_review": {"noul": 0.1},
                "fit_c0": {"noul": 0.4},
            },
        }
        item = {"expect": "ROUTE", "accept": ["alpha"]}
        strict, loose = r.Config(fit=0.5), r.Config(fit=0.3)
        check(
            "calibration replay follows the fit threshold",
            c.replay(rec, strict) == ("REVIEW", None)
            and c.replay(rec, loose) == ("ROUTE", "alpha"),
        )
        check(
            "calibration grades a route outside the accept set as wrong",
            c.grade(item, "ROUTE", "alpha") == "correct"
            and c.grade(item, "ROUTE", "beta") == "wrong_route"
            and c.grade({"expect": "NO_SKILL", "accept": []}, "ROUTE", "alpha")
            == "needless_route",
        )
    finally:
        os.chdir(here)

    # --- the near-duplicate gate and the review kind (decide is pure) ---
    def shaped(
        top: float, twin: float, twin_fit: float = 0.9, need: float = 0.9, **extra: Any
    ) -> dict[str, Any]:
        probs = {
            "c0": top,
            "c1": twin,
            r.NO_SKILL: round(1 - top - twin, 6),
            r.REVIEW: 0.0,
        }
        return {
            "route": {
                "choice": extra.get("choice", "c0"),
                "confidence": extra.get("confidence", 0.6),
                "probabilities": probs,
            },
            "needs_specialist": {"noul": need},
            "needs_review": {"noul": extra.get("review", 0.1)},
            "fit_c0": {"noul": 0.9},
            "fit_c1": {"noul": twin_fit},
        }

    pair_skills = {k: r.Skill(k, k, "", "", "") for k in ("c0", "c1")}

    def decided(answers: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
        return r.decide(answers, ["c0", "c1"], pair_skills, r.Config())

    got = decided(shaped(0.6, 0.35))
    check(
        "two close candidates that carry the probability together are routed",
        got[:2] == ("ROUTE", "close_pair_match") and got[2]["skill"] == "c0",
    )
    check(
        "a weak second candidate does not open the gate",
        decided(shaped(0.6, 0.35, twin_fit=0.1))[:2] == ("REVIEW", "low_confidence"),
    )
    check(
        "a pair that leaves probability elsewhere does not open the gate",
        decided(shaped(0.6, 0.2))[:2] == ("REVIEW", "low_confidence"),
    )
    check(
        "the pair gate leaves the need gate in force",
        decided(shaped(0.6, 0.35, need=0.2))[:2] == ("REVIEW", "uncertain_need"),
    )
    check(
        "a clear match keeps the confident_match reason",
        decided(shaped(0.95, 0.03, confidence=0.9))[:2] == ("ROUTE", "confident_match"),
    )
    check(
        "an ambiguous goal is review_kind unclear",
        decided(shaped(0.3, 0.3, review=0.9))[2].get("review_kind") == "unclear",
    )
    check(
        "a clear goal no candidate covers is review_kind uncovered",
        decided(shaped(0.1, 0.1, choice=r.REVIEW, review=0.3))[2].get("review_kind")
        == "uncovered",
    )
    check(
        "review_kind appears only with clarification_required",
        "review_kind" not in decided(shaped(0.6, 0.2))[2],
    )

    # --- the experiment harness builds the shipped request and changes one thing ---
    import experiments as ex

    cat = [
        r.Skill(f"on:{n}", n, f"Does {n} work.", "p", "")
        for n in ["alpha", "beta", "gamma", "delta"]
    ]
    shortlisted = {"c0": "on:alpha", "c1": "on:beta", "c2": "on:gamma"}
    payload = ex.capture("skill", "do some alpha work", cat, shortlisted, r.Config())
    questions = payload["questions"] if payload else {}
    check(
        "capture returns the shipped final request on the saved shortlist",
        payload is not None
        and list(questions["route"]["criteria"])[:3] == ["c0", "c1", "c2"]
        and {"needs_specialist", "needs_review", "fit_c2"} <= set(questions)
        and "fit_c3" not in questions,
    )
    check(
        "a local answer sends nothing to capture",
        ex.capture("skill", "", cat, shortlisted, r.Config()) is None,
    )
    if payload is not None:
        control = ex.vary("control", "skill", payload)
        need = ex.vary("need", "skill", payload)
        split = ex.vary("split", "skill", payload)
        check("the control arm is the request unchanged", control == payload)
        check(
            "the need arm changes only the need question",
            need["questions"]["needs_specialist"]["instructions"]
            == ex.NEED_REWORDED["skill"]
            and {k: v for k, v in need["questions"].items() if k != "needs_specialist"}
            == {
                k: v for k, v in payload["questions"].items() if k != "needs_specialist"
            },
        )
        check(
            "the split arm swaps the review choice for two",
            r.REVIEW not in split["questions"]["route"]["criteria"]
            and {ex.UNCLEAR, ex.UNCOVERED}
            <= set(split["questions"]["route"]["criteria"])
            and payload["questions"]["route"]["criteria"][r.REVIEW] != "",
        )
    folded = ex.merge_split(
        {
            "route": {
                "choice": ex.UNCLEAR,
                "probabilities": {"c0": 0.5, ex.UNCLEAR: 0.3, ex.UNCOVERED: 0.2},
            }
        }
    )["route"]
    check(
        "merge_split folds the two choices back into review",
        folded["choice"] == r.REVIEW
        and abs(folded["probabilities"][r.REVIEW] - 0.5) < 1e-9,
    )

    # --- the intent filter: shapes that were once let through, and wording that must not trip it ---
    hunter = "hunter" + "2hunter2"  # built here so scanners stay quiet
    for text in (
        f"my pass{'word'} is {hunter}",
        f"the api{'_key'} is {hunter}",
        "Bearer " + "abcdefghijklmnopqrstuvwxyz",
    ):
        check(
            f"sent text that holds a secret is refused: {text[:18]}...",
            bool(r.SECRET_RE.search(text)),
        )
    for text in (
        "fix the bug where the token is undefined after login",
        "the password is required on the sign-up form",
        "explain bearer tokens in general",
    ):
        check(
            f"plain wording is not refused: {text[:34]}...",
            not r.SECRET_RE.search(text),
        )
    check("the agent router is not a rankable skill", "jev-agent-router" in r.SELECTORS)

    # --- a misspelt --exclude is reported, not ignored ---
    folder = tmp / "excl"
    skill_dir = folder / "alpha"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: alpha\ndescription: Does alpha.\n---\nBody.\n"
    )
    listed = subprocess.run(
        [
            sys.executable,
            str(HERE / "route.py"),
            "catalog",
            "--roots",
            str(folder),
            "--exclude",
            "alpha",
            "alhpa",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    report = json.loads(listed.stdout)
    check(
        "--exclude names that match nothing are listed",
        report["exclude_not_found"] == ["alhpa"] and report["eligible"] == 0,
    )
    check(
        "known_names holds both the name and the id",
        r.known_names([("p:", skill_dir / "SKILL.md")]) == {"alpha", "p:alpha"},
    )

    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
