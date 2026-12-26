#!/usr/bin/env python3
"""Self-check for daily-research-journal: unit checks, then the whole pipeline on a scratch vault.

Usage: drj_selftest.py

NetNewsWire is replaced by tests/fake_nnw_server.py. The vault engine is the stub in
tests/stub_engine unless DRJ_TEST_ENGINE names a real claude-obsidian checkout, in which case
the same pipeline runs against the real engine and its workflow gates.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SKILL = HERE.parent
sys.path.insert(0, str(HERE))

import drj as helper
import drj_nnw as nnw
import drj_topics as tp
import drj_vault as vt

PASSED, FAILED = 0, 0
ENGINE = os.environ.get("DRJ_TEST_ENGINE") or str(SKILL / "tests" / "stub_engine")
REAL = bool(os.environ.get("DRJ_TEST_ENGINE"))
FIXTURE = json.loads(
    (SKILL / "tests" / "fixtures" / "nnw.json").read_text(encoding="utf-8")
)
MAC = "https://pubs.acs.org/action/showFeed?type=axatoc&feed=rss&jc=mamobx"
M1 = "doi:10.1021/acs.macromol.6c00001"


def check(name: str, ok: bool, detail: object = "") -> None:
    global PASSED, FAILED
    PASSED, FAILED = PASSED + bool(ok), FAILED + (not ok)
    if not ok:
        print(f"FAIL  {name}  {detail}")


def note(
    title: str, page_type: str, evidence: str | None = "abstract", body: str = "Body."
) -> str:
    extra = f"evidence_level: {evidence}\n" if evidence else ""
    return f'---\ntype: {page_type}\ntitle: "{title}"\nstatus: seed\ncreated: 2026-12-14\nupdated: 2026-12-14\ntags: []\n{extra}---\n\n# {title}\n\n{body}\n'


def unit() -> None:
    topics = tp.load_topics(SKILL / "references" / "topics.tsv")
    check(
        "40 topics load",
        len(topics) == 40 and len({t.id for t in topics}) == 40,
        len(topics),
    )
    silent = [
        t.id
        for t in topics
        if t.id not in tp.match(topics, t.canonical.split(" / ")[0])
    ]
    check("every topic matches its own name", not silent, silent)

    def m(text: str) -> dict[str, str]:
        return tp.match(topics, text)

    check(
        "GLE is not found inside 'single' or 'angle', in any case",
        "K21" not in m("A single-angle study of triangles")
        and "K21" not in m("A SINGLE-ANGLE STUDY OF TRIANGLES"),
    )
    check(
        "GLE alone is a weak match",
        m("GLE simulations of a tracer").get("K21") == "weak",
    )
    check(
        "en dash and hyphen match alike",
        m("Mori–Zwanzig projection").get("K23")
        == m("Mori-Zwanzig projection").get("K23")
        == "strong",
    )
    check(
        "C₂ and C2 match alike", "K28" in m("the C₂ map") and "K28" in m("the C2 map")
    )
    check(
        "ageing matches aging", m("physical ageing of glasses").get("K14") == "strong"
    )
    check("XPCS is a strong match", m("XPCS of gels").get("K17") == "strong")
    check(
        "an acronym keeps its case: Laos is not LAOS",
        "K33" not in m("Rice yields in Laos"),
    )
    check(
        "inference topics are weak on their own",
        m("Bayesian inference of exoplanet atmospheres").get("K36") == "weak",
    )
    check(
        "a multiline title matches after whitespace folding",
        m("dynamic\n  heterogeneity").get("K12") == "strong",
    )
    check(
        "singular and plural match alike",
        m("a vitrimer").get("K08") == m("vitrimers").get("K08") == "strong"
        and "K06" in m("polymer network")
        and "K06" in m("polymer networks"),
    )
    check(
        "a stem does not match inside a longer word",
        "K06" not in m("polymer networking events"),
    )
    check(
        "tier A weak match is 'uncertain', tier C none",
        tp.classify({"K24": "weak"}, {}, "A", False) == "uncertain"
        and tp.classify({"K24": "weak"}, {}, "C", False) is None,
    )
    pair = tp.score(topics, {"K02": "strong", "K06": "strong"}, {}, "B")
    check("concept with material scores a pairing bonus", pair == 8.0, pair)
    pool = {
        "strong": [f"s{i}" for i in range(5)],
        "uncertain": ["u0"],
        "search": [],
        "explore": [f"e{i}" for i in range(30)],
    }
    picked = tp.allocate(
        pool, 20, {"strong": 0.55, "uncertain": 0.2, "search": 0.15, "explore": 0.1}, 7
    )
    check(
        "read budget is spent and unused share flows on",
        len(picked) == 20 and picked[:6] == ["s0", "s1", "s2", "s3", "s4", "u0"],
        picked,
    )
    check(
        "the exploratory sample is reproducible from its seed",
        picked
        == tp.allocate(
            pool,
            20,
            {"strong": 0.55, "uncertain": 0.2, "search": 0.15, "explore": 0.1},
            7,
        ),
    )

    recs = {r["id"]: nnw.normalize(r, MAC) for r in FIXTURE["articles"][MAC]}
    check(
        "ASAP and Current Issue share one identity",
        recs["acs-issue-6c00001"]["key"]
        == M1
        == recs["https://pubs.acs.org/doi/10.1021/acs.macromol.6c00001"]["key"],
    )
    check(
        "a record cut by a line break is malformed",
        recs["m2"]["malformed"] and "missing-url" in recs["m2"]["problems"],
    )
    check(
        "a record shifted by a pipe is malformed and gets no URL",
        recs["m3"]["malformed"]
        and recs["m3"]["url"] == ""
        and "Yielding" in recs["m3"]["match_title"],
    )
    check(
        "an empty date is unknown, not malformed",
        recs["m7"]["published"] is None and not recs["m7"]["malformed"],
    )
    prl = nnw.normalize(
        FIXTURE["articles"]["https://feeds.aps.org/rss/recent/prl.xml"][0]
    )
    check(
        "'missing value' as a date is unknown",
        prl["published"] is None
        and prl["date_raw"] == ""
        and prl["doi"] == "10.1103/physrevlett.137.248001",
    )
    check(
        "a date with a narrow no-break space parses",
        nnw.parse_date("Saturday, December 12, 2026 at 9:00:00 AM") == "2026-12-12",
    )
    check(
        "an unknown date layout stays unknown",
        nnw.parse_date("12.12.2026 09:00") is None,
    )
    pol = nnw.normalize(
        FIXTURE["articles"][
            "https://rss.sciencedirect.com/publication/science/00323861"
        ][0]
    )
    check(
        "Elsevier PII is the identity when there is no DOI",
        pol["key"] == "pii:S0032386126001234",
    )
    arx = nnw.normalize(
        FIXTURE["articles"]["https://rss.arxiv.org/rss/cond-mat.soft"][0]
    )
    check(
        "arXiv base id and version are kept apart",
        arx["key"] == "arxiv:2612.01234" and arx["arxiv_version"] == "v1",
    )
    check(
        "only tracking parameters are removed",
        nnw.canonical_url("https://x.org/a?af=R&id=7&utm_source=rss#frag")
        == "https://x.org/a?id=7",
    )
    check(
        "locator: DOI, then plain https URL, else manual",
        [
            nnw.locator(M1, ""),
            nnw.locator("url:https://x.org/a", "https://x.org/a"),
            nnw.locator("url:http://x.org/a?id=7", "http://x.org/a?id=7"),
        ]
        == [
            ("url", "https://doi.org/10.1021/acs.macromol.6c00001"),
            ("url", "https://x.org/a"),
            ("manual", "url:http://x.org/a?id=7"),
        ],
    )
    check(
        "bibliographic lines are metadata only (E0)",
        nnw.evidence_level(pol["summary"], pol["title"]) == "E0",
    )
    check(
        "an abstract is E1",
        nnw.evidence_level(
            recs["https://pubs.acs.org/doi/10.1021/acs.macromol.6c00001"]["summary"],
            "x",
        )
        == "E1",
    )
    check(
        "script text is dropped from HTML",
        "track" not in nnw.html_text("<p>a</p><script>track()</script><p>b</p>"),
    )
    feeds = nnw.parse_feeds(json.dumps(FIXTURE["feeds"]))
    check(
        "a feed name with a pipe is a malformed feed",
        [f["name"] for f in feeds if f["malformed"]] == ["Soft Matter "]
        and len(feeds) == 9,
    )

    check(
        "a good source note passes",
        vt.check_note(note("T", "source"), "source", "E1") == [],
    )
    check(
        "invalid page type is refused",
        any("type" in p for p in vt.check_note(note("T", "paper"), "source", "E1")),
    )
    check(
        "missing required property is refused",
        any(
            "lacks tags" in p
            for p in vt.check_note(
                note("T", "source").replace("tags: []\n", ""), "source", "E1"
            )
        ),
    )
    check(
        "unknown status is refused",
        any(
            "status" in p
            for p in vt.check_note(
                note("T", "source").replace("seed", "draft"), "source", "E1"
            )
        ),
    )
    check(
        "no paper note from metadata only",
        bool(vt.check_note(note("T", "source"), "source", "E0"))
        and bool(vt.check_note(note("T", "source", "metadata"), "source", "E1")),
    )
    check(
        "full-text claim needs named external evidence",
        bool(vt.check_note(note("T", "source", "full"), "source", "E1"))
        and vt.check_note(note("T", "source", "full"), "source", "E1", True) == [],
    )
    check(
        "a leftover template date is refused",
        bool(
            vt.check_note(
                note("T", "session", None).replace(
                    "2026-12-14\nupdated", "YYYY-MM-DD\nupdated"
                ),
                "session",
            )
        ),
    )
    index = (
        "# Index\n\n## Sources\n\n- No sources indexed yet.\n\n## Concepts\n\n- none\n"
    )
    out = vt._insert_links(index, "Sources", ["wiki/sources/A"])
    check(
        "catalog link goes under its heading",
        "## Sources\n\n- [[wiki/sources/A]]\n\n## Concepts" in out
        and "No sources" not in out,
        out,
    )
    check(
        "catalog link is not added twice",
        vt._insert_links(out, "Sources", ["wiki/sources/A"]) == out,
    )
    check(
        "a missing catalog section is created",
        vt._insert_links(index, "Sessions", ["wiki/sessions/D"]).endswith(
            "## Sessions\n\n- [[wiki/sessions/D]]\n"
        ),
    )
    log = "# Log\n\n## [2026-12-01] save | old\n\n- x\n"
    check(
        "log entry goes above older entries",
        vt._log_entry(log, "## [2026-12-14] ingest | new\n").index("ingest | new")
        < vt._log_entry(log, "## [2026-12-14] ingest | new\n").index("save | old"),
    )
    hot = vt._hot(vt._hot("# Hot\n\n## Mine\n\nkeep\n", "first"), "second")
    check(
        "hot cache keeps other sections and one journal section",
        "keep" in hot
        and "second" in hot
        and "first" not in hot
        and hot.count("## Research journal") == 1,
        hot,
    )
    check(
        "page name drops characters Obsidian refuses",
        vt.page_name('A/B: "C" [D] #1 | E?', "k") == "A B C D 1 E"
        and vt.page_name("", "doi:10.1/x") == "doi_10.1_x",
    )


def make_vault(vault: Path) -> None:
    vault.parent.mkdir(parents=True)
    if REAL:
        cli = [
            sys.executable,
            str(Path(ENGINE) / "scripts" / "claude-obsidian.py"),
            "init",
            str(vault),
        ]
        plan = json.loads(
            subprocess.run(cli, capture_output=True, text=True, check=True).stdout
        )
        subprocess.run(
            [
                *cli,
                "--apply",
                "--generated-at",
                plan["generated_at"],
                "--operation-id",
                plan["operation_id"],
                "--approved-plan-sha256",
                plan["approved_plan_sha256"],
            ],
            capture_output=True,
            check=True,
        )
        return
    for d in (".obsidian", ".raw", "wiki/meta/ledgers"):
        (vault / d).mkdir(parents=True)
    (vault / ".claude-obsidian.json").write_text("{}\n")
    (vault / "wiki/index.md").write_text(
        "# Wiki Index\n\n## Sources\n\n- No sources indexed yet.\n"
    )
    (vault / "wiki/log.md").write_text("# Wiki Log\n")
    (vault / "wiki/hot.md").write_text("# Recent Context\n")
    (vault / vt.SOURCE_LEDGER).write_text(
        '{"schema": "claude-obsidian.source-ledger.v1", "sources": {}}\n'
    )
    (vault / vt.CLAIM_LEDGER).write_text(
        '{"schema": "claude-obsidian.claim-ledger.v1", "claims": {}}\n'
    )


def pipeline(tmp: Path) -> None:
    vault = (
        tmp / "Mobile Documents" / "iCloud~md~obsidian" / "My Vault"
    )  # a space and a tilde, as on iCloud
    fixture = tmp / "nnw.json"
    shutil.copy(SKILL / "tests" / "fixtures" / "nnw.json", fixture)
    env = {
        **os.environ,
        "DRJ_CONFIG_DIR": str(tmp / "config"),
        "DRJ_STATE_DIR": str(tmp / "state"),
        "DRJ_NOW": "2026-12-14T09:00:00-06:00",
    }

    def drj(*args: str, clock: str | None = None) -> tuple[int, str]:
        p = subprocess.run(
            [sys.executable, str(HERE / "drj.py"), *args],
            capture_output=True,
            text=True,
            check=False,
            env={**env, "DRJ_NOW": clock} if clock else env,
        )
        return p.returncode, p.stdout + p.stderr

    def state() -> dict[str, Any]:
        return dict(
            json.loads((tmp / "state" / "state.json").read_text(encoding="utf-8"))
        )

    def run() -> dict[str, Any]:
        return dict(
            json.loads(
                (
                    tmp / "state" / "runs" / state()["current_run"] / "run.json"
                ).read_text(encoding="utf-8")
            )
        )

    check("no configuration is a refusal", drj("fetch")[0] == 1)
    drj("config", "init")
    drj("config", "set", "engine_root", ENGINE)
    drj("config", "set", "timezone", "America/Chicago")
    drj(
        "config",
        "set",
        "nnw_command",
        json.dumps(
            [sys.executable, str(SKILL / "tests" / "fake_nnw_server.py"), str(fixture)]
        ),
    )
    check("an unknown setting is refused", drj("config", "set", "nope", "1")[0] == 1)

    bare = tmp / "bare"
    for d in (".obsidian", "wiki", ".raw"):
        (bare / d).mkdir(parents=True)
    drj("config", "set", "vault", str(bare))
    rc, out = drj("fetch")
    check(
        "an unadopted vault stops the run before anything is retrieved",
        rc == 1
        and "not adopted" in out
        and out.count("\n  - ") == 1
        and not (tmp / "state" / "runs").exists(),
        out,
    )
    check(
        "a write is never attempted on it",
        sorted(p.name for p in bare.rglob("*")) == [".obsidian", ".raw", "wiki"],
    )

    make_vault(vault)
    drj("config", "set", "vault", str(vault))
    rc, out = drj("fetch")
    check(
        "an empty allowlist scans nothing",
        rc == 1 and "no approved journal feeds" in out,
        out,
    )
    rc, out = drj("feeds", "discover")
    check(
        "discovery lists subscriptions and flags the malformed one",
        rc == 0 and "9 subscriptions, 1 malformed" in out,
        out,
    )
    check(
        "a malformed feed cannot be approved", drj("feeds", "set", "A", " RSC")[0] == 1
    )
    urls = {
        f["name"]: f["url"]
        for a in FIXTURE["feeds"]
        for g in [a["feeds"], *[x["feeds"] for x in a["folders"]]]
        for f in g
    }
    drj(
        "feeds",
        "set",
        "A",
        urls["Macromolecules"],
        urls["Polymer"],
        urls["arXiv cond-mat.soft"],
    )
    drj(
        "feeds",
        "set",
        "B",
        urls["Physical Review Letters"],
        urls["Old Journal"],
        urls["Broken Feed"],
    )
    drj("feeds", "set", "C", urls["Nature"], urls["Big Feed"])
    drj("config", "set", "mark_read", "true")
    rc, out = drj("doctor", "--nnw")
    check("doctor passes when everything is set", rc == 0 and "FAIL" not in out, out)

    # A small read budget, in its own configuration and state: over-budget articles are not listed.
    shutil.copytree(tmp / "config", tmp / "config-small")
    small = {
        **env,
        "DRJ_CONFIG_DIR": str(tmp / "config-small"),
        "DRJ_STATE_DIR": str(tmp / "state-small"),
    }
    outs = [
        subprocess.run(
            [sys.executable, str(HERE / "drj.py"), *a],
            capture_output=True,
            text=True,
            check=False,
            env=small,
        )
        for a in (
            ["config", "set", "max_article_reads_per_run", "3"],
            ["fetch"],
            ["screen"],
            ["read"],
        )
    ]
    out = outs[-1].stdout
    rows = sum(out.count(f"\n{r}\t") for r in ("note", "queue", "unread", "dropped"))
    check(
        "with a small budget, only the picked articles get a row and the rest are counted",
        all(o.returncode == 0 for o in outs)
        and "to read: 3 of budget 3" in outs[2].stdout
        and 0 < rows <= 3
        and out.count("\ndeferred\tnot read") > 0
        and f"{out.count(chr(10) + 'deferred' + chr(9) + 'not read')} over budget"
        in out
        and f"deferred to a later run: {out.count(chr(10) + 'deferred' + chr(9) + 'not read')}"
        in outs[2].stdout,
        outs[2].stdout[-300:] + out[-700:],
    )

    rc, out = drj("fetch")
    check(
        "fetch retrieves each due feed on its own",
        rc == 0 and "8 of 8 approved feeds were due" in out,
        out,
    )
    rc, out = drj("screen")
    check("screen runs", rc == 0, out)
    cov = {c["feed"]: c["status"] for c in run()["coverage"]}
    want = {
        "Macromolecules": "MALFORMED",
        "Polymer": "OBSERVED",
        "Physical Review Letters": "UNKNOWN",
        "arXiv cond-mat.soft": "OBSERVED",
        "Nature": "OBSERVED",
        "Old Journal": "STALE_SUSPECTED",
        "Big Feed": "SATURATED",
        "Broken Feed": "FAILED",
    }
    check("coverage status per feed", cov == want, cov)
    counts = run()["counts"]
    check(
        "duplicate, window and allowlist counts",
        (counts["duplicate"], counts["older_than_window"], counts["outside_allowlist"])
        == (1, 2, 1),
        counts,
    )
    items = state()["items"]
    check(
        "ASAP and Current Issue are one candidate with both ids",
        len(items[M1]["nnw_ids"]) == 2,
    )
    check(
        "the old article is outside the first-scan window",
        "doi:10.1021/acs.macromol.6c00006" not in items,
    )
    check(
        "a generic match in a broad journal is not a candidate",
        not any("exoplanet" in i["title"] for i in items.values()),
    )
    check(
        "a search-only hit from an approved feed is a 'search' candidate",
        items["doi:10.1038/s41586-026-00001-1"]["cls"] == "search",
    )
    check(
        "a failed feed keeps no success date",
        state()["feeds"][urls["Broken Feed"]]["last_success"] is None,
    )
    check(
        "the saturated feed added no candidates",
        not any(i["feed"] == "Big Feed" for i in items.values()),
    )

    rc, out = drj("read")
    check("read runs", rc == 0, out)
    check(
        "read lists the budget and every picked article that got no row",
        "read budget 60:" in out
        and out.count("\nunread\tE0") == 1
        and "role\tevidence" in out
        and "0 over budget" in out
        and "\turl: https://" in out,
        out[-600:],
    )
    items = state()["items"]
    m2, m3 = (
        items.get("doi:10.1021/acs.macromol.6c00002", {}),
        items.get("doi:10.1021/acs.macromol.6c00003", {}),
    )
    check(
        "the cut record is recovered through read_article",
        m2.get("title")
        == "Dynamic Heterogeneity in Soft Glassy Nanocomposites Probed by XPCS"
        and m2.get("recovered") is True,
        m2.get("title"),
    )
    check(
        "the shifted record is recovered and re-keyed by DOI",
        m3.get("title", "").endswith("| Yielding and Flow")
        and m3.get("published") == "2026-12-13",
        m3.get("title"),
    )
    check(
        "no title-hash identity is left behind",
        not any(k.startswith("title:") for k in items),
    )
    m4 = items["doi:10.1021/acs.macromol.6c00004"]
    check(
        "an exploratory read with no topic is dismissed",
        m4["status"] == "dismissed" and m4["dismissed"] == "explore-no-match",
    )
    check(
        "Elsevier metadata-only stays E0",
        items["pii:S0032386126001234"]["evidence"] == "E0",
    )
    r1 = items["doi:10.1103/physrevlett.137.248001"]
    check(
        "a failed read leaves the candidate pending with its error",
        r1["status"] == "pending"
        and r1["evidence"] is None
        and "not found" in r1["read_error"].lower(),
    )
    check(
        "abstract-only terms are found after reading",
        "K24" in items["doi:10.1021/acs.macromol.6c00005"]["topics_body"],
    )
    check(
        "the shortlist marks metadata-only as queue",
        "queue\tE0" in out and "note\tE1" in out,
        out,
    )

    drafts = tmp / "state" / "runs" / state()["current_run"] / "drafts"
    a1 = "arxiv:2612.01234"
    (drafts / "m1.md").write_text(note(items[M1]["title"], "source"))
    (drafts / "a1.md").write_text(note(items[a1]["title"], "source"))
    (drafts / "p1.md").write_text(
        note("Physical aging of polymer nanocomposites", "source")
    )
    links = "".join(f"- [[{items[k]['page'][:-3]}|paper]]\n" for k in (M1, a1))
    (drafts / "digest.md").write_text(
        note("Daily Research Journal 2026-12-14", "session", None, links)
    )
    (drafts / "bad-digest.md").write_text(
        note("Daily Research Journal 2026-12-14", "session", None, "- [[Bare Link]]\n")
    )
    plan = drafts / "plan.json"
    before = sorted(
        str(p.relative_to(vault))
        for p in vault.rglob("*")
        if p.is_file() and ".vault-meta" not in p.parts
    )

    plan.write_text(
        json.dumps(
            {
                "digest": "digest.md",
                "papers": [{"key": "pii:S0032386126001234", "note": "p1.md"}],
            }
        )
    )
    rc, out = drj("plan", str(plan))
    check(
        "a paper note from metadata only is refused",
        rc == 1 and "only metadata was retrieved" in out,
        out,
    )
    plan.write_text(
        json.dumps(
            {"digest": "bad-digest.md", "papers": [{"key": M1, "note": "m1.md"}]}
        )
    )
    rc, out = drj("plan", str(plan))
    check(
        "a digest link without the wiki/ path is refused",
        rc == 1 and "does not link" in out,
        out,
    )
    plan.write_text(
        json.dumps(
            {
                "digest": "digest.md",
                "papers": [{"key": M1, "note": "m1.md"}, {"key": a1, "note": "a1.md"}],
            }
        )
    )
    rc, out = drj("plan", str(plan))
    check(
        "plan builds a bundle the engine accepts", rc == 0 and "approval: " in out, out
    )
    approval = out.rsplit("approval: ", 1)[-1].strip()
    after = sorted(
        str(p.relative_to(vault))
        for p in vault.rglob("*")
        if p.is_file() and ".vault-meta" not in p.parts
    )
    check("plan writes nothing into the vault", before == after)
    check(
        "apply needs the inspected approval value",
        drj("apply", "--approved", "0" * 64)[0] == 1,
    )

    hot = vault / "wiki/hot.md"
    original = hot.read_text()
    hot.write_text(original + "\nedited on another device\n")
    rc, out = drj("apply", "--approved", approval)
    check(
        "a vault that changed after the plan is not written",
        rc == 1
        and "vault changed" in out
        and state()["items"][M1]["status"] == "pending",
        out,
    )
    hot.write_text(original)
    rc, out = drj("apply", "--approved", approval)
    check(
        "apply writes, reads back and records",
        rc == 0 and "applied and read back" in out,
        out,
    )
    items = state()["items"]
    check(
        "both papers are committed",
        items[M1]["status"] == items[a1]["status"] == "committed",
    )
    ledger = json.loads((vault / vt.SOURCE_LEDGER).read_text())["sources"]
    check(
        "the source ledger holds one record per paper",
        len(ledger) == 2
        and {s["origin"]["locator"] for s in ledger.values()}
        == {
            "https://doi.org/10.1021/acs.macromol.6c00001",
            "https://arxiv.org/abs/2612.01234",
        },
        list(ledger),
    )
    check(
        "paper notes, digest and raw captures exist",
        (vault / items[M1]["page"]).is_file()
        and (vault / "wiki/sessions/2026-12-14 Research Digest.md").is_file()
        and len(list((vault / ".raw/research-journal/2026-12-14").glob("*.md"))) == 2,
    )
    index = (vault / "wiki/index.md").read_text()
    check(
        "the catalog links every new page with its path",
        all(f"[[{items[k]['page'][:-3]}]]" in index for k in (M1, a1))
        and "[[wiki/sessions/2026-12-14 Research Digest]]" in index,
    )
    check(
        "the log has an ingest entry",
        "## [2026-12-14] ingest | Daily research journal"
        in (vault / "wiki/log.md").read_text(),
    )
    check(
        "nothing outside wiki/ and .raw/ was written",
        not [
            p
            for p in vault.iterdir()
            if p.name
            not in (
                ".obsidian",
                ".raw",
                "wiki",
                ".claude-obsidian.json",
                ".vault-meta",
                ".gitignore",
                "inbox",
            )
        ],
    )
    log = Path(f"{fixture}.marked")
    drj("config", "set", "mark_read", "false")
    rc, out = drj("mark-read")
    check(
        "marking is off until the user turns it on",
        rc == 1 and "marking is off" in out and not log.exists(),
        out,
    )
    drj("config", "set", "mark_read", "true")
    data = json.loads(fixture.read_text())
    fixture.write_text(json.dumps({**data, "upstream": True}))
    rc, out = drj("mark-read")
    check(
        "a server that cannot limit marking to one feed is never asked to mark",
        rc == 1 and "cannot limit marking" in out and not log.exists(),
        out,
    )
    out = drj("doctor", "--nnw")[1]
    check(
        "doctor names what the upstream server lacks", "lacks the feed filters" in out
    )
    fixture.write_text(json.dumps(data))
    rc, out = drj("mark-read")
    calls = [json.loads(x) for x in log.read_text().splitlines()] if rc == 0 else []
    old = {
        "m6",
        "o1",
    }  # published in November and March: outside the first scan's window
    waiting = {
        n
        for i in state()["items"].values()
        if i["status"] == "pending"
        for n in i["nnw_ids"]
    }
    expected = {
        (u, r["id"])
        for u, rs in FIXTURE["articles"].items()
        for r in rs
        if r.get("id") and r["read"] is False and r["id"] not in waiting | old
    }
    sent = {(c["feedUrl"], n) for c in calls for n in c["articleIds"]}
    check(
        "mark-read marks screened articles in their own feed, not the queue or too-old ones",
        rc == 0 and sent == expected and bool(sent) and bool(waiting) and bool(old),
        out or (sent ^ expected),
    )
    log.unlink(missing_ok=True)
    rc, out = drj("mark-read", "--undo")
    calls = [json.loads(x) for x in log.read_text().splitlines()] if rc == 0 else []
    check(
        "undo marks exactly those unread again",
        {(c["feedUrl"], n) for c in calls for n in c["articleIds"]} == expected
        and {c["action"] for c in calls} == {"unread"}
        and "marked_read" not in run(),
        out,
    )
    check(
        "an applied plan cannot be applied twice",
        drj("apply", "--approved", approval)[0] == 1,
    )
    rc, out = drj("plan", str(plan))
    check(
        "a committed paper cannot be planned again",
        rc == 1 and "not a pending candidate" in out,
        out,
    )

    st = state()
    st["items"][M1]["status"] = (
        "pending"  # as if the run died between the vault write and the state write
    )
    (tmp / "state" / "state.json").write_text(json.dumps(st))
    data = json.loads(fixture.read_text())
    data["articles"]["https://rss.arxiv.org/rss/cond-mat.soft"].append(
        {
            **data["articles"]["https://rss.arxiv.org/rss/cond-mat.soft"][0],
            "id": "oai:arXiv.org:2612.01234v2",
            "url": "https://arxiv.org/abs/2612.01234v2",
        }
    )
    fixture.write_text(json.dumps(data))
    rc, out = drj("fetch", clock="2026-12-15T09:00:00-06:00")
    check(
        "the next day only tier A and the failed feed are due",
        rc == 0 and "4 of 8 approved feeds were due" in out,
        out,
    )
    rc, out = drj("screen", clock="2026-12-15T09:00:00-06:00")
    r = run()
    check(
        "a repeated scan finds nothing new",
        rc == 0 and r["counts"]["new"] == 0,
        r["counts"],
    )
    check(
        "an interrupted state update is reconciled from the ledger",
        r["reconciled"] == 1 and state()["items"][M1]["status"] == "committed",
    )
    check(
        "arXiv v2 is a new version of the same work, not a new paper",
        r["counts"]["new_versions"] == 1
        and state()["items"][a1]["versions"] == ["v1", "v2"],
    )

    drafts = tmp / "state" / "runs" / state()["current_run"] / "drafts"
    (drafts / "digest.md").write_text(
        note(
            "Daily Research Journal 2026-12-15",
            "session",
            None,
            "Nothing new to file.\n",
        )
    )
    (drafts / "plan.json").write_text(json.dumps({"digest": "digest.md", "papers": []}))
    rc, out = drj("plan", str(drafts / "plan.json"), clock="2026-12-15T09:10:00-06:00")
    check(
        "a digest with no new paper is planned as a save",
        rc == 0 and "(save)" in out,
        out,
    )
    rc, out = drj(
        "apply",
        "--approved",
        out.rsplit("approval: ", 1)[-1].strip(),
        clock="2026-12-15T09:11:00-06:00",
    )
    check(
        "the digest-only day applies",
        rc == 0 and (vault / "wiki/sessions/2026-12-15 Research Digest.md").is_file(),
        out,
    )
    rc, out = drj("dismiss", "pii:S0032386126001234", "--reason", "outside scope")
    check(
        "dismiss takes a candidate out of the queue",
        rc == 0 and state()["items"]["pii:S0032386126001234"]["status"] == "dismissed",
    )
    rc, out = drj("status")
    check(
        "status reports coverage and the queue",
        rc == 0 and "FAILED" in out and "pending" in out,
        out,
    )


FEED = "https://x.org/feed.xml"


def record(rid: str, title: str, url: str, **extra: str) -> dict[str, str]:
    return {"id": rid, "title": title, "url": url, "feed": "F", **extra}


class Scratch:
    """One approved feed on a scratch vault, driven through saved tool results."""

    def __init__(self, tmp: Path, **settings: Any) -> None:
        self.tmp, self.n = tmp, 0
        self.vault = tmp / "v" / "vault"
        make_vault(self.vault)
        self.env = {
            **os.environ,
            "DRJ_CONFIG_DIR": str(tmp / "config"),
            "DRJ_STATE_DIR": str(tmp / "state"),
            "DRJ_NOW": "2026-12-14T09:00:00-06:00",
        }
        (tmp / "config").mkdir()
        (tmp / "config" / "config.json").write_text(
            json.dumps(
                {
                    "vault": str(self.vault),
                    "engine_root": ENGINE,
                    "timezone": "America/Chicago",
                    "feeds": [{"name": "F", "url": FEED, "tier": "A", "enabled": True}],
                    **settings,
                }
            )
        )

    def drj(self, *args: str, **env: str) -> tuple[int, str]:
        p = subprocess.run(
            [sys.executable, str(HERE / "drj.py"), *args],
            capture_output=True,
            text=True,
            check=False,
            env={**self.env, **env},
        )
        return p.returncode, p.stdout + p.stderr

    def configure(self, **settings: Any) -> None:
        path = self.tmp / "config" / "config.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), **settings}))

    def approve(self, *urls: str) -> None:
        self.configure(
            feeds=[{"name": u, "url": u, "tier": "A", "enabled": True} for u in urls]
        )

    def serve(self, read: dict[str, Any], **extra: Any) -> list[str]:
        """Point the helper at the stand-in server; returns its command."""
        path = self.tmp / "server.json"
        path.write_text(json.dumps({"feeds": [], "read": read, **extra}))
        fake = str(SKILL / "tests" / "fake_nnw_server.py")
        self.configure(nnw_command=[sys.executable, fake, str(path)])
        return [sys.executable, fake, str(path)]

    def sent(self) -> list[list[str]]:
        """The article ids of every mark_articles call so far."""
        log = self.tmp / "server.json.marked"
        lines = log.read_text().splitlines() if log.exists() else []
        return [json.loads(x)["articleIds"] for x in lines]

    def saved(self, files: list[dict[str, Any]]) -> str:
        self.n += 1
        folder = self.tmp / f"saved{self.n}"
        folder.mkdir()
        for i, data in enumerate(files):
            (folder / f"{i}.json").write_text(json.dumps(data))
        return str(folder)

    def scan(self, *records: dict[str, str]) -> str:
        data = {"feed_url": FEED, "records": list(records)}
        out = self.drj("fetch", "--from-dir", self.saved([data]))[1]
        return out + self.drj("screen")[1]

    def read(self, **texts: str) -> str:
        files = [{"id": k, "article": {"text": v}} for k, v in texts.items()]
        return self.drj("read", "--from-dir", self.saved(files))[1]

    def items(self) -> dict[str, Any]:
        path = self.tmp / "state" / "state.json"
        return dict(json.loads(path.read_text(encoding="utf-8"))["items"])

    def ledger(self, locator: str) -> None:
        path = self.vault / vt.SOURCE_LEDGER
        data = json.loads(path.read_text(encoding="utf-8"))
        data["sources"]["src-other-tool"] = {
            "origin": {"kind": "url", "locator": locator},
            "content_kind": "document",
            "title": "Filed by another tool",
            "authority": "primary",
            "content_sha256": None,
            "ingested_at": "2026-12-01",
            "retrieved_at": "2026-12-01",
            "refresh_due": None,
            "review_status": "unreviewed",
            "independence_key": None,
            "pages": [],
            "supersedes": None,
        }
        path.write_text(json.dumps(data))


AGING = "Directed aging in polymer networks under cyclic shear"
GELS = "Dynamic heterogeneity in colloidal gels near arrest"
PUBLISHER_DOI = "https://pubs.acs.org/doi/10.1021/acs.macromol.6c00001"


def regressions_unit() -> None:
    def doi(text: str, url: str = "https://x.org/paper") -> str | None:
        return nnw.identify("", url, text)["doi"]

    for link, want in (
        (
            "pubs.acs.org/mamobx/article/doi/10.1021/a.6c1/5499758/A-Title",
            "10.1021/a.6c1",
        ),
        ("pubs.acs.org/mamobx/article/doi/10.1021/a.6c1/5499758?af=R", "10.1021/a.6c1"),
        (
            "pubs.rsc.org/py/article/doi/10.1039/d6py1e/1395431/A-Title",
            "10.1039/d6py1e",
        ),
        ("pubs.acs.org/doi/10.1021/a.6c1", "10.1021/a.6c1"),
        ("x.org/doi/10.1000/182/12345/part", "10.1000/182/12345/part"),
        (
            "www.nature.com/articles/s44431-026-00062-5?error=x",
            "10.1038/s44431-026-00062-5",
        ),
        ("nature.com/articles/s44431-026-00062-5.pdf", "10.1038/s44431-026-00062-5"),
        ("www.nature.com/articles/d41586-026-04133-5", "10.1038/d41586-026-04133-5"),
        ("www.nature.com/articles/s44431-026-00062-5-extra", None),
        ("www.nature.com/collections/s44431-026-00062-5", None),
        ("notnature.com/articles/s44431-026-00062-5", None),
    ):
        got = nnw.identify(f"https://{link}", f"https://{link}")["doi"]
        check(
            f"the DOI ends where the link's own parts begin: {link}", got == want, got
        )
    check(
        "a DOI cited in the text is not the article's identity",
        doi("Data are at https://doi.org/10.5281/zenodo.1234567. See doi:10.1/x.")
        is None,
    )
    nature = (
        "<p>Nature, Published online: 12 December 2026; "
        '<a href="u">doi:10.1038/s41586-026-00002-2</a></p><p>Abstract.</p>'
    )
    rsc = "<div><b>DOI</b>: 10.1039/D5SM00001A, Paper</div>"
    for name, raw, want in (
        ("Nature", nature, "10.1038/s41586-026-00002-2"),
        ("RSC", rsc, "10.1039/d5sm00001a"),
    ):
        check(
            f"the publisher's own labelled DOI is read ({name}, raw and as text)",
            [doi(raw), doi(nnw.html_text(raw))] == [want, want],
            [doi(raw), doi(nnw.html_text(raw))],
        )
    cut = [nnw.normalize(record(i, "Effects of", ""), FEED)["key"] for i in "ab"]
    check("equal titles without a URL stay two items", cut[0] != cut[1], cut)
    html = nnw.html_text("<p>10<sup>3</sup> Pa and T<sub>g</sub></p><p>Next</p>")
    check(
        "exponents and subscripts survive HTML extraction",
        html == "10^(3) Pa and T_(g)\nNext",
        repr(html),
    )

    def problems(body: str) -> list[str]:
        return vt.check_note(note("T", "session", None, body), "session")

    check(
        "an empty section is refused",
        bool(problems("## Research question\n\n## Methods\n\nx")),
    )
    check(
        "a heading over a deeper heading is not empty",
        problems("## Mechanisms\n\n### Evidence\n\nx") == [],
    )
    check(
        "the user's journal reflection may stay empty",
        problems("## Journal reflection\n\n## Coverage\n\nx") == [],
    )
    check(
        "nothing the user wrote under the journal reflection is refused",
        problems("## Journal reflection\n\n### Tomorrow\n\n## Coverage\n\nx") == [],
    )
    check(
        "a template title left in place is refused",
        bool(
            vt.check_note(
                note("T", "source", body="# Paper title"), "source", "abstract"
            )
        ),
    )
    check(
        "template prose left in place is refused",
        bool(problems("Only themes with new evidence today.")),
    )

    started: list[Any] = []
    real_popen = nnw.subprocess.Popen

    def spy(*args: Any, **kwargs: Any) -> Any:
        started.append(real_popen(*args, **kwargs))
        return started[-1]

    nnw.subprocess.Popen = spy  # type: ignore[assignment,misc]
    try:
        noisy = "import time; print('not json', flush=True); time.sleep(30)"
        nnw.NnwClient([sys.executable, "-c", noisy], timeout=10)
    except nnw.NnwError:
        pass
    finally:
        nnw.subprocess.Popen = real_popen  # type: ignore[misc]
    check(
        "a failed handshake leaves no server process",
        bool(started) and started[0].poll() is not None,
    )
    for p in started:
        p.kill()


def regressions_review() -> None:
    deep = (
        "Abstract. "
        + "word " * 100
        + "\nData availability\nDOI: 10.5281/zenodo.1234567"
    )
    check(
        "a labelled DOI deep in the body is not the article's identity",
        nnw.identify("", "https://x.org/paper", deep)["doi"] is None,
    )
    engine, url = vt.Engine(ENGINE), "https://x.org/paper/42"
    sources = {
        engine.source_id("url", url): {"origin": {"kind": "url", "locator": url}}
    }
    check(
        "a paper filed under a plain URL is recognised once it has a DOI",
        vt.filed_check(engine, sources)("doi:10.1234/x", url),
    )
    check(
        "a record without an id keeps the title key it had before",
        nnw.normalize({"title": "Cut title", "feed": "F"}, FEED)["key"]
        == "title:" + hashlib.sha256(f"cut title\0{FEED}".encode()).hexdigest()[:20],
    )
    markup = "<p>10<sup>3</sup> Pa</p>"
    check(
        "an HTML summary is reduced to text like the body",
        nnw.article_text({"summary": markup, "html": markup}) == "10^(3) Pa",
        nnw.article_text({"summary": markup, "html": markup}),
    )
    check(
        "a section holding only an HTML comment is empty",
        bool(
            vt.check_note(
                note("T", "session", None, "## A\n\n<!-- TODO -->\n\n## B\n\nx"),
                "session",
            )
        ),
    )


def regressions_second_review() -> None:
    edge = "x" * 380 + "\nDOI: 10.1234/abcdefghij"
    got = nnw.identify("", "https://x.org/paper", edge)["doi"]
    check("the header limit never cuts a DOI short", got == "10.1234/abcdefghij", got)
    old = (
        "## Journal reflection\n\nThe user's own reflections and decisions. Carry this "
        "section over unchanged on a second run.\n\n## Coverage\n\nx"
    )
    check(
        "a carried-over reflection is accepted as it stands",
        vt.check_note(note("T", "session", None, old), "session") == [],
        vt.check_note(note("T", "session", None, old), "session"),
    )


def regressions_third_review() -> None:
    fenced = (
        "## Journal reflection\n\n```\n## Example\n- Feeds scheduled:\n```\n\n## C\n\nx"
    )
    check(
        "a heading inside a code block does not end the reflection",
        vt.check_note(note("T", "session", None, fenced), "session") == [],
    )
    check(
        "a section holding only a code block is not empty",
        vt.check_note(note("T", "session", None, "## A\n\n```\nx = 1\n```"), "session")
        == [],
    )


def long_dois(s: Scratch) -> None:
    """State saved when the helper took the article number and title for part of the DOI."""
    link = "https://pubs.acs.org/mamobx/article/doi/10.1021/a.6c1/5499758/Aging-In-Gels"
    good, long = "doi:10.1021/a.6c1", "doi:10.1021/a.6c1/5499758/aging-in-gels"
    s.scan(record("1", AGING, link))
    path = s.tmp / "state" / "state.json"
    state = json.loads(path.read_text())
    item = state["items"].pop(good, {})
    state["items"][long] = item | {"key": long, "doi": long[4:], "status": "dismissed"}
    state["items"]["url:x"] = item | {
        "key": "url:x",
        "doi": None,
        "possible_duplicate_of": long,
    }
    path.write_text(json.dumps(state))
    s.scan(record("1", AGING, link), record("2", AGING, link))
    items = s.items()
    check(
        "a saved DOI that was too long is corrected, and its paper is not new again",
        set(items) == {good, "url:x"}
        and (items[good]["key"], items[good]["doi"]) == (good, good[4:])
        and items[good]["status"] == "dismissed"
        and items["url:x"]["possible_duplicate_of"] == good,
        list(items),
    )


def marking(s: Scratch) -> None:
    """mark-read over several runs of one feed, against the stand-in server."""
    date = "Sunday, December 13, 2026 at 8:00:00 AM"
    ancient = "Sunday, March 1, 2026 at 8:00:00 AM"

    def rec(rid: str, title: str, when: str = date) -> dict[str, Any]:
        link = f"https://x.org/{rid}"
        return {**record(rid, title, link, datePublished=when), "read": False}

    feed = [rec("old", "Old filler", ancient), rec("dull", "Dull"), rec("q", AGING)]
    s.serve({}, mark_fails=["dull"])

    def scan(records: list[dict[str, Any]]) -> None:
        saved = s.saved([{"feed_url": FEED, "records": records}])
        s.drj("fetch", "--from-dir", saved)
        s.drj("screen")

    scan(feed)  # not marked: this one stands for a preview
    s.drj("config", "set", "mark_read", "off")
    out = s.drj("mark-read")[1]
    check("a setting of off is off", "marking is off" in out and not s.sent(), out)
    s.drj("config", "set", "mark_read", "true")
    out = s.drj("mark-read")[1]
    check(
        "a failed mark is reported with the server's count",
        "MARK_FAILED" in out and "0 of 1 article(s)" in out,
        out,
    )
    s.serve({})
    s.drj("mark-read")
    check("only the screened, settled article is marked", s.sent()[-1] == ["dull"])

    before = len(s.sent())
    scan([*feed, rec("new", "New filler")])
    s.drj("mark-read")
    check(
        "a later run marks neither too-old articles nor ones set back to unread",
        s.sent()[before:] == [["new"]],
        s.sent(),
    )
    s.drj("dismiss", next(k for k, i in s.items().items() if i["nnw_ids"] == ["q"]))
    scan(feed)
    s.drj("mark-read")
    check("an article is marked once it leaves the queue", s.sent()[-1] == ["q"])
    before = len(s.sent())
    s.drj("mark-read", "--undo")
    scan(feed)
    s.drj("mark-read")
    check("what was undone stays unread", s.sent()[before:] == [["q"]], s.sent())
    before = len(s.sent())
    scan([rec("p1", "Preview filler")])
    scan([rec("p1", "Preview filler"), rec("p2", "Next filler")])
    s.drj("mark-read")
    check(
        "articles of an earlier run that never marked are marked too",
        s.sent()[before:] == [["p1", "p2"]],
        s.sent(),
    )
    before = len(s.sent())
    s.drj("mark-read")
    check("nothing is marked twice", len(s.sent()) == before, s.sent())
    scan([rec("mine", "Read by the user")])
    scan([{**rec("mine", "Read by the user"), "read": True}])
    s.drj("mark-read")
    check("an article the user read is left out", len(s.sent()) == before, s.sent())

    scan([rec("late", "Late filler")])
    s.approve("https://y.org/feed.xml")
    before = len(s.sent())
    out = s.drj("mark-read")[1]
    check("a feed no longer approved is not marked", len(s.sent()) == before, out)


def regressions(tmp: Path) -> None:
    def new(name: str, **settings: Any) -> Scratch:
        (tmp / name).mkdir()
        return Scratch(tmp / name, **settings)

    s = new("marking", mark_read=True)
    s.scan(record("a", AGING, "https://x.org/a"))
    run_file = next((s.tmp / "state" / "runs").glob("*/run.json"))
    data = json.loads(run_file.read_text())
    run_file.write_text(json.dumps({**data, "plan": {"keys": []}}))
    rc, out = s.drj("mark-read")
    check(
        "a preview, whose plan was never applied, marks nothing",
        rc == 1 and "has not been applied" in out,
        out,
    )

    home = tmp / "home"
    shared = home / ".local/state/daily-research-journal"
    shared.mkdir(parents=True)
    own = {k: v for k, v in s.env.items() if k != "DRJ_STATE_DIR"} | {"HOME": str(home)}
    for content, folder in (
        ('{"schema_version": 1, "feeds": {}, "pending": []}', "journal-claude"),
        ('{"schema": 1, "feeds": {}, "items": {}}', "research-journal"),
    ):
        (shared / "state.json").write_text(content)
        p = subprocess.run(
            [sys.executable, str(HERE / "drj.py"), "config", "init"],
            capture_output=True,
            text=True,
            check=False,
            env=own,
        )
        check(f"state folder: {folder}", p.stdout.strip().endswith(folder), p.stdout)

    long_dois(new("long-dois"))
    marking(new("mark-runs", mark_read=True, max_article_reads_per_run=0))

    s = new("two-feeds")
    other = "https://y.org/feed.xml"
    server = s.serve(
        {
            f"{FEED} 5": {"title": "Unrelated", "text": "WRONG " * 60},
            "5": {
                "title": "Unrelated",
                "text": "WRONG " * 60,
            },  # a lookup in every feed
            "9": {"title": AGING, "text": "RIGHT " * 60},
            f"{FEED} 9": {"title": AGING, "text": "RIGHT " * 60},
            f"{other} 5": {"title": AGING, "text": "RIGHT " * 60},
        }
    )
    with nnw.NnwClient(server) as c:
        try:
            got = helper.read_one(c, "7", FEED)
        except nnw.NnwError as e:
            got = {"title": str(e)}
        check("an id is never looked up in another feed", "not found" in got["title"])
    link = "https://pubs.acs.org/doi/10.1021/acs.macromol.6c00001"
    s.approve(FEED, other)
    s.drj(
        "fetch",
        "--from-dir",
        s.saved(
            [
                {"feed_url": u, "records": [record(n, AGING, link)]}
                for u, n in ((other, "5"), (FEED, "9"))
            ]
        ),
    )
    s.drj("screen")
    old_state = (s.tmp / "state" / "state.json").read_text()
    out = s.drj("read")[1]
    item = next(iter(s.items().values()))
    check(
        "each id of a merged paper is read from the feed it came from",
        sorted(item["sources"]) == [[FEED, "9"], [other, "5"]]
        and "RIGHT" in Path(item["content"]).read_text(),
        out,
    )
    data = json.loads(old_state)
    for i in data["items"].values():
        del i["sources"]
        i["feed_url"] = FEED
    (s.tmp / "state" / "state.json").write_text(json.dumps(data))
    s.drj("read")
    item = next(iter(s.items().values()))
    for i in data["items"].values():
        i["sources"], i["nnw_ids"] = [[other, "gone"]], ["5", "9", "gone"]
    (s.tmp / "state" / "state.json").write_text(json.dumps(data))
    s.drj("read")
    check(
        "ids without a known feed are still tried after the known ones fail",
        "RIGHT" in Path(next(iter(s.items().values())).get("content", "/")).read_text()
        if next(iter(s.items().values())).get("content")
        else False,
    )
    s.serve({"7": {"title": "Unrelated", "text": "WRONG " * 60}}, upstream=True)
    s.approve(FEED)
    s.scan(record("7", GELS, "https://x.org/7"))
    s.drj("read")
    check(
        "a server that searches every feed cannot bring in another article",
        not any("WRONG" in p.read_text() for p in s.tmp.rglob("content/*.txt")),
    )
    check(
        "ids merged by an older version cannot bring in another article",
        "RIGHT" in Path(item["content"]).read_text(),
        item.get("read_error"),
    )

    s = new("saved-limit")
    many = [record(f"m{n}", f"Filler {n}", f"https://x.org/m{n}") for n in range(200)]
    check("a saved list of 200 may have been cut", "SATURATED" in s.scan(*many))

    s = new("overwrite")
    s.scan(record("a", AGING, "https://x.org/a"), record("b", GELS, "https://x.org/b"))
    s.read(a="ALPHA " * 60)
    s.read(b="BRAVO " * 60)
    held = {
        i["url"]: Path(i["content"]).read_text(encoding="utf-8")[:5]
        for i in s.items().values()
        if i.get("content")
    }
    check(
        "a second read never overwrites another paper's text",
        held == {"https://x.org/a": "ALPHA", "https://x.org/b": "BRAVO"},
        held,
    )

    s = new("filed")
    s.ledger(PUBLISHER_DOI)
    s.scan(record("a", AGING, "https://doi.org/10.1021/acs.macromol.6c00001"))
    check(
        "a paper filed under its publisher URL is not filed again",
        [i["status"] for i in s.items().values()] == ["committed"],
        s.items(),
    )
    s = new("promoted")
    s.ledger(PUBLISHER_DOI)
    s.scan(record("c", AGING, "https://x.org/c"))
    out = s.read(c="DOI: 10.1021/acs.macromol.6c00001\n" + "text " * 60)
    check(
        "a read that finds an already filed DOI says so",
        "filed\t" in out and not s.items(),
        out,
    )

    s = new("revision")
    v1 = "oai:arXiv.org:2612.00001v1"
    s.scan(record(v1, AGING, "https://arxiv.org/abs/2612.00001v1"))
    path = s.tmp / "state" / "state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["items"]["arxiv:2612.00001"]["status"] = "committed"
    path.write_text(json.dumps(state))
    v2 = v1.replace("v1", "v2")
    out = s.scan(record(v2, AGING, "https://arxiv.org/abs/2612.00001v2"))
    check(
        "a new version of a filed paper is named",
        "new_version\tv2\tarxiv:2612.00001" in out,
        out,
    )

    s = new("search")
    feed = {"feed_url": FEED, "records": []}
    failed = {"query": "memory kernel", "error": "timed out"}
    s.drj("fetch", "--from-dir", s.saved([feed, failed]))
    out = s.drj("screen")[1]
    check(
        "a failed search is reported",
        "SEARCH_FAILED" in out and "memory kernel" in out,
        out,
    )

    s = new("cut", max_article_reads_per_run=1)
    s.scan(
        record("a", AGING, "https://x.org/a"),
        {"id": "z", "title": "A study of the", "url": "", "feed": ""},
    )
    check(
        "a cut record with no topic in what is left is kept to be read",
        any(
            "z" in i["nnw_ids"] and i["status"] == "pending" for i in s.items().values()
        ),
        s.items(),
    )

    s = new("unretrieved")
    s.scan(
        {"id": "z", "title": "A study of the", "url": "", "feed": "", "summary": "Hi."}
    )
    out = s.read()
    check(
        "a cut record whose article could not be read is not dismissed",
        [i["status"] for i in s.items().values()] == ["pending"],
        out,
    )

    s = new("title-only")
    s.scan({"id": "z", "title": "A study of the", "url": "", "feed": ""})
    article = {"id": "z", "article": {"title": "A study of the"}}
    out_cut = s.drj("read", "--from-dir", s.saved([article]))[1]
    check(
        "a reply that recovers nothing does not dismiss a cut record",
        [i["status"] for i in s.items().values()] == ["pending"],
        s.items(),
    )
    check(
        "and its row does not blame a missing id",
        "no article id" not in out_cut,
        out_cut,
    )
    check(
        "and the record stays readable in a later run",
        [i["evidence"] for i in s.items().values()] == [None],
        s.items(),
    )

    s = new("fallback-markup")
    s.scan(record("a", AGING, "https://x.org/a", summary="<p>10<sup>3</sup> Pa</p>"))
    s.read()
    kept_text = [
        Path(i["content"]).read_text(encoding="utf-8") for i in s.items().values()
    ]
    check(
        "the list summary is reduced to text too",
        kept_text == ["10^(3) Pa\n"],
        kept_text,
    )

    s = new("search-revision")
    s.scan(record(v1, AGING, "https://arxiv.org/abs/2612.00001v1"))
    path = s.tmp / "state" / "state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["items"]["arxiv:2612.00001"]["status"] = "committed"
    path.write_text(json.dumps(state))
    hit = {
        "query": "aging",
        "records": [record(v2, AGING, "https://arxiv.org/abs/2612.00001v2")],
    }
    s.drj("fetch", "--from-dir", s.saved([{"feed_url": FEED, "records": []}, hit]))
    out = s.drj("screen")[1]
    check(
        "a revision found only by search is named",
        "new_version\tv2\tarxiv:2612.00001" in out,
        out,
    )

    for name, first, later, expected in (
        ("same-id-revision", "v1", "v2", True),
        ("older-version", "v3", "v2", False),
    ):
        s = new(name)
        s.scan(record("same", AGING, f"https://arxiv.org/abs/2612.00001{first}"))
        path = s.tmp / "state" / "state.json"
        state = json.loads(path.read_text(encoding="utf-8"))
        state["items"]["arxiv:2612.00001"]["status"] = "committed"
        path.write_text(json.dumps(state))
        out = s.scan(record("same", AGING, f"https://arxiv.org/abs/2612.00001{later}"))
        check(
            f"a revision is named only when the version rises ({name})",
            ("new_version\t" in out) == expected,
            out,
        )

    s = new("report-fields")
    s.scan(
        record("a", AGING, "https://x.org/a"),
        {"id": "c", "title": GELS, "url": "", "feed": ""},
    )
    full = {"title": GELS, "url": "https://x.org/c", "feed": "F", "text": "t " * 150}
    out = s.drj("read", "--from-dir", s.saved([{"id": "c", "article": full}]))[1]
    check(
        "an unread row carries its URL for the reading queue",
        "url: https://x.org/a" in out.split("unread\t")[-1],
        out,
    )
    check("read counts the records it recovered", "1 recovered" in out, out)

    s = new("same-clock")
    saved = s.saved([{"feed_url": FEED, "records": []}])
    ids = [s.drj("fetch", "--from-dir", saved)[1].split(":")[0] for _ in "ab"]
    check("a run folder is never reused", ids[0] != ids[1], ids)

    s = new("rows")
    bad = {"feed_url": FEED, "records": [record("a", AGING, "https://x.org/a"), None]}
    rc, out = s.drj("fetch", "--from-dir", s.saved([bad]))
    check(
        "a saved result with a non-object row is refused",
        rc == 1 and "Traceback" not in out,
        out,
    )

    s = new("fallback")
    empty = s.saved([{"feed_url": FEED, "records": []}])
    ids = [
        s.drj("fetch", "--from-dir", empty, DRJ_NOW=f"2026-11-01T01:30:00{z}")[1].split(
            ":"
        )[0]
        for z in ("-05:00", "-06:00")
    ]
    check("the repeated DST hour gives two run ids", ids[0] != ids[1], ids)

    s = new("inside")
    inside = s.vault / "state"
    rc, out = s.drj("fetch", DRJ_STATE_DIR=str(inside))
    check(
        "a state folder inside the vault is refused and not created",
        rc == 1 and "inside the vault" in out and not inside.exists(),
        out,
    )

    s = new("snapshot")
    target = s.vault / vt.SOURCE_LEDGER
    used = target.read_bytes()

    class SyncingEngine(vt.Engine):
        def source_id(self, kind: str, loc: str) -> str:
            s.ledger("https://x.org/synced-from-another-device")
            return "src-new"

    paper = {
        "key": "url:https://x.org/a",
        "title": "T",
        "page": "wiki/sources/T.md",
        "note": "n",
        "kind": "url",
        "locator": "https://x.org/a",
        "capture": "c",
    }
    bundle = vt.build_bundle(
        s.vault,
        SyncingEngine(ENGINE),
        operation_id="op",
        utc_date="2026-12-14",
        local_date="2026-12-14",
        papers=[paper],
        digest_page="wiki/sessions/D.md",
        digest_text="[[wiki/sources/T]]",
        hot_text=None,
    )
    other = vt.Engine(ENGINE).source_id("url", "https://x.org/a")
    entry = {"origin": {"kind": "url", "locator": "https://x.org/a"}}
    target.write_text(json.dumps({"sources": {other: entry}}))  # filed by another tool
    refused = ""
    try:
        vt.build_bundle(
            s.vault,
            vt.Engine(ENGINE),
            operation_id="op",
            utc_date="2026-12-14",
            local_date="2026-12-14",
            papers=[
                paper
                | {"key": "doi:10.1234/x", "url": "https://x.org/a"}
                | {"locator": "https://doi.org/10.1234/x"}
            ],
            digest_page="wiki/sessions/D.md",
            digest_text="[[wiki/sources/T]]",
            hot_text=None,
        )
    except vt.VaultError as e:
        refused = str(e)
    check(
        "plan refuses a paper another tool filed under its URL",
        "already in the source ledger" in refused,
        refused,
    )
    target.write_text(json.dumps({"sources": {}}))
    twins = [
        paper | {"key": "doi:10.1234/x", "locator": "https://doi.org/10.1234/x"},
        paper | {"page": "wiki/sources/U.md"},
    ]
    refused = ""
    try:
        vt.build_bundle(
            s.vault,
            vt.Engine(ENGINE),
            operation_id="op",
            utc_date="2026-12-14",
            local_date="2026-12-14",
            papers=[p | {"url": "https://x.org/a"} for p in twins],
            digest_page="wiki/sessions/D.md",
            digest_text="[[wiki/sources/T]] [[wiki/sources/U]]",
            hot_text=None,
        )
    except vt.VaultError as e:
        refused = str(e)
    check("two papers of one plan cannot share a URL", "same URL" in refused, refused)
    check(
        "the expected hash belongs to the bytes the new content was built from",
        bundle["expected_hashes"][vt.SOURCE_LEDGER] == hashlib.sha256(used).hexdigest(),
    )


def main() -> int:
    unit()
    regressions_unit()
    regressions_review()
    regressions_second_review()
    regressions_third_review()
    with tempfile.TemporaryDirectory() as tmp:
        regressions(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        pipeline(Path(tmp))
    print(
        f"engine: {'real ' + ENGINE if REAL else 'stub (set DRJ_TEST_ENGINE to run against a claude-obsidian checkout)'}"
    )
    print(f"{PASSED} passed, {FAILED} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
