#!/usr/bin/env python3
"""Self-check for daily-research-journal: unit checks, then the whole pipeline on a scratch vault.

Usage: drj_selftest.py

NetNewsWire is replaced by tests/fake_nnw_server.py. The vault engine is the stub in
tests/stub_engine unless DRJ_TEST_ENGINE names a real claude-obsidian checkout, in which case
the same pipeline runs against the real engine and its workflow gates.
"""

from __future__ import annotations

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
        items["url:https://www.nature.com/articles/s41586-026-00001-1"]["cls"]
        == "search",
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


def main() -> int:
    unit()
    with tempfile.TemporaryDirectory() as tmp:
        pipeline(Path(tmp))
    print(
        f"engine: {'real ' + ENGINE if REAL else 'stub (set DRJ_TEST_ENGINE to run against a claude-obsidian checkout)'}"
    )
    print(f"{PASSED} passed, {FAILED} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
