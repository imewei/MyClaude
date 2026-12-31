"""research-proposal: a wrong reference, an unsourced number or an open blocker must not reach the rendered file."""

from __future__ import annotations

import importlib.util
import json
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "proposal", ROOT / "plugins/research-suite/skills/research-proposal/scripts/proposal.py"
)
assert _spec and _spec.loader
pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr)

KOGA = {
    "title": "Principles for designing <i>ideal</i> protein structures",
    "author": [{"family": "Koga", "given": "Nobuyasu"}, {"family": "Baker", "given": "David"}, {"name": "A Consortium"}],
    "issued": {"date-parts": [[2012, 11]]},
    "type": "journal-article", "container-title": "Nature", "volume": "491", "issue": "7423", "page": "222-227",
}


@pytest.fixture
def web(monkeypatch):
    """doi.org without the network: the records this test registered, 404 for the rest."""
    records = {"10.1038/nature11600": dict(KOGA)}

    def fetch(url, accept="application/json"):
        doi = url.removeprefix("https://doi.org/")
        if doi not in records:
            raise pr.Refused(f"does not exist: {url}")
        return records[doi]

    monkeypatch.setattr(pr, "fetch_json", fetch)
    return records


@pytest.fixture
def ws(tmp_path, web):
    (tmp_path / "brief.md").write_text("Science review: off (no physics)\n")
    (tmp_path / "draft.md").write_text("# T\n\nDesign follows rules [@koga2012].\n")
    assert add(tmp_path) == 0
    return tmp_path


def add(ws, key="koga2012", doi="10.1038/nature11600", title="Principles for designing ideal protein structures", read="abstract"):
    return pr.main(["add", str(ws), key, doi, "--title", title, "--read", read])


def fails(ws, online=False):
    return "\n".join(pr.check(ws, online)[0])


def test_clean_workspace_passes_and_the_record_comes_from_the_doi(ws):
    assert pr.main(["check", str(ws), "--online"]) == 0
    saved = json.loads((ws / "refs.json").read_text())["koga2012"]
    assert saved["title"] == "Principles for designing ideal protein structures"
    assert (saved["year"], saved["author"][2]["family"]) == (2012, "A Consortium")


def test_add_refuses_invented_wrong_and_retracted_works(ws, web, capsys):
    before = (ws / "refs.json").read_text()
    assert add(ws, "fake", "10.1234/fake.5678") == 1
    assert add(ws, "other", title="Aging in colloidal glasses") == 1
    for record in ({"title": "RETRACTED: A bad paper on gels"}, {"title": "A bad paper on gels", "updated-by": [{"type": "retraction"}]}):
        web["10.1016/r"] = KOGA | record
        capsys.readouterr()
        assert add(ws, "bad", "10.1016/r", "A bad paper on gels") == 1
        assert "REFUSED retracted" in capsys.readouterr().out
    assert add(ws, "again") == 1  # the same work under a second key
    assert (ws / "refs.json").read_text() == before


def test_no_network_is_not_a_pass(ws, monkeypatch):
    def down(*_args, **_kwargs):
        raise urllib.error.URLError("down")

    monkeypatch.undo()
    monkeypatch.setattr(pr.urllib.request, "urlopen", down)
    assert pr.main(["check", str(ws), "--online"]) == 2
    assert pr.main(["render", str(ws), "--online", "-o", str(ws / "out.md")]) == 2
    assert not (ws / "out.md").exists()


def test_online_check_catches_an_edited_record(ws):
    path = ws / "refs.json"
    path.write_text(path.read_text().replace('"Koga"', '"Smith"'))
    assert fails(ws) == ""
    assert "author is" in fails(ws, online=True)


@pytest.mark.parametrize("text", [
    "seen (Smith, 2020)", "seen (Smith et al., 2020; Lee and Park, 2021)", "Smith et al. (2020) saw", "Müller (2019) saw",
    "seen [3]", "seen [2-4]", "张伟（2020）提出", "已有研究（张伟等，2020）", "seen [@nokey]", "[TBD: value]", "## References", "## 参考文献",
])
def test_typed_citations_and_leftovers_fail(ws, text):
    (ws / "draft.md").write_text(f"[@koga2012]\n\n{text}\n")
    assert fails(ws)


@pytest.mark.parametrize("text", [
    "starts (May, 2026)", "over $[1, 5]$ s", "a range [0, 1]", "mail a@b.org", "[a link](http://x.org)", "<!-- (Smith, 2020) -->",
    "```\n[3]\n```", "in 2026 (Phase 2)",
])
def test_ordinary_text_is_not_a_citation(ws, text):
    (ws / "draft.md").write_text(f"[@koga2012]\n\n{text}\n")
    assert fails(ws) == ""


def claims(ws, *rows):
    (ws / "claims.md").write_text("| id | claim | value | status | source |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
    (ws / "draft.md").write_text("Energy is 80 {C1} [@koga2012].\n")


def test_every_tagged_number_needs_a_real_source(ws):
    (ws / "draft.md").write_text("Energy is 80 {C1, C2}.\n")
    assert "{C1}" in fails(ws) and "{C2}" in fails(ws)
    for bad in ("cited | Fig. 3", "cited | @nokey", "computed | science/missing.py", "computed | /etc/passwd", "guess | me", "assumed |"):
        claims(ws, f"| C1 | Ea | 80 | {bad} |")
        assert "C1" in fails(ws), bad
    (ws / "dose.py").write_text("")
    for good in ("cited | @koga2012, Fig. 3", "computed | `dose.py`", "estimated | E = kT ln(tau/tau0)", "user | message"):
        claims(ws, f"| C1 | Ea | 80 | {good} |")
        assert fails(ws) == "", good


def test_a_paper_nobody_read_cannot_back_a_number(ws):
    assert add(ws, read="none") == 0
    claims(ws, "| C1 | Ea | 80 | cited | @koga2012 |")
    assert "never read" in fails(ws)


def test_science_review_must_have_happened_and_blockers_must_be_settled(ws):
    science = ws / "science"
    for line in ("", "Science review: off\n", "Science review: lots\n"):
        (ws / "brief.md").write_text(line)
        assert "brief.md" in fails(ws), line
    (ws / "brief.md").write_text("Science review: checks\n")
    assert "holds no reply" in fails(ws)
    science.mkdir()
    (science / "r1-statistical-physicist.md").write_text("x")
    assert "issues.md is missing" in fails(ws)
    row = "| S1 | {} | simulation-expert | too slow | {} |\n"
    for severity, resolution, blocked in (("blocker", "open", True), ("blocker", "", True), ("major", "open", False), ("blocker", "changed: aim 2", False)):
        (science / "issues.md").write_text(row.format(severity, resolution))
        assert ("S1" in fails(ws)) is blocked, (severity, resolution)


def test_render_refuses_while_a_check_fails(ws):
    (ws / "draft.md").write_text("[@koga2012] and [3]\n")
    assert pr.main(["render", str(ws), "-o", str(ws / "out.md")]) == 1
    assert not (ws / "out.md").exists()


def test_render_both_styles(ws, web):
    web["10.1039/b"] = dict(KOGA, title="Another design paper", author=KOGA["author"][:1])
    web["10.1039/c"] = dict(KOGA, title="Third design paper", author=KOGA["author"][:1])
    assert add(ws, "b", "10.1039/b", "Another design paper") == add(ws, "c", "10.1039/c", "Third design paper") == 0
    (ws / "claims.md").write_text("| C1 | n | 5 | user | message |\n")
    (ws / "draft.md").write_text("@koga2012 found 5 {C1}. More [@c; @b; @koga2012], see [@b, p. 4].\n")
    out = ws / "out.md"
    assert pr.main(["render", str(ws), "-o", str(out)]) == 0
    text = out.read_text()
    assert "Koga et al. (2012) found 5. More (Koga, 2012b; Koga, 2012a; Koga et al., 2012), see (Koga, 2012a, p. 4)." in text
    assert "Koga, N. (2012a). Another design paper. Nature, 491(7423), 222-227. https://doi.org/10.1039/b" in text
    assert pr.main(["render", str(ws), "-o", str(out), "--style", "numeric", "--lang", "zh"]) == 0
    text = out.read_text()
    assert "Koga等 [1] found 5. More [1-3], see [3, p. 4]." in text and "## 参考文献" in text
    assert "[2] KOGA N. Third design paper[J]. Nature, 2012, 491(7423): 222-227. DOI:10.1039/c." in text


def test_manual_source_stays_on_the_users_list(ws):
    assert pr.main(["add-manual", str(ws), "zhang2020", "--title", "凝胶老化", "--author", "张, 伟", "--author", "李, 娜", "--year", "2020",
                    "--container", "高分子学报", "--type", "journal-article", "--checked", "CNKI page", "--read", "abstract"]) == 0
    (ws / "draft.md").write_text("已有研究[@zhang2020]。\n")
    problems, warnings = pr.check(ws)
    assert problems == [] and any("CNKI page" in w for w in warnings)
    text = pr.render((ws / "draft.md").read_text(), pr.load_refs(ws), "numeric", "zh")
    assert "[1] 张伟, 李娜. 凝胶老化[J]. 高分子学报, 2020." in text


def test_compare_finds_what_a_rewrite_lost(tmp_path):
    old, new = tmp_path / "a.md", tmp_path / "b.md"
    old.write_text("At 80 kJ/mol {C1} [@koga2012] it may flow [TO CONFIRM: x].\n")
    new.write_text("It may flow at 80 kJ/mol {C1}, as shown [@koga2012] [TO CONFIRM: x].\n")
    assert pr.main(["compare", str(old), str(new)]) == 0
    for change in (("80", "90"), ("{C1}", ""), ("@koga2012", "@koga2013"), (" [TO CONFIRM: x]", "")):
        new.write_text(old.read_text().replace(*change))
        assert pr.main(["compare", str(old), str(new)]) == 1, change


def test_the_year_is_the_issue_year_when_there_is_a_volume(web):
    online_first = dict(KOGA, issued={"date-parts": [[2020, 7]]}, **{"published-print": {"date-parts": [[2022, 5]]}})
    web["10.1039/late"] = online_first
    assert pr.fetch_record("10.1039/late")["year"] == 2022
    web["10.1039/early"] = dict(online_first, volume=None)
    assert pr.fetch_record("10.1039/early")["year"] == 2020


def test_preprints_and_formula_titles(web):
    web["10.2139/ssrn.1"] = dict(KOGA, type="posted-content", publisher="Elsevier BV", title="T<sub>1</sub>$$ {T}_1 $$ mapping",
                                 **{"container-title": [], "volume": None, "issue": None, "page": None})
    record = pr.fetch_record("10.2139/ssrn.1")
    assert (record["container"], record["title"]) == ("SSRN", "T1 mapping")
    assert "[EB/OL]. SSRN, 2012." in pr.entry_gbt(record)


def test_notices_name_the_notice_and_still_block_a_retraction(web):
    for kind, blocked in (("retraction", True), ("correction", False)):
        web["10.1039/n"] = dict(KOGA, **{"updated-by": [{"type": kind, "DOI": "10.1039/notice"}]})
        record = pr.fetch_record("10.1039/n")
        assert record["notices"] == [f"{kind} 10.1039/notice"] and pr.is_retracted(record) is blocked


def manual(ws, doi):
    return pr.main(["add-manual", str(ws), "m", "--title", "T", "--author", "Kogo, N", "--year", "2012", "--container", "Nature",
                    "--type", "journal-article", "--checked", "journal page", "--read", "abstract", "--doi", doi])


def test_manual_entry_with_a_doi_is_compared_and_kept(ws, web, monkeypatch, capsys):
    web["10.1039/m"] = dict(KOGA)
    assert manual(ws, "10.1039/m") == 0
    assert "authors there: Koga, Nobuyasu" in capsys.readouterr().out
    assert pr.load_refs(ws)["m"]["doi"] == "10.1039/m"
    (ws / "draft.md").write_text("[@m]\n")
    assert any("differs from doi.org in title, author)" in w for w in pr.check(ws)[1])
    assert pr.main(["remove", str(ws), "m"]) == 0 and "m" not in pr.load_refs(ws)
    assert pr.main(["remove", str(ws), "m"]) == 2
    assert manual(ws, "10.1039/absent") == 1  # a DOI that does not exist is not printed in the list
    web["10.1039/gone"] = dict(KOGA, title="RETRACTED: T")
    assert manual(ws, "10.1039/gone") == 1

    def blocked(url, accept=""):
        raise pr.CannotRun("403")

    monkeypatch.setattr(pr, "fetch_json", blocked)
    assert manual(ws, "10.16128/j.cnki.1") == 0
    assert "not compared" in capsys.readouterr().out


def test_assist_mode_checks_and_renders_the_outline(ws):
    (ws / "draft.md").unlink()
    (ws / "brief.md").write_text("- **Drafting:** assist\n- **Science review:** checks\n")
    (ws / "outline.md").write_text("What limits it? [@koga2012]\n")
    (ws / "science").mkdir()
    (ws / "science/r1-research-expert.md").write_text("x")
    issues = ws / "science/issues.md"
    issues.write_text("| S1 | blocker | research-expert | reference test | applicant: add biopsy or narrow the claim |\n")
    problems, warnings = pr.check(ws)
    assert problems == [] and any("the applicant decides" in w for w in warnings)
    assert pr.main(["render", str(ws), "-o", str(ws / "writing_guide.md")]) == 0
    issues.write_text("| S1 | blocker | research-expert | reference test | open |\n")
    assert "S1" in fails(ws)
    issues.write_text("| S1 | blocker | research-expert | reference test | applicant: x |\n")
    (ws / "brief.md").write_text("Drafting: full\nScience review: checks\n")
    (ws / "draft.md").write_text("x\n")
    assert "S1" in fails(ws)  # in full mode the text has to deal with it


def test_a_source_file_may_be_followed_by_chinese_punctuation(ws):
    (ws / "power.py").write_text("x")
    (ws / "draft.md").write_text("样本量 477 {C1}。\n")
    claims(ws, "| C1 | n | 477 | computed | power.py（模拟） |")
    assert fails(ws) == ""


def test_find_asks_only_for_citable_types(web, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(pr, "fetch_json", lambda url: seen.append(url) or {"message": {"items": []}})
    assert pr.main(["find", "vitrimer"]) == 1
    assert "type%3Ajournal-article" in seen[0] and "peer-review" not in seen[0] and "component" not in seen[0]


def test_a_rate_limit_is_retried_and_then_reported(monkeypatch):
    calls = []

    def limited(request, timeout):
        calls.append(request)
        raise urllib.error.HTTPError(request.full_url, 429, "slow down", None, None)

    monkeypatch.setattr(pr, "PAUSE", 0)
    monkeypatch.setattr(pr.urllib.request, "urlopen", limited)
    with pytest.raises(pr.CannotRun, match="429"):
        pr.fetch_json("https://doi.org/10.1039/x")
    assert len(calls) == 4


def test_keys_and_numbers_may_touch_chinese_text(tmp_path):
    assert pr.cited_keys("而@cui2025发现，@li2020也发现[@wu2021]。写信到a@b.cn。") == ["cui2025", "li2020", "wu2021"]
    old, new = tmp_path / "a.md", tmp_path / "b.md"
    old.write_text("计划招募约120人，持续14天。\n")
    for change in (("120", "210"), ("14", "7")):
        new.write_text(old.read_text().replace(*change))
        assert pr.main(["compare", str(old), str(new)]) == 1, change


def test_an_article_without_pages_is_pointed_out(ws, web):
    web["10.1000/nopage"] = dict(KOGA, title="A paper without any page number", page=None)
    assert add(ws, "nopage", "10.1000/nopage", "A paper without any page number") == 0
    (ws / "draft.md").write_text("Seen before [@nopage; @koga2012].\n")
    assert [w for w in pr.check(ws)[1] if "page" in w and "@koga2012" in w] == []
    assert any("@nopage" in w and "article number" in w for w in pr.check(ws)[1])
