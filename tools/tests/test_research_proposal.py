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
    (tmp_path / "brief.md").write_text("Drafting: full\nScience review: off (no physics)\n")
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
        (ws / "brief.md").write_text("Drafting: full\n" + line)
        assert "brief.md" in fails(ws), line
    (ws / "brief.md").write_text("Drafting: full\nScience review: checks\n")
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
    return pr.main(["add-manual", str(ws), "m", "--title", "蛋白质结构设计", "--author", "Kogo, N", "--year", "2012", "--container", "Nature",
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


@pytest.mark.parametrize("title", [
    "Notice of Retraction: A bad paper on gels", "Retraction Notice: A bad paper on gels", "Retraction Note to: A bad paper on gels",
    "[Retracted] A bad paper on gels", "Withdrawal of \"A bad paper on gels\"", "WITHDRAWN: A bad paper on gels", "Retraction notice to \"A bad paper on gels\" [Gels 1 (2020) 1]",
])
def test_every_common_retraction_title_is_refused(ws, web, title, capsys):
    web["10.1016/r"] = dict(KOGA, title=title)
    assert add(ws, "bad", "10.1016/r", "A bad paper on gels") == 1
    assert "REFUSED retracted" in capsys.readouterr().out


def test_retraction_in_the_physical_sense_is_a_normal_title(ws, web):
    for i, title in enumerate(("Retraction dynamics of liquid films", "Retraction of a viscous sheet")):
        web[f"10.1016/f{i}"] = dict(KOGA, title=title)
        assert add(ws, f"film{i}", f"10.1016/f{i}", title) == 0


def test_titles_that_differ_in_a_number_are_different_works(ws, web):
    web["10.3322/a"] = dict(KOGA, title="Global cancer statistics 2020: estimates of incidence and mortality in 185 countries")
    assert add(ws, "bray", "10.3322/a", "Global cancer statistics 2018: estimates of incidence and mortality in 185 countries") == 1
    assert add(ws, "sung", "10.3322/a", "Global cancer statistics 2020") == 0  # a subtitle may be left out
    web["10.3322/b"] = dict(KOGA, title="Aging of colloidal gels. Part II")
    assert add(ws, "one", "10.3322/b", "Aging of colloidal gels. Part I") == 1
    web["10.3322/c"] = dict(KOGA, title="Capture of CO<sub>2</sub> in 2020")
    assert add(ws, "co2", "10.3322/c", "Capture of CO₂ in 2020") == 0


@pytest.mark.parametrize("text", [
    "[@fake2020，第4页]", "[@fake2020 p. 4]", "[@fake.2020]", "[@张伟2020]", "@张伟2020提出", "[@koga2012；@koga2012]", "[@koga2012, @koga2012]",
    "5 {C1，C9}", "5 {C1、C9}", "5 {C1; C9}", "5 {c9}",
    "（Smith, 2020）", "（Smith et al., 2020）", "（Smith等，2020）", "（张伟和李娜，2020）", "(de Vries, 2020)", "(Smith,\n2020)",
    "【待补】", "TODO补充", "It costs $5,000 (Smith, 2020) and $3,000 more.", "```\nopen fence\n\n(Smith, 2020)", "<!-- open comment\n\n[TBD]",
])
def test_nothing_unreadable_or_hidden_reaches_the_file(ws, text):
    (ws / "claims.md").write_text("| C1 | n | 5 | user | message |\n")
    (ws / "draft.md").write_text(f"[@koga2012]\n\n{text}\n")
    assert fails(ws)
    assert pr.main(["render", str(ws), "-o", str(ws / "out.md")]) == 1


def test_a_year_to_come_is_a_timeline_and_the_rest_names_the_way_out(ws):
    (ws / "draft.md").write_text("[@koga2012]\n\nFieldwork (2099) and 第一阶段（2099）.\n")
    assert fails(ws) == ""
    (ws / "draft.md").write_text("[@koga2012]\n\nHorizon Europe (2021) pays.\n")
    assert "not a citation" in fails(ws)


def test_code_blocks_are_left_alone(ws):
    block = "```python\n@jax.jit  # {C7} <!-- kept -->\n```"
    (ws / "draft.md").write_text(f"Seen [@koga2012].\n\n{block}\n")
    assert pr.main(["render", str(ws), "-o", str(ws / "out.md")]) == 0
    assert block in (ws / "out.md").read_text()


def test_render_never_overwrites_the_workspace(ws):
    (ws / "science").mkdir()
    for name in ("draft.md", "refs.json", "brief.md", "claims.md", "outline.md", "science/issues.md"):
        before = (ws / name).read_text() if (ws / name).exists() else None
        assert pr.main(["render", str(ws), "-o", str(ws / name)]) == 2, name
        assert ((ws / name).read_text() if (ws / name).exists() else None) == before
    assert pr.main(["render", str(ws), "-o", str(ws / "no/such/folder.md")]) == 2


def test_a_second_book_cannot_take_the_key_of_the_first(ws):
    def book(title):
        return pr.main(["add-manual", str(ws), "book1", "--title", title, "--author", "A, B", "--year", "2000", "--container", "P",
                        "--type", "book", "--checked", "shelf"])

    assert book("Soft matter physics") == book("Soft matter physics") == 0
    assert book("Medieval trade law") == 1
    assert pr.load_refs(ws)["book1"]["title"] == "Soft matter physics"


def test_an_open_blocker_cannot_hide_behind_formatting_or_wording(ws):
    (ws / "brief.md").write_text("Drafting: full\nScience review: checks\n")
    (ws / "science").mkdir()
    (ws / "science/r1-x.md").write_text("x")
    issues = ws / "science/issues.md"
    for row in ("| S1 | **blocker** | a | slow | open |", "| S1 | blocker | a | slow | **open** |", "| **S1** | blocker | a | slow | open |",
                "| S1 | blocker | a | slow | unresolved |", "| S1 | blocker | a | slow | 未解决 |", "| S1 | blocker | a | slow | changed: |",
                "| s1 | blocker | a | slow | open |", "| 1 | blocker | a | slow | open |", "| S1 | fatal | a | slow | open |",
                "```\n| S1 | blocker | a | slow | open |"):
        issues.write_text(row + "\n")
        assert fails(ws), row
    issues.write_text("| S1 | major (blocker below 60) | a | slow | changed: aim 2 |\n| S2 | **minor** | a | b | `accepted`: stated |\n")
    assert pr.check(ws) == ([], [])


def test_online_check_rereads_manual_dois_and_new_notices(ws, web):
    web["10.1039/m"] = dict(KOGA)
    assert manual(ws, "10.1039/m") == 0
    (ws / "draft.md").write_text("[@m; @koga2012]\n")
    assert fails(ws, online=True) == ""
    web["10.1039/m"]["updated-by"] = [{"type": "retraction", "DOI": "10.1/n"}]
    web["10.1038/nature11600"]["updated-by"] = [{"type": "expression_of_concern", "DOI": "10.1/e"}]
    problems, warnings = pr.check(ws, online=True)
    assert any("@m: has been retracted" in p for p in problems)
    assert any("expression_of_concern" in w for w in warnings)


@pytest.mark.parametrize("error", [pr.http.client.RemoteDisconnected("bye"), pr.http.client.IncompleteRead(b""), ConnectionResetError()])
def test_a_broken_connection_is_not_a_finding(monkeypatch, error):
    def broken(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(pr.urllib.request, "urlopen", broken)
    with pytest.raises(pr.CannotRun):
        pr.fetch_json("https://doi.org/10.1039/x")


@pytest.mark.parametrize("change", [("p < .05", "p < .50"), ("1.5e3 Pa", "1.5e5 Pa"), ("10⁻³ s", "10⁻⁵ s")])
def test_compare_reads_every_way_to_write_a_number(tmp_path, change):
    for name, text in zip(("a.md", "b.md"), change):
        (tmp_path / name).write_text(f"We saw {text}.\n")
    assert pr.main(["compare", str(tmp_path / "a.md"), str(tmp_path / "b.md")]) == 1


@pytest.mark.parametrize("line", ["- **Drafting**: assist", "Drafting：assist", "**Drafting mode:** `assist`"])
def test_assist_mode_is_recognised_however_it_is_written(ws, line):
    (ws / "brief.md").write_text(f"{line}\nScience review: off (no physics)\n")
    assert pr.is_assist(ws)
    (ws / "brief.md").write_text("Drafting: maybe\nScience review: off (no physics)\n")
    assert pr.main(["check", str(ws)]) == 2


@pytest.mark.parametrize("lines", ["", "Drafting: full\nDrafting: assist\n", "Drafting: assist\nDrafting: full\n"])
def test_an_undecided_drafting_mode_stops_the_check(ws, capsys, lines):
    (ws / "brief.md").write_text(f"{lines}Science review: off (no physics)\n")
    assert pr.main(["check", str(ws)]) == 2
    assert "Drafting" in capsys.readouterr().err


@pytest.mark.parametrize("lines", ["Science review: checks\nScience review: off (no physics)\n", "Science review: off (no physics)\nScience review: checks\n"])
def test_contradicting_science_levels_stop_check_and_render(ws, lines):
    (ws / "brief.md").write_text("Drafting: full\n" + lines)
    assert pr.main(["check", str(ws)]) == 2
    assert pr.main(["render", str(ws), "-o", str(ws / "out.md")]) == 2
    assert not (ws / "out.md").exists()


def test_numbers_without_a_source_are_pointed_out(ws):
    (ws / "claims.md").write_text("| C1 | Ea | 80 kJ/mol | user | message |\n")
    (ws / "draft.md").write_text("Flow needs 80 kJ/mol {C1} [@koga2012]. Simulations show 42% recovery.\n")
    problems, warnings = pr.check(ws)
    assert problems == [] and any("42%" in w for w in warnings) and not any("80 kJ" in w for w in warnings)
    (ws / "draft.md").write_text("Flow needs 800 kJ/mol {C1} [@koga2012].\n")
    assert any("C1" in w and "80 kJ/mol" in w for w in pr.check(ws)[1])


def test_a_doi_of_another_work_is_refused_unless_the_record_is_in_another_script(ws, web, capsys):
    web["10.1039/m"] = dict(KOGA)
    assert pr.main(["add-manual", str(ws), "m", "--title", "A history of medieval trade law", "--author", "A, B", "--year", "2012",
                    "--container", "P", "--type", "book", "--checked", "shelf", "--doi", "10.1039/m"]) == 1
    assert "another work" in capsys.readouterr().out and "m" not in pr.load_refs(ws)


def test_a_source_used_only_in_claims_is_checked_too(ws, web):
    web["10.1039/only"] = dict(KOGA, title="Bond exchange in networks")
    assert add(ws, "only", "10.1039/only", "Bond exchange in networks") == 0
    claims(ws, "| C1 | Ea | 80 | cited | @only, Fig. 3 |")
    assert fails(ws, online=True) == ""
    web["10.1039/only"]["updated-by"] = [{"type": "retraction", "DOI": "10.1/n"}]
    assert "@only has been retracted" in fails(ws, online=True)


def test_a_tag_covers_only_its_own_numbers_also_in_chinese(ws):
    (ws / "claims.md").write_text("| C1 | Ea | 80 kJ/mol | user | message |\n")
    (ws / "draft.md").write_text("It needs 80 kJ/mol and recovers 95% {C1} [@koga2012]. 剂量为12 kGy时停止。\n")
    warning = next(w for w in pr.check(ws)[1] if "without a claim tag" in w)
    assert "95%" in warning and "12 kGy" in warning and "80" not in warning


def test_a_part_or_year_after_the_same_title_is_another_work():
    title = "Annual report on soft materials 2025"
    assert pr.similarity(title, title + ". Part II") < 0.75
    assert pr.similarity("Annual report on soft materials", title) < 0.75
    assert pr.similarity(title, title + ": trends in 30 countries") == 1.0


def value_warnings(ws, row, text):
    (ws / "claims.md").write_text(row + "\n")
    (ws / "draft.md").write_text(text + "\n")
    return "\n".join(w for w in pr.check(ws)[1] if "claim" in w)


def test_a_figure_number_or_another_unit_does_not_back_a_value(ws):
    row = "| C1 | Ea | 80 kJ/mol | cited | @koga2012, Fig. 3 |"
    assert "3%" in value_warnings(ws, row, "It is 80 kJ/mol and 3% {C1} [@koga2012].")
    dose = "| C1 | dose | {} | user | message |"
    assert "12 kGy" in value_warnings(ws, dose.format("12 Gy"), "The dose is 12 kGy {C1} [@koga2012].")
    for value, text in (("12 kGy", "12 kGy"), ("37 °C", "37 ℃"), ("10 to 12 kGy", "10 kGy"), ("80 kJ mol⁻¹", "80 kJ/mol"), ("50", "50%")):
        assert value_warnings(ws, dose.format(value), f"It is {text} {{C1}} [@koga2012].") == "", (value, text)


def test_a_manual_doi_saved_offline_is_compared_later(ws, web, monkeypatch):
    title = ("--title", "A history of medieval trade law", "--author", "A, B", "--year", "2012", "--container", "P", "--type", "book", "--checked", "shelf")
    good = pr.fetch_json

    def down(url, accept=""):
        raise pr.CannotRun("down")

    monkeypatch.setattr(pr, "fetch_json", down)
    assert pr.main(["add-manual", str(ws), "m", *title, "--doi", "10.1039/m"]) == 0
    monkeypatch.setattr(pr, "fetch_json", good)
    web["10.1039/m"] = dict(KOGA)
    (ws / "draft.md").write_text("[@m]\n")
    assert "@m: this DOI is another work" in fails(ws, online=True)


def test_a_retraction_counts_even_if_the_record_is_incomplete(ws, web):
    web["10.1039/m"] = dict(KOGA, author=[], title="RETRACTED: A bad paper")
    assert manual(ws, "10.1039/m") == 1


def test_a_locator_may_wrap_to_the_next_line(ws):
    (ws / "draft.md").write_text("Seen [@koga2012, p. 4\nand p. 5].\n")
    assert pr.main(["render", str(ws), "-o", str(ws / "out.md")]) == 0
    assert "(Koga et al., 2012, p. 4 and p. 5)" in (ws / "out.md").read_text()


def test_short_titles_with_a_year_and_edited_pages(ws):
    assert pr.similarity("Climate Report", "Climate Report 2025") < 0.75
    path = ws / "refs.json"
    path.write_text(path.read_text().replace("222-227", "1-9"))
    assert "page is" in fails(ws, online=True)


@pytest.mark.parametrize(("raw", "clean"), [
    ("Role of $${\\alpha} \\to {\\varepsilon}$$ phase transformation in iron", "Role of ${\\alpha} \\to {\\varepsilon}$ phase transformation in iron"),
    ("T<sub>1</sub>$$ {T}_1 $$ mapping", "T1 mapping"),
    ("Pinning in &lt;tex-math notation=\"TeX\"&gt;$\\hbox{BaFe}_{2}$&lt;/tex-math&gt; films", "Pinning in $\\hbox{BaFe}_{2}$ films"),
    ("Flow at Re &lt; 1 &amp; above", "Flow at Re < 1 & above"),
])
def test_a_formula_in_a_title_survives_unless_it_repeats_the_text(ws, web, raw, clean):
    web["10.1007/f"] = dict(KOGA, title=raw)
    assert pr.fetch_record("10.1007/f")["title"] == clean


def test_a_title_may_be_typed_without_its_formula(ws, web):
    web["10.1007/f"] = dict(KOGA, title="Role of $${\\varvec{\\alpha}} \\to {\\varvec{\\varepsilon}}$$ phase transformation on the spall behavior of iron")
    assert add(ws, "iron", "10.1007/f", "Role of α→ε phase transformation on the spall behavior of iron") == 0


def test_units_are_compared_whole_and_signed(ws):
    row = "| C1 | x | {} | user | message |"
    assert "80 kJ/kg" in value_warnings(ws, row.format("80 kJ/mol"), "It is 80 kJ/kg {C1} [@koga2012].")
    assert "80 kJ/kg" in value_warnings(ws, row.format("80 kJ mol⁻¹"), "It is 80 kJ/kg {C1} [@koga2012].")
    assert "-20 °C" in value_warnings(ws, row.format("5"), "Kept at -20 °C [@koga2012].")
    for value, text in (("10 s; 10 m", "10 m and 10 s"), ("−20 °C", "-20 °C"), ("10-20 °C", "10–20 °C")):
        assert value_warnings(ws, row.format(value), f"It is {text} {{C1}} [@koga2012].") == "", (value, text)


def test_a_manual_entry_shows_the_comparison_of_today(ws, web, monkeypatch):
    good = pr.fetch_json

    def down(url, accept=""):
        raise pr.CannotRun("down")

    monkeypatch.setattr(pr, "fetch_json", down)
    assert manual(ws, "10.1039/m") == 0
    (ws / "draft.md").write_text("[@m]\n")
    assert any("not compared" in w for w in pr.check(ws)[1])
    monkeypatch.setattr(pr, "fetch_json", good)
    web["10.1039/m"] = dict(KOGA)
    warning = next(w for w in pr.check(ws, online=True)[1] if "checked by hand" in w)
    assert "differs from doi.org in title, author" in warning and "not compared" not in warning


@pytest.mark.parametrize(("raw", "clean"), [
    ("材料$$G(t)$$的松弛行为", "材料$G(t)$的松弛行为"),
    ("Spectra at 5 cm<sup>−1</sup>$$\\hbox {cm}^{-1}$$ width", "Spectra at 5 cm−1 width"),
    ("Role of α$$\\alpha $$ relaxation", "Role of α relaxation"),
    ("Aging of gels$$G(t)$$ again", "Aging of gels$G(t)$ again"),
])
def test_only_a_repeated_formula_is_dropped(web, raw, clean):
    web["10.1007/f"] = dict(KOGA, title=raw)
    assert pr.fetch_record("10.1007/f")["title"] == clean


def test_titles_with_different_formulas_are_different_works():
    assert pr.similarity("Diffusion of ions in $H_2O$ at rest", "Diffusion of ions in $\\mathrm{D}_2\\mathrm{O}$ at rest") < 0.75
    assert pr.similarity("Diffusion of ions in $H_2O$ at rest", "Diffusion of ions in $\\mathrm{H}_{2}\\mathrm{O}$ at rest") == 1.0


def test_powers_belong_to_the_unit(ws):
    row = "| C1 | x | {} | user | message |"
    for value, text in (("10 m²", "10 m³"), ("5 m/s²", "5 m/s"), ("5 m/s", "5 m s⁻²")):
        assert "claim tag" in value_warnings(ws, row.format(value), f"It is {text} {{C1}} [@koga2012]."), (value, text)
    for value, text in (("5 m/s²", "5 m s⁻²"), ("10 m^2", "10 m²"), ("5 mg/mL", "5 mg mL⁻¹")):
        assert value_warnings(ws, row.format(value), f"It is {text} {{C1}} [@koga2012].") == "", (value, text)


def test_manual_authors_are_compared_with_their_initials(ws, web, monkeypatch):
    web["10.1039/k"] = dict(KOGA, author=[{"family": "Koga", "given": "Nobuyasu"}])
    entry = ["add-manual", str(ws), "k", "--title", KOGA["title"], "--year", "2012", "--container", "Nature", "--type", "journal-article",
             "--checked", "page", "--doi", "10.1039/k", "--author"]
    for author, same in (("Koga, Robert", False), ("Koga, N.", True), ("Koga", True)):
        assert pr.main([*entry, author]) == 0
        assert ("matches" in pr.load_refs(ws)["k"]["compared"]) is same, author

    def down(url, accept=""):
        raise pr.CannotRun("down")

    monkeypatch.setattr(pr, "fetch_json", down)
    (ws / "draft.md").write_text("[@k]\n")
    assert any("matches doi.org when it was entered" in w for w in pr.check(ws, online=True)[1])


def test_an_index_in_a_formula_is_not_a_claim_tag(ws):
    (ws / "claims.md").write_text("| C1 | n | 5 | user | message |\n")
    (ws / "draft.md").write_text("There are 5 {C1} terms in $G_{C1}(t)$ and $$G_{C9}(t)$$ [@koga2012].\n")
    assert fails(ws) == ""
    assert pr.main(["render", str(ws), "-o", str(ws / "out.md")]) == 0
    assert "There are 5 terms in $G_{C1}(t)$ and $$G_{C9}(t)$$ (Koga" in (ws / "out.md").read_text()


def test_greek_letters_tell_titles_apart_and_are_not_dropped(web):
    assert pr.similarity("Relaxation of $\\alpha$ particles in flow", "Relaxation of $\\beta$ particles in flow") < 0.75
    assert pr.similarity("Relaxation of $\\alpha$ particles in flow", "Relaxation of $\\varvec{\\alpha}$ particles in flow") == 1.0
    web["10.1007/f"] = dict(KOGA, title="Phase$$\\beta$$ transition")
    assert pr.fetch_record("10.1007/f")["title"] == "Phase$\\beta$ transition"


def test_inverse_units_in_plain_text(ws):
    row = "| C1 | x | {} | user | message |"
    for value, text in (("5 m/s²", "5 m s^-2"), ("80 kJ/mol", "80 kJ mol^-1")):
        assert value_warnings(ws, row.format(value), f"It is {text} {{C1}} [@koga2012].") == "", (value, text)
    assert "5 m s^-1" in value_warnings(ws, row.format("5 m/s²"), "It is 5 m s^-1 {C1} [@koga2012].")


def test_signs_in_a_formula_count(ws):
    assert pr.similarity("Transport of $Na^+$ through a gel", "Transport of $Na^-$ through a gel") < 0.75
    assert pr.similarity("Transport of $Na^+$ through a gel", "Transport of $\\mathrm{Na}^{+}$ through a gel") == 1.0


def test_formulas_hold_no_citations_and_may_wrap(ws):
    (ws / "claims.md").write_text("| C1 | n | 5 | user | message |\n")
    (ws / "draft.md").write_text("With 5 {C1} we get $A @B$ and $G_{C1}(t) +\nG_0$ [@koga2012].\n")
    assert fails(ws) == ""
    assert pr.main(["render", str(ws), "-o", str(ws / "out.md")]) == 0
    assert "With 5 we get $A @B$ and $G_{C1}(t) +\nG_0$ (Koga" in (ws / "out.md").read_text()


def test_every_factor_of_a_unit_counts(ws):
    row = "| C1 | x | 10 W m⁻² K⁻¹ | user | message |"
    assert "10 W m⁻²" in value_warnings(ws, row, "It is 10 W m⁻² {C1} [@koga2012].")
    assert value_warnings(ws, row, "It is 10 W m^-2 K^-1 {C1} [@koga2012].") == ""


@pytest.mark.parametrize("text", [
    "It costs $50,000 {C1} in year one [@koga2012].\nAll amounts are in US$.",
    "It costs $50,000 {C1} [@koga2012] (all amounts in US$).",
    "It costs $50,000{C1} (all amounts in US$) [@koga2012].",
])
def test_money_is_not_a_formula(ws, text):
    (ws / "claims.md").write_text("| C1 | n | 50,000 | user | message |\n")
    (ws / "draft.md").write_text(text + "\n")
    assert fails(ws) == ""
    assert pr.main(["render", str(ws), "-o", str(ws / "out.md")]) == 0
    out = (ws / "out.md").read_text()
    assert "{C1}" not in out and "[@" not in out and "$50,000" in out and "US$" in out


@pytest.mark.parametrize(("raw", "clean"), [
    ("Dynamics for $a<b$ and $c>d$", "Dynamics for $a<b$ and $c>d$"),
    ("Flow for Re&lt;Rc and Wi&gt;Wc", "Flow for Re<Rc and Wi>Wc"),
    ('<jats:title xml:lang="en">Role of <mml:math xmlns:mml=\'x\' display="inline"><mml:mi>T</mml:mi></mml:math> in<br/> gels</jats:title>', "Role of T in gels"),
])
def test_only_tags_are_stripped_from_a_title(web, raw, clean):
    web["10.1007/f"] = dict(KOGA, title=raw)
    assert pr.fetch_record("10.1007/f")["title"] == clean


def test_units_with_several_denominators(ws):
    row = "| C1 | x | {} | user | message |"
    assert "10 W/m²" in value_warnings(ws, row.format("10 W/m²/K"), "It is 10 W/m² {C1} [@koga2012].")
    for other in ("10 W m⁻² K⁻¹", "10 W/(m² K)", "10 W/(m²·K)", "10 W·m⁻²·K⁻¹"):
        assert value_warnings(ws, row.format("10 W/m²/K"), f"It is {other} {{C1}} [@koga2012].") == "", other


def test_a_citation_in_the_sentence_is_found_between_dollar_signs(ws):
    (ws / "draft.md").write_text("The $50,000 estimate follows @nobody2020 (all amounts in US$).\n")
    assert "nobody2020" in fails(ws)


def test_a_citation_after_chinese_text_is_found_between_dollar_signs(ws):
    (ws / "draft.md").write_text("预算为$50,000，依据@nobody2020估算（US$）。\n")
    assert "nobody2020" in fails(ws)


@pytest.mark.parametrize(("raw", "clean"), [
    ("Fluctuations of $<x>$ in <i>soft</i> gels", "Fluctuations of $<x>$ in soft gels"),
    ("Life of a<tex>$k$</tex>-out-of-<tex>$n$</tex> system", "Life of a$k$-out-of-$n$ system"),
    ("Phases $a$<i>or</i>$b$", "Phases $a$or$b$"),
])
def test_an_average_in_a_formula_is_not_a_tag(web, raw, clean):
    web["10.1007/f"] = dict(KOGA, title=raw)
    assert pr.fetch_record("10.1007/f")["title"] == clean


@pytest.mark.parametrize("hidden", ["[TBD: rate]", "as Smith (2020) found", "{c1}", "【待补】", "[@nobody2020]", "{C9}", "after @nobody2020"])
@pytest.mark.parametrize("sentence", ["It costs $50,000 {} (all amounts in US$).", "Paid in US$; it costs {} in all, or 7k$.", "预算为$50,000 {}（单位：US$）。"])
def test_nothing_hides_behind_a_dollar_amount(ws, sentence, hidden):
    (ws / "claims.md").write_text("| C1 | n | 50,000 | user | message |\n")
    (ws / "draft.md").write_text(sentence.format(hidden) + "\n")
    assert fails(ws) != ""


@pytest.mark.parametrize("text", ["$5 \\times 10^{C1}$", "$0.5 < G_{C1}$", "$3 k_B T_{C1}$", "$G_{C1}(t) \\text{ for old gels}$", "$E = mc_{C1}$"])
def test_formulas_that_start_with_a_number_or_hold_words_stay(ws, text):
    (ws / "draft.md").write_text(f"We use {text} here [@koga2012].\n")
    assert fails(ws) == ""
    assert pr.main(["render", str(ws), "-o", str(ws / "out.md")]) == 0
    assert text in (ws / "out.md").read_text()
