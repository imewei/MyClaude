#!/usr/bin/env python3
"""References, claims and final checks for a research-proposal workspace.

A reference enters `refs.json` only from the record its DOI resolves to, so nobody types a bibliography.
The draft cites by key, `[@koga2012]`, and marks numbers with a claim tag, `{C3}`. The text checked is `draft.md`, or
`outline.md` when `brief.md` says `Drafting: assist`, because that mode writes no draft.

    proposal.py find "<title or topic words>"                      candidate DOIs from Crossref
    proposal.py add <ws> <key> <doi | arXiv:id> --title "<title you expect>" [--read full|abstract|none]
    proposal.py add-manual <ws> <key> --title T --author "Family, Given" --year Y --container C --checked WHERE [--doi D]
    proposal.py remove <ws> <key>                                  take a reference out, for example to enter it again
    proposal.py check <ws> [--online]                              --online compares every record with its DOI again
    proposal.py render <ws> -o out.md [--style author-year|numeric] [--lang en|zh]
    proposal.py compare <before.md> <after.md>                     numbers, citations and tags survived an edit

Exit codes: 0 passed (warnings may remain), 1 a finding, 2 the check could not run (never a pass).
"""

from __future__ import annotations

import argparse
import html
import importlib.util
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

# \w matches Chinese characters, which stand next to a key or a number without a space
KEY = r"[A-Za-z][A-Za-z0-9_:-]*"
GROUP_RE = re.compile(rf"\[(@{KEY}(?:,[^;\[\]]*)?(?:;\s*@{KEY}(?:,[^;\[\]]*)?)*)\]")
NARRATIVE_RE = re.compile(rf"(?<![A-Za-z0-9_\[@;/.])@({KEY})")
TAG_RE = re.compile(r"\{(C\d+(?:,\s*C\d+)*)\}")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])[-−]?\d+(?:[.,]\d+)*")
OPEN_RE = re.compile(r"\[(?:TBD|TODO|XXX|FILL IN|待补|待填)[^\]]*\]|\bTODO\b", re.IGNORECASE)
CONFIRM_RE = re.compile(r"\[(?:TO CONFIRM|待确认)[^\]]*\]", re.IGNORECASE)
_NAME = r"[A-ZÀ-ÖØ-Þ][\w'’-]+"
_YEAR = r"(?:19|20)\d{2}[a-z]?"
TYPED_RE = re.compile(
    rf"[(;]\s*(?:e\.g\.,?\s*|see\s+)?{_NAME}(?:\s+et\s+al\.?,?|\s+(?:and|&)\s+{_NAME},?|,)\s*{_YEAR}\b"
    rf"|{_NAME}(?:\s+et\s+al\.?|\s+(?:and|&)\s+{_NAME})?\s*[(（]{_YEAR}[)）]"
    rf"|[(（][\u4e00-\u9fff]{{2,4}}等?\s*[,，]\s*{_YEAR}[)）]|[\u4e00-\u9fff]等?\s*[(（]{_YEAR}[)）]"
    r"|\[[1-9]\d{0,2}(?:\s*[-–,，]\s*[1-9]\d{0,2})*\](?![(\[])"
)
MONTHS = "January February March April May June July August September October November December Spring Summer Fall Autumn Winter"
RETRACTED_RE = re.compile(r"\W*(?:retracted|withdrawn)(?: article)?\W*[:\]]\s*", re.IGNORECASE)
STATUSES = {"cited", "computed", "estimated", "assumed", "user"}
PAUSE = 5.0  # seconds before asking again after "too many requests"
SCIENCE = {"off", "advice", "checks", "pilot"}


class CannotRun(Exception):
    """The check did not run: network, unreadable file, bad workspace. Exit 2, never a pass."""


class Refused(Exception):
    """The record contradicts what was asked for. Exit 1, nothing saved."""


def live_text(text: str) -> str:
    path = Path(__file__).resolve().parents[2] / "_research-commons/scripts/live_text.py"
    spec = importlib.util.spec_from_file_location("_proposal_live_text", path)
    if spec is None or spec.loader is None:
        raise CannotRun(f"missing {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return str(module.live_text(text))


def read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise CannotRun(f"cannot read {path}: {error}") from error


def load_refs(ws: Path) -> dict[str, dict[str, Any]]:
    path = ws / "refs.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(read(path))
    except json.JSONDecodeError as error:
        raise CannotRun(f"{path} is not valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise CannotRun(f"{path} must hold one object of key: record")
    return data


def write_refs(ws: Path, refs: dict[str, dict[str, Any]]) -> None:
    (ws / "refs.json").write_text(json.dumps(refs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def save_ref(ws: Path, key: str, record: dict[str, Any]) -> None:
    if not re.fullmatch(KEY, key):
        raise CannotRun(f"key '{key}' must start with a letter and hold letters, digits, _ : -")
    if not ws.is_dir():
        raise CannotRun(f"no workspace folder {ws}")
    refs = load_refs(ws)
    clash = next((k for k, r in refs.items() if k != key and record.get("doi") and r.get("doi") == record["doi"]), None)
    if clash:
        raise Refused(f"{record['doi']} is already saved as @{clash}")
    if key in refs and refs[key].get("doi") != record.get("doi"):
        raise Refused(f"@{key} already names another work: {refs[key].get('title')}. To replace it, remove @{key} first")
    refs[key] = record
    write_refs(ws, refs)


# --- records ---------------------------------------------------------------------------------------------------


def fetch_json(url: str, accept: str = "application/json", tries: int = 4) -> Any:
    request = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "research-proposal-refs/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 429 and tries > 1:  # a long reference list meets the rate limit
            time.sleep(PAUSE)
            return fetch_json(url, accept, tries - 1)
        if error.code == 404:
            raise Refused(f"does not exist: {url}") from error
        raise CannotRun(f"{url} answered {error.code}; check the record by hand or try later") from error
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        raise CannotRun(f"{url}: {error}") from error


def normalize_doi(text: str) -> str:
    text = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", text.strip(), flags=re.IGNORECASE)
    arxiv = re.fullmatch(r"(?:arxiv:|https?://arxiv\.org/abs/)(\S+?)(?:v\d+)?", text, flags=re.IGNORECASE)
    return f"10.48550/arXiv.{arxiv[1]}" if arxiv else text


def plain(value: Any) -> str:
    value = value[0] if isinstance(value, list) and value else value
    text = re.sub(r"\$\$.*?\$\$", "", re.sub(r"<[^>]+>", "", str(value or "")))  # some titles repeat a formula as LaTeX
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def fetch_record(doi: str) -> dict[str, Any]:
    doi = normalize_doi(doi)
    if not re.match(r"10\.\d{4,9}/\S+$", doi):
        raise Refused(f"'{doi}' is not a DOI or arXiv id")
    raw = fetch_json("https://doi.org/" + urllib.parse.quote(doi, safe="/"), "application/vnd.citationstyles.csl+json")
    printed = raw.get("published-print") or (raw.get("journal-issue") or {}).get("published-print")
    # "issued" is the online-first date; next to a volume and pages the year must be the issue's
    parts = ((printed if raw.get("volume") and printed else raw.get("issued")) or {}).get("date-parts") or [[None]]
    host = "arXiv" if "arxiv" in doi.lower() else "SSRN" if doi.startswith("10.2139/ssrn") else plain(((raw.get("institution") or [{}])[0]).get("name"))
    names = [
        {"family": plain(a.get("family") or a.get("literal") or a.get("name")), "given": plain(a.get("given"))}
        for a in raw.get("author") or raw.get("editor") or []
    ]
    record = {
        "doi": doi.lower(),
        "title": plain(raw.get("title")),
        "author": names,
        "year": parts[0][0] if parts and parts[0] else None,
        "type": plain(raw.get("type")),
        "container": plain(raw.get("container-title")) or host or plain(raw.get("publisher")),
        "volume": plain(raw.get("volume")),
        "issue": plain(raw.get("issue")),
        "page": plain(raw.get("page") or raw.get("article-number")),
        "notices": sorted({f"{plain(u.get('type'))} {plain(u.get('DOI'))}".strip() for u in raw.get("updated-by") or []} - {""}),
        "source": "doi.org",
    }
    if not (record["title"] and record["author"] and record["year"]):
        raise CannotRun(f"the record of {doi} has no title, author or year: check it by hand, then use add-manual")
    return record


def is_retracted(record: dict[str, Any]) -> bool:
    notices = {n.lower().split(" ")[0] for n in record.get("notices", [])}
    return bool(notices & {"retraction", "withdrawal", "removal"}) or bool(RETRACTED_RE.match(str(record.get("title"))))


def similarity(a: str, b: str) -> float:
    left, right = (re.sub(r"[\W_]+", " ", t.lower()).strip() for t in (a, b))
    if len(left) > 15 and (right.startswith(left) or left.startswith(right) and len(right) > 15):
        return 1.0  # a subtitle left out on one side
    return SequenceMatcher(None, left, right).ratio()


def first_author(record: dict[str, Any]) -> str:
    return str(record["author"][0]["family"]) if record.get("author") else "?"


def summary(record: dict[str, Any]) -> str:
    return f"{first_author(record)} {record.get('year')}, \"{record.get('title')}\", {record.get('container')}, {record.get('doi') or 'no DOI'}"


def cmd_find(args: argparse.Namespace) -> int:
    kinds = ["journal-article", "proceedings-article", "book", "monograph", "book-chapter", "posted-content", "dissertation", "report"]
    query = urllib.parse.urlencode({"query.bibliographic": args.words, "rows": 8, "filter": ",".join(f"type:{k}" for k in kinds)})
    items = fetch_json(f"https://api.crossref.org/works?{query}")["message"]["items"]
    for item in items:
        author = plain((item.get("author") or [{}])[0].get("family")) or "?"
        year = ((item.get("issued") or {}).get("date-parts") or [[None]])[0][0]
        print(f"{item['DOI']}  {author} {year}  {plain(item.get('title'))}  ({plain(item.get('container-title'))})")
    print("Candidates only: open the work before citing it. arXiv preprints are not in this index.")
    return 0 if items else 1


def cmd_add(args: argparse.Namespace) -> int:
    record = fetch_record(args.doi)
    score = similarity(args.title, RETRACTED_RE.sub("", record["title"]))
    if score < 0.75:
        raise Refused(f"this DOI is another work: {summary(record)}. Expected \"{args.title}\"")
    if is_retracted(record):
        raise Refused(f"retracted: {summary(record)}")
    record["read"] = args.read
    save_ref(args.workspace, args.key, record)
    note = f"  NOTICES: {', '.join(record['notices'])}" if record["notices"] else ""
    print(f"saved @{args.key}: {summary(record)}{note}")
    return 0


def cmd_remove(args: argparse.Namespace) -> int:
    refs = load_refs(args.workspace)
    if args.key not in refs:
        raise CannotRun(f"no @{args.key} in {args.workspace / 'refs.json'}")
    print(f"removed @{args.key}: {summary(refs.pop(args.key))}")
    write_refs(args.workspace, refs)
    return 0


def cmd_add_manual(args: argparse.Namespace) -> int:
    doi = normalize_doi(args.doi).lower() if args.doi else ""
    compared = ""
    if doi:
        try:
            found = fetch_record(doi)
        except CannotRun as error:
            compared = "DOI record not compared, it could not be read"
            print(f"DOI record not compared: {error}")
        else:
            if is_retracted(found):
                raise Refused(f"retracted: {summary(found)}")
            who = "; ".join(f"{a['family']}, {a['given']}" for a in found["author"])
            typed = {"title": args.title, "author": [a.partition(",")[0].strip() for a in args.author], "year": args.year}
            there = {"title": found["title"], "author": [a["family"] for a in found["author"]], "year": found["year"]}
            differs = [k for k in typed if (similarity(typed[k], there[k]) < 0.75 if k == "title" else typed[k] != there[k])]
            compared = f"differs from doi.org in {', '.join(differs)}" if differs else "matches doi.org"
            print(f"{compared}. doi.org has: {summary(found)}\n  authors there: {who}")
    names = []
    for author in args.author:
        family, _, given = author.partition(",")
        names.append({"family": family.strip(), "given": given.strip()})
    record = {
        "doi": doi, "title": args.title, "author": names, "year": args.year, "type": args.type, "container": args.container,
        "volume": args.volume, "issue": args.issue, "page": args.page, "notices": [], "source": "manual",
        "checked": args.checked, "compared": compared, "read": args.read,
    }
    save_ref(args.workspace, args.key, record)
    print(f"saved @{args.key} from a manual check ({args.checked}); it stays on the list the user must confirm")
    return 0


# --- checks ----------------------------------------------------------------------------------------------------


def cited_keys(text: str) -> list[str]:
    """Keys in order of first use."""
    found = [(m.start() + n.start(), n[1]) for m in GROUP_RE.finditer(text) for n in re.finditer(rf"@({KEY})", m[1])]
    found += [(m.start(), m[1]) for m in NARRATIVE_RE.finditer(GROUP_RE.sub(lambda m: " " * len(m[0]), text))]
    return list(dict.fromkeys(key for _, key in sorted(found)))


def table_rows(text: str, prefix: str) -> dict[str, list[str]]:
    rows: dict[str, list[str]] = {}
    for line in live_text(text).splitlines():
        cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        if re.fullmatch(rf"{prefix}\d+", cells[0]):
            if cells[0] in rows:
                raise CannotRun(f"{cells[0]} appears twice")
            rows[cells[0]] = cells
    return rows


def check_claims(ws: Path, draft: str, refs: dict[str, dict[str, Any]]) -> list[str]:
    path = ws / "claims.md"
    rows = table_rows(read(path), "C") if path.exists() else {}
    fails = []
    used = {tag for m in TAG_RE.finditer(draft) for tag in re.split(r",\s*", m[1])}
    fails += [f"tag {{{tag}}} has no row in claims.md" for tag in sorted(used - rows.keys(), key=lambda t: int(t[1:]))]
    for tag, cells in rows.items():
        if tag not in used:
            continue
        if len(cells) != 5:
            fails.append(f"claims.md {tag}: needs 5 columns (id, claim, value, status, source)")
            continue
        status, source = cells[3].lower(), cells[4]
        if status not in STATUSES:
            fails.append(f"claims.md {tag}: status '{cells[3]}' is not one of {', '.join(sorted(STATUSES))}")
        elif not source:
            fails.append(f"claims.md {tag}: no source or basis")
        elif status == "cited":
            keys = re.findall(rf"@({KEY})", source)
            if not keys:
                fails.append(f"claims.md {tag}: 'cited' needs an @key")
            for key in keys:
                if key not in refs:
                    fails.append(f"claims.md {tag}: @{key} is not in refs.json")
                elif refs[key].get("read") not in ("full", "abstract"):
                    fails.append(f"claims.md {tag}: @{key} was never read (read: {refs[key].get('read')}), so it cannot back a number")
        elif status == "computed":
            file = re.split(r"[\s,;，；（]", source)[0].strip("`")
            if not (ws / file).resolve().is_relative_to(ws.resolve()) or not (ws / file).is_file():
                fails.append(f"claims.md {tag}: 'computed' needs the script or output in the workspace, found no '{file}'")
    return fails


def brief_line(ws: Path, name: str) -> re.Match[str] | None:
    """`Name: value rest`, also as a list item or in bold."""
    pattern = rf"^[ \t>*-]*{name}:[ \t*]*(\w+)[ \t*]*(.*)$"
    return re.search(pattern, live_text(read(ws / "brief.md")), re.MULTILINE | re.IGNORECASE)


def is_assist(ws: Path) -> bool:
    match = brief_line(ws, "Drafting")
    return bool(match and match[1].lower() == "assist")


def text_file(ws: Path) -> Path:
    return ws / ("outline.md" if is_assist(ws) else "draft.md")


def check_science(ws: Path) -> tuple[list[str], list[str]]:
    match = brief_line(ws, "Science review")
    if not match or match[1].lower() not in SCIENCE:
        return [f"brief.md needs a line 'Science review: {' | '.join(sorted(SCIENCE))}' (off needs a reason)"], []
    if match[1].lower() == "off":
        return ([] if match[2].strip(" ()-:,.") else ["brief.md: 'Science review: off' needs a reason"]), []
    if not list((ws / "science").glob("r*-*.md")):
        return [f"Science review is '{match[1]}' but science/ holds no reply (r1-<agent>.md)"], []
    path = ws / "science/issues.md"
    if not path.exists():
        return ["science/issues.md is missing: list every objection, or write that there were none"], []
    fails, warns = [], []
    for issue, cells in table_rows(read(path), "S").items():
        if len(cells) != 5:
            fails.append(f"issues.md {issue}: needs 5 columns (id, severity, raised by, objection, resolution)")
        elif is_assist(ws) and cells[4].lower().startswith("applicant:"):
            warns.append(f"issues.md {issue}: the applicant decides ({cells[1]}): {cells[3][:90]}")
        elif not cells[4] or re.match(r"open|applicant", cells[4], re.IGNORECASE):
            blocks = cells[1].lower() == "blocker"
            (fails if blocks else warns).append(f"issues.md {issue}: open {cells[1]} from {cells[2]}: {cells[3][:90]}")
    return fails, warns


def check(ws: Path, online: bool = False) -> tuple[list[str], list[str]]:
    source = text_file(ws)
    draft, refs = live_text(read(source)), load_refs(ws)
    cited = cited_keys(draft)
    fails = [f"@{key} is cited but not in refs.json" for key in cited if key not in refs]
    warns: list[str] = []
    prose = re.sub(r"\$\$.*?\$\$|\$[^$\n]+\$", lambda m: re.sub(r"[^\n]", " ", m[0]), draft, flags=re.DOTALL)
    for number, line in enumerate(prose.splitlines(), 1):
        for hit in TYPED_RE.finditer(line):
            if not re.search(rf"\b(?:{MONTHS.replace(' ', '|')})\b", hit[0]):
                fails.append(f"{source.name}:{number}: typed citation '{hit[0].strip()}'; cite by key so the record is checked")
        fails += [f"{source.name}:{number}: unfinished '{hit[0]}'" for hit in OPEN_RE.finditer(line)]
        warns += [f"{source.name}:{number}: for the user, {hit[0]}" for hit in CONFIRM_RE.finditer(line)]
        if re.match(r"#{1,6}\s+(?:\d+[.、]?\s*)?(?:references|bibliography|参考文献)\s*$", line, re.IGNORECASE):
            fails.append(f"{source.name}:{number}: typed reference list; delete it, render writes the list")
    for key in (k for k in cited if k in refs):
        record = refs[key]
        if is_retracted(record):
            fails.append(f"@{key} is retracted")
        if record.get("source") != "doi.org":
            if not record.get("checked"):
                fails.append(f"@{key} has no DOI record and does not say where it was checked")
            note = f"; {record['compared']}" if record.get("compared") else ""
            warns.append(f"@{key} was checked by hand ({record.get('checked')}{note}): the user confirms it")
        elif online:
            try:
                now = fetch_record(record["doi"])
            except Refused as error:
                fails.append(f"@{key}: {error}")
                continue
            fails += [f"@{key}: {field} is '{record.get(field)}' here, '{now[field]}' at doi.org"
                      for field in ("title", "author", "year", "container") if record.get(field) != now[field]]
            if is_retracted(now) and not is_retracted(record):
                fails.append(f"@{key} has been retracted")
        if record.get("read") not in ("full", "abstract"):
            warns.append(f"@{key} was cited without reading even its abstract")
        if record.get("type") == "journal-article" and not record.get("page"):
            warns.append(f"@{key} has no page or article number: look it up, a reader checking the list will miss it")
        warns += [f"@{key} carries a notice: {n}" for n in record.get("notices", []) if n]
    fails += check_claims(ws, draft, refs)
    science_fails, science_warns = check_science(ws)
    return fails + science_fails, warns + science_warns


def report(fails: list[str], warns: list[str]) -> int:
    for line in fails:
        print(f"FAIL {line}")
    for line in warns:
        print(f"WARN {line}")
    print(f"{len(fails)} failure(s), {len(warns)} warning(s)")
    return 1 if fails else 0


def cmd_check(args: argparse.Namespace) -> int:
    code = report(*check(args.workspace, args.online))
    if not args.online:
        print("offline check: run with --online before delivery")
    return code


# --- render ----------------------------------------------------------------------------------------------------


def is_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def initials(given: str) -> list[str]:
    return [p[0].upper() for p in re.split(r"[\s.\-]+", given) if p]


def label(record: dict[str, Any]) -> str:
    names = [a["family"] + (a["given"] if is_cjk(a["family"]) else "") for a in record["author"]]
    if is_cjk(names[0]):
        return names[0] + ("等" if len(names) > 1 else "")
    return names[0] if len(names) == 1 else f"{names[0]} and {names[1]}" if len(names) == 2 else f"{names[0]} et al."


def year_suffixes(keys: list[str], refs: dict[str, dict[str, Any]]) -> dict[str, str]:
    groups: dict[tuple[str, Any], list[str]] = {}
    for key in keys:
        groups.setdefault((label(refs[key]), refs[key]["year"]), []).append(key)
    return {k: chr(97 + i) if len(g) > 1 else "" for g in groups.values() for i, k in enumerate(sorted(g, key=lambda k: refs[k]["title"]))}


def entry_author_year(record: dict[str, Any], suffix: str) -> str:
    names = [a["family"] + a["given"] if is_cjk(a["family"]) else ", ".join(filter(None, [a["family"], " ".join(f"{i}." for i in initials(a["given"]))]))
             for a in record["author"]]
    who = ", ".join(names[:10]) + (", et al." if len(names) > 10 else "")
    place = record["container"] + (f", {record['volume']}" if record["volume"] else "") + (f"({record['issue']})" if record["issue"] else "")
    place += f", {record['page']}" if record["page"] else ""
    link = f" https://doi.org/{record['doi']}" if record["doi"] else ""
    return f"{who} ({record['year']}{suffix}). {record['title'].rstrip('.')}. {place}.{link}"


def entry_gbt(record: dict[str, Any]) -> str:
    names = [a["family"] + a["given"] if is_cjk(a["family"]) else " ".join(filter(None, [a["family"].upper(), " ".join(initials(a["given"]))]))
             for a in record["author"]]
    who = ", ".join(names[:3]) + ((", 等" if is_cjk(names[0]) else ", et al") if len(names) > 3 else "")
    kind = record["type"]
    code = ("EB/OL" if record["container"] == "arXiv" or kind == "posted-content" else "D" if "thesis" in kind or "dissertation" in kind
            else "C" if "proceedings" in kind or "conference" in kind else "M" if "book" in kind else "R" if "report" in kind else "J")
    place = f"{record['container']}, {record['year']}" + (f", {record['volume']}" if record["volume"] else "")
    place += (f"({record['issue']})" if record["issue"] else "") + (f": {record['page']}" if record["page"] else "")
    link = f" DOI:{record['doi']}." if record["doi"] else ""
    return f"{who}. {record['title'].rstrip('.')}[{code}]. {place}.{link}"


def number_ranges(numbers: list[int]) -> str:
    runs: list[list[int]] = []
    for n in sorted(set(numbers)):
        if runs and n == runs[-1][-1] + 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    return ", ".join(str(r[0]) if len(r) == 1 else f"{r[0]}, {r[1]}" if len(r) == 2 else f"{r[0]}-{r[-1]}" for r in runs)


def render(draft: str, refs: dict[str, dict[str, Any]], style: str, lang: str) -> str:
    draft = TAG_RE.sub("", re.sub(r"[ \t]*" + TAG_RE.pattern, "", draft))
    draft = re.sub(r"(?s)<!--.*?-->\n?", "", draft)
    keys = cited_keys(draft)
    order, suffix = {k: i for i, k in enumerate(keys, 1)}, year_suffixes(keys, refs)

    def group(match: re.Match[str]) -> str:
        parts = [re.fullmatch(rf"\s*@({KEY})(?:,\s*(.*))?", p) for p in match[1].split(";")]
        items = [(p[1], (p[2] or "").strip()) for p in parts if p]
        if style == "numeric":
            if any(loc for _, loc in items):
                return "".join(f"[{order[k]}{', ' + loc if loc else ''}]" for k, loc in items)
            return f"[{number_ranges([order[k] for k, _ in items])}]"
        items.sort(key=lambda item: (refs[item[0]]["year"], label(refs[item[0]])))
        return "(" + "; ".join(f"{label(refs[k])}, {refs[k]['year']}{suffix[k]}{', ' + loc if loc else ''}" for k, loc in items) + ")"

    def narrative(match: re.Match[str]) -> str:
        record, name = refs[match[1]], label(refs[match[1]])
        if lang == "zh":
            name = name.replace(" et al.", "等").replace(" and ", "和")
        return f"{name} [{order[match[1]]}]" if style == "numeric" else f"{name} ({record['year']}{suffix[match[1]]})"

    body = NARRATIVE_RE.sub(narrative, GROUP_RE.sub(group, draft)).rstrip()
    if not keys:
        return body + "\n"
    if style == "numeric":
        entries = [f"[{order[k]}] {entry_gbt(refs[k])}" for k in keys]
    else:
        entries = [entry_author_year(refs[k], suffix[k]) for k in sorted(keys, key=lambda k: (label(refs[k]).lower(), refs[k]["year"], suffix[k]))]
    return f"{body}\n\n## {'参考文献' if lang == 'zh' else 'References'}\n\n" + "\n\n".join(entries) + "\n"


def cmd_render(args: argparse.Namespace) -> int:
    code = report(*check(args.workspace, args.online))
    if code:
        print("not rendered: fix the failures first")
        return code
    text = render(read(text_file(args.workspace)), load_refs(args.workspace), args.style, args.lang)
    args.output.write_text(text, encoding="utf-8")
    body = text.rsplit("\n## 参考文献\n" if args.lang == "zh" else "\n## References\n", 1)[0]
    size = len(re.findall(r"[\u4e00-\u9fff]", body)) if args.lang == "zh" else len(body.split())
    print(f"wrote {args.output} ({size} {'Chinese characters' if args.lang == 'zh' else 'words'} without the reference list)")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    before, after = read(args.before), read(args.after)
    fails = []
    for name, get in (
        ("citation", lambda t: Counter(re.findall(rf"@{KEY}", t))),
        ("claim tag", lambda t: Counter(tag for m in TAG_RE.finditer(t) for tag in re.split(r",\s*", m[1]))),
        ("number", lambda t: Counter(NUMBER_RE.findall(re.sub(rf"@{KEY}", "", TAG_RE.sub("", t))))),
        ("open flag", lambda t: Counter(CONFIRM_RE.findall(t))),
    ):
        old, new = get(before), get(after)
        fails += [f"{name} lost: {k}" for k in (old - new)] + [f"{name} added: {k}" for k in (new - old)]
    return report(fails, [])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("find")
    p.add_argument("words")
    p.set_defaults(run=cmd_find)
    p = commands.add_parser("add")
    p.add_argument("workspace", type=Path)
    p.add_argument("key")
    p.add_argument("doi")
    p.add_argument("--title", required=True, help="the title you expect; a DOI of another work is refused")
    p.add_argument("--read", choices=("full", "abstract", "none"), default="none", help="what you opened yourself")
    p.set_defaults(run=cmd_add)
    p = commands.add_parser("add-manual", help="a source without a usable DOI record: book, thesis, Chinese article, standard")
    p.add_argument("workspace", type=Path)
    p.add_argument("key")
    for name in ("--title", "--container", "--checked"):
        p.add_argument(name, required=True)
    p.add_argument("--author", action="append", required=True, help='"Family, Given"; repeat for each author')
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--type", required=True, help="book, thesis, report, journal-article, proceedings-article, posted-content (preprint)")
    p.add_argument("--doi", default="", help="a DOI whose record is blocked, incomplete or in another language; one doi.org does not know is refused: leave it out and say so in --checked")
    for name in ("--volume", "--issue", "--page"):
        p.add_argument(name, default="")
    p.add_argument("--read", choices=("full", "abstract", "none"), default="none")
    p.set_defaults(run=cmd_add_manual)
    p = commands.add_parser("remove")
    p.add_argument("workspace", type=Path)
    p.add_argument("key")
    p.set_defaults(run=cmd_remove)
    p = commands.add_parser("check")
    p.add_argument("workspace", type=Path)
    p.add_argument("--online", action="store_true")
    p.set_defaults(run=cmd_check)
    p = commands.add_parser("render")
    p.add_argument("workspace", type=Path)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--style", choices=("author-year", "numeric"), default="author-year")
    p.add_argument("--lang", choices=("en", "zh"), default="en")
    p.add_argument("--online", action="store_true")
    p.set_defaults(run=cmd_render)
    p = commands.add_parser("compare")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.set_defaults(run=cmd_compare)
    args = parser.parse_args(argv)
    try:
        return int(args.run(args))
    except Refused as error:
        print(f"REFUSED {error}")
        return 1
    except CannotRun as error:
        print(f"NOT CHECKED {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
