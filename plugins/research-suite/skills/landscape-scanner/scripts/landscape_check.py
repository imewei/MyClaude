#!/usr/bin/env python3
"""
landscape_check.py
Structural check of a Stage 4 `04_landscape.md` (two-pass literature).

Checks:
- the prescribed headings, matched exactly (Search log, Pass A: orientation,
  Pass B: adversarial novelty, Sources, Weakest assumption);
- Search log has a `Search tool:` line, a `Window:` line (no year cap is
  imposed; a window under ten years with no foundational annotation, such as
  `2024-2026` or `last 3 years`, is flagged), at least one search string and,
  when a search ran, a `Foundational:` record whose span (the text before the
  backticked query) reaches back 10 years before the window, or states
  `field begins YYYY; earliest work searched YYYY` (0 to 2 years after the start,
  inside the Window, no year past its end),
  plus the query run (and no such line when search was unavailable);
- Pass A has the terminology map, frameworks and baselines sections, each
  entry carrying a locator or the word `unverified`;
- Pass B lists `Shortlist: C1, C2, ...` and has exactly those 3 to 5 unique
  `### C<n>` blocks, each with a verdict in
  {SOLVED, PARTIAL, OPEN, UNCLEAR}, a closest-work table whose rows carry a
  locator or `unverified`, a gap type from the seven-type list, a
  non-trivial `Why consequential.` line and an evidence-against line;
- when the search tool is `UNVERIFIED: search unavailable`, every verdict
  must be UNCLEAR and no URL, DOI or arXiv locator may appear anywhere (the
  strings are scheduled, nothing was found, so there is no source list);
- every source has a locator or `unverified`, source numbers are unique and
  written `N.` (an unindented row starting with a digit that is not `N. ` is flagged); there is no cap on the count;
- no unfilled `[placeholder]` left from the template;
- the shared `## Weakest assumption` block (via _research-commons/scripts/uncertainty.py).

Declarations are read from live text (HTML comments and fenced examples blanked, via
_research-commons/scripts/live_text.py), including the 03 card ids. Source numbers are
plain integers and `Read past the abstract:` may cite only listed numbers.

Exactly one: each required heading, the Search tool, Window, Foundational and Shortlist
lines, each Pass A subheading, each per-candidate field and the Read-past-abstract line
appear once; a conflicting duplicate is a finding, never silently ignored.

Stage 3 link (required on the command line): every id on the Shortlist and in the Pass B
blocks must be a `### C<n>:` card in 03_candidates.md.

Usage:
    python landscape_check.py --candidates path/to/03_candidates.md path/to/04_landscape.md
Exit codes: 0 pass, 1 findings, 2 usage or unreadable file.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

VERDICTS = ("SOLVED", "PARTIAL", "OPEN", "UNCLEAR")
ELIGIBLE_VERDICTS = ("PARTIAL", "OPEN")  # may be ranked primary or backup; UNCLEAR means retry the search
GAP_TYPES = ("Empirical", "Theoretical", "Methodological", "Mechanistic",
             "Generalization", "Integration", "Translational")
REQUIRED_HEADINGS = ("Search log", "Pass A: orientation", "Pass B: adversarial novelty", "Sources",
                     "Weakest assumption")
PASS_A_SUBS = ("Terminology map", "Frameworks and controversies", "Standard evaluation methods and baselines")
LOCATOR_RE = re.compile(r"(10\.\d{4,9}/\S+|https?://\S+|arxiv:\s*\d{4}\.\d{4,5})", re.IGNORECASE)
CID_RE = re.compile(r"\bC\d+\b")
PLACEHOLDER_RE = re.compile(r"\[[A-Za-z][^\]\n]*\](?!\()")
WEAK_RE = re.compile(r"^(no one|nobody|no prior|no previous|no existing|there is no|there are no|"
                     r"not (yet )?(been )?(done|studied|explored|investigated)|absence of|lack of)", re.IGNORECASE)
REASON_RE = re.compile(r"\b(because|since|so that|which|limits?|blocks?|prevents?|determines?|"
                       r"changes?|affects?|decides?|costs?|enables?|needed to|matters?)\b", re.IGNORECASE)
RECENT_ONLY_RE = re.compile(r"last\s+\d+(\s*(-|to)\s*\d+)?\s+years?", re.IGNORECASE)
YEAR_RE = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")
MIN_SPAN_YEARS = 10  # shortcut: fixed threshold for "recent-only", raise it for fast-moving fields


def _live_module():  # shared with every research-spark checker; see _research-commons/scripts/live_text.py
    path = Path(__file__).resolve().parents[2] / "_research-commons" / "scripts" / "live_text.py"
    spec = importlib.util.spec_from_file_location("_spark_live_text", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def live(text: str) -> str:
    """Text with HTML comments and fenced examples blanked, so only real declarations count."""
    return str(_live_module().live_text(text))


def unterminated(text: str) -> list[str]:
    return list(_live_module().unterminated(text))


def section(text: str, heading: str) -> str:
    m = re.search(rf"^##[ \t]+{re.escape(heading)}[ \t]*\n(.*?)(?=^##\s|\Z)", text, re.DOTALL | re.MULTILINE)
    return m.group(1) if m else ""


def table_rows(body: str) -> list[list[str]]:
    """Data rows (header and separator dropped) of the first pipe table in body."""
    rows = [ln.strip() for ln in body.splitlines() if ln.strip().startswith("|")]
    rows = [r for r in rows if not re.match(r"^\|[\s:|-]+\|?$", r)]
    return [[c.strip() for c in r.strip("|").split("|")] for r in rows[1:]]


def fields(block: str, name: str) -> list[str]:
    """Every `**name.**` field body in block."""
    return [m.group(1).strip() for m in re.finditer(
        rf"\*\*{re.escape(name)}\.\*\*(.*?)(?=^\*\*[^*\n]+\.\*\*|^###\s|\Z)", block, re.DOTALL | re.MULTILINE)]


def field(block: str, name: str) -> str:
    f = fields(block, name)
    return f[0] if f else ""


def once(body: str, pattern: str, label: str, problems: list[str]) -> re.Match[str] | None:
    """The single line matching pattern; more than one is a finding (conflicting duplicates must not be ignored)."""
    ms = list(re.finditer(pattern, body, re.MULTILINE))
    if len(ms) > 1:
        problems.append(f"{label} appears more than once; keep exactly one")
    return ms[0] if ms else None


def heading_once(text: str, heading: str, level: str, problems: list[str]) -> None:
    n = len(re.findall(rf"^{level}[ \t]+{re.escape(heading)}[ \t]*$", text, re.MULTILINE))
    if n > 1:
        problems.append(f"'{level} {heading}' appears more than once; keep exactly one")


def has_locator(cell: str) -> bool:
    return bool(LOCATOR_RE.search(cell)) or "unverified" in cell.lower()


def _verdict(v: str) -> str:
    word = v.split()[0].upper().strip(".,;:") if v.split() else ""
    return word if word in VERDICTS and "|" not in v and "[" not in v else ""


TOOL_RE = r"^\s*[-*]?\s*Search tool:\s*(.*)$"
SHORTLIST_RE = r"^\s*[-*]?\s*Shortlist:[ \t]*(.*)$"


def _tool_unavailable(text: str) -> bool:
    tools = re.findall(TOOL_RE, section(text, "Search log"), re.MULTILINE)
    return any("search unavailable" in t.lower() and not PLACEHOLDER_RE.search(t) for t in tools)


def search_unavailable(text: str) -> bool:
    """True if any Search tool line, or the Sources marker, records that search was unavailable."""
    text = live(text)
    return _tool_unavailable(text) or bool(
        re.search(r"^\s*none:\s*search unavailable", section(text, "Sources"), re.IGNORECASE | re.MULTILINE))


def landscape_facts(text: str) -> tuple[list[str], dict[str, str], list[str]]:
    """(Shortlist ids, {candidate id: verdict or ''}, findings) from a 04_landscape.md.

    A duplicated Shortlist line, a candidate block or a Verdict field that appears twice yields no value (an empty
    list or '') plus a finding, so callers never act on the first of two conflicting declarations.
    """
    text = live(text)
    problems: list[str] = []
    pb = section(text, "Pass B: adversarial novelty")
    sls = re.findall(SHORTLIST_RE, pb, re.MULTILINE)
    if len(sls) > 1:
        problems.append("Pass B: 'Shortlist:' appears more than once; keep exactly one")
    shortlist = CID_RE.findall(sls[0]) if len(sls) == 1 else []
    verdicts: dict[str, str] = {}
    for b in re.split(r"^###\s+", pb, flags=re.MULTILINE)[1:]:
        m = re.match(r"C\d+\b", b)
        if not m:
            continue
        cid, n = m.group(0), len(fields(b, "Verdict"))
        if n > 1:
            problems.append(f"{cid}: '**Verdict.**' appears more than once; keep exactly one")
        if cid in verdicts:
            problems.append(f"Pass B: candidate {cid} appears in more than one block")
            verdicts[cid] = ""
        else:
            verdicts[cid] = _verdict(field(b, "Verdict")) if n == 1 else ""
    return shortlist, verdicts, problems


def _uncertainty_problems(text: str) -> list[str]:
    path = Path(__file__).resolve().parents[2] / "_research-commons" / "scripts" / "uncertainty.py"
    if not path.is_file():
        return [f"cannot find shared uncertainty checker at {path}"]
    spec = importlib.util.spec_from_file_location("_spark_uncertainty", path)
    if spec is None or spec.loader is None:
        return [f"cannot load {path}"]
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.check_block(text))


def _check_pass_a(text: str, problems: list[str]) -> None:
    pa = section(text, "Pass A: orientation")
    for sub in PASS_A_SUBS:
        heading_once(pa, sub, "###", problems)
        m = re.search(rf"^###[ \t]+{re.escape(sub)}[ \t]*\n(.*?)(?=^###\s|\Z)", pa, re.DOTALL | re.MULTILINE)
        if not m:
            problems.append(f"Pass A: missing '### {sub}'")
            continue
        body = m.group(1)
        if sub == "Frameworks and controversies":
            bullets = [ln for ln in body.splitlines() if re.match(r"\s*[-*]\s+\S", ln)]
            if not bullets:
                problems.append(f"Pass A: '{sub}' has no bullets")
            for b in bullets:
                if not has_locator(b):
                    problems.append(f"Pass A: framework or controversy without locator or 'unverified': {b.strip()[:60]}")
            continue
        rows = table_rows(body)
        if not rows and "none found" not in body.lower():
            problems.append(f"Pass A: '{sub}' has no rows (write 'none found' with the search that shows it)")
        for r in rows:
            if not has_locator(r[-1]):
                problems.append(f"Pass A: '{sub}' row without locator or 'unverified': {r[0][:50]}")


def _check_pass_b(text: str, unavailable: bool, shortlist: list[str], problems: list[str]) -> None:
    pb = section(text, "Pass B: adversarial novelty")
    blocks = [b for b in re.split(r"^###\s+", pb, flags=re.MULTILINE)[1:] if re.match(r"C\d+\b", b)]
    if not 3 <= len(blocks) <= 5:
        problems.append(f"Pass B: expected 3 to 5 '### C<n>' blocks, found {len(blocks)}")
    ids = [re.match(r"C\d+", b).group(0) for b in blocks]  # type: ignore[union-attr]
    n_lines = len(re.findall(SHORTLIST_RE, pb, re.MULTILINE))
    if n_lines == 0 or (n_lines == 1 and not shortlist):
        problems.append("Pass B: missing 'Shortlist: C1, C2, ...' line naming the candidates from 03_candidates.md")
    elif shortlist:  # a duplicated Shortlist line is reported by landscape_facts and yields no ids
        if len(set(shortlist)) != len(shortlist):
            problems.append("Pass B: Shortlist repeats a candidate id")
        if set(shortlist) != set(ids):
            problems.append(f"Pass B: Shortlist {sorted(set(shortlist))} does not match the blocks {sorted(set(ids))}")

    def one(b: str, cid: str, name: str) -> str:
        vals = fields(b, name)
        if len(vals) > 1:
            problems.append(f"{cid}: '**{name}.**' appears more than once; keep exactly one")
        return vals[0] if vals else ""

    for b, cid in zip(blocks, ids):
        v = one(b, cid, "Verdict")
        verdict = _verdict(v)
        if not verdict:
            problems.append(f"{cid}: verdict must be one of {list(VERDICTS)}, got '{v[:30] or 'nothing'}'")
        elif unavailable and verdict != "UNCLEAR":
            problems.append(f"{cid}: search was unavailable, so the only honest verdict is UNCLEAR")
        rows = table_rows(one(b, cid, "Closest work"))
        if not rows and not unavailable:
            problems.append(f"{cid}: closest-work table has no rows")
        for r in rows:
            if r[0].lower().startswith("none"):
                continue
            if len(r) < 4 or not has_locator(r[1]):
                problems.append(f"{cid}: closest work without locator or 'unverified': {r[0][:50]}")
        g = one(b, cid, "Gap type")
        gap = g.split()[0].strip(".,;:") if g.split() else ""
        if gap.capitalize() not in GAP_TYPES or "|" in g or "[" in g:
            problems.append(f"{cid}: gap type must be one of {list(GAP_TYPES)}, got '{g[:30] or 'nothing'}'")
        why = one(b, cid, "Why consequential")
        if len(why.split()) < 6 or (WEAK_RE.match(why) and not REASON_RE.search(why)):
            problems.append(f"{cid}: 'Why consequential' must give a reason the gap matters, not only that nothing exists")
        if not one(b, cid, "Evidence against novelty, assumptions or feasibility"):
            problems.append(f"{cid}: missing evidence against novelty, assumptions or feasibility (write 'none found' with the search)")


def _foundational_problems(rec: str | None, window: str) -> list[str]:
    """Split the record into span and query; the span, not the query, must reach back far enough.

    Either the span's earliest year is >= MIN_SPAN_YEARS before the window's end, or a young field says
    `field begins YYYY; earliest work searched YYYY` with the earliest searched year 0 to 2 years after the start,
    the Window starting no later than that year, and no year later than the Window's end.
    The Window is the overall span of all searches: in the ordinary form it must also start no later than the
    span's earliest year (`pre-YYYY` / `before YYYY` mean searched back to YYYY).
    """
    hint = ("'- Foundational: <older span, for example pre-2000> via `<query>`' or, for a young field, "
            "'- Foundational: field begins YYYY; earliest work searched YYYY via `<query>`'")
    if rec is None or PLACEHOLDER_RE.search(rec):
        return [f"Search log: a search ran, so add the exact line {hint}"]
    q = re.search(r'`[^`\n]+`|"[^"\n]+"', rec)
    span = rec[:q.start()] if q else rec
    problems = []
    if not q:
        problems.append(f"Search log: 'Foundational:' needs the query that was run, in backticks or quotes, as in {hint}")
    if re.search(r"\b(not run|never|not performed|skipped|n/a)\b", span, re.IGNORECASE):
        problems.append("Search log: 'Foundational:' records a search that ran; 'not run' belongs on the unavailable path")
    begins = re.search(r"field begins\s+(\d{4})\b[^0-9]*?earliest work searched\s+(\d{4})\b", span, re.IGNORECASE)
    years = [int(y) for y in YEAR_RE.findall(span)]
    ends = [int(y) for y in YEAR_RE.findall(window)]
    if ends and max(years, default=0) > max(ends):
        problems.append("Search log: 'Foundational:' names a year later than the Window's end")
    if begins:
        start, first = int(begins.group(1)), int(begins.group(2))
        if not start <= first <= start + 2:
            problems.append("Search log: 'Foundational:' earliest work searched must be 0 to 2 years after the field begins")
        if ends and min(ends) > first:
            problems.append("Search log: the Window must start no later than the earliest work searched, "
                            "so the record covers the work it claims")
    elif not years or (ends and min(years) > max(ends) - MIN_SPAN_YEARS):
        problems.append(f"Search log: 'Foundational:' span (before the query) must reach back at least {MIN_SPAN_YEARS} "
                        f"years before the window's end, as in {hint}")
    elif ends and min(ends) > min(years):
        problems.append("Search log: the Window is the overall span of all searches, so it must start no later than "
                        "the earliest Foundational year (`pre-YYYY` or `before YYYY` means searched back to YYYY)")
    return problems


def _recent_only(window: str) -> bool:
    if "foundational" in window.lower():
        return False
    years = [int(y) for y in YEAR_RE.findall(window)]
    return bool(RECENT_ONLY_RE.search(window)) or bool(years and max(years) - min(years) < MIN_SPAN_YEARS)


def card_ids(candidates: str) -> set[str]:  # comments and fenced examples are not cards
    """Card ids of a 03_candidates.md, using the heading pattern spark_check.py uses for Stage 3."""
    candidates = live(candidates)
    return set(re.findall(r"^###[ \t]+(C\d+):", candidates, re.MULTILINE))


def check(text: str, candidates: str | None = None) -> list[str]:
    problems: list[str] = unterminated(text)
    text = live(text)
    for h in REQUIRED_HEADINGS:
        heading_once(text, h, "##", problems)
        if not section(text, h).strip():
            problems.append(f"missing or empty '## {h}' section")

    log = section(text, "Search log")
    tool = once(log, TOOL_RE, "'Search tool:' line", problems)
    window = once(log, r"^\s*[-*]?\s*Window:\s*(.*)$", "'Window:' line", problems)
    found = once(log, r"^\s*[-*]?\s*Foundational:[ \t]*(.*)$", "'Foundational:' line", problems)
    tool_s = tool.group(1).strip() if tool else ""
    unavailable = _tool_unavailable(text)
    if not tool_s:
        problems.append("Search log: missing 'Search tool:' line")
    if not window or not window.group(1).strip():
        problems.append("Search log: missing 'Window:' line (state the span used)")
    elif _recent_only(window.group(1)) and not (
            found and re.search(r"field begins", found.group(1), re.IGNORECASE)
            and not _foundational_problems(found.group(1), window.group(1))):  # a valid young-field record excuses a short window
        problems.append("Search log: window is recent-only; foundational literature is required, say the span used "
                        "and annotate it 'foundational plus recent'")
    if unavailable:
        if found:
            problems.append("Search log: search was unavailable, so make no foundational claim; omit the 'Foundational:' line")
    else:
        problems += _foundational_problems(found.group(1) if found else None, window.group(1) if window else "")
    strings = [ln for ln in log.splitlines()
               if re.match(r"\s*[-*]\s+\S", ln) and not re.match(r"\s*[-*]?\s*(Search tool|Window|Strings|Foundational)", ln)]
    if not strings:
        problems.append("Search log: no search strings listed")

    if unavailable:
        body = "\n".join(section(text, h) for h in REQUIRED_HEADINGS[1:4])
        if LOCATOR_RE.search(body):
            problems.append("search was unavailable, so no URL, DOI or arXiv locator may appear; "
                            "Pass A, Pass B and Sources hold only 'unverified' entries and scheduled strings")

    _check_pass_a(text, problems)
    shortlist, verdicts, fact_problems = landscape_facts(text)
    problems += fact_problems
    _check_pass_b(text, unavailable, shortlist, problems)
    if candidates is not None:
        problems += [f"03_candidates.md: {u}" for u in unterminated(candidates)]
        cards = card_ids(candidates)
        if not cards:
            problems.append("03_candidates.md has no '### C<n>:' cards to tie the shortlist to")
        for cid in sorted({*shortlist, *verdicts} - cards, key=lambda c: int(c[1:])):
            problems.append(f"{cid}: not a card in 03_candidates.md ({sorted(cards, key=lambda c: int(c[1:]))}); "
                            "Stage 4 may only examine Stage 3 candidates")

    src = section(text, "Sources")
    items = [ln for ln in src.splitlines() if re.match(r"\s*\d+\.\s+\S", ln)]
    nums = [m.group(1) for ln in src.splitlines() if (m := re.match(r"\s*(\d+)\.\s+\S", ln))]
    for dup in sorted({n for n in nums if nums.count(n) > 1}, key=int):
        problems.append(f"Sources: number {dup} is used by more than one entry; numbers must be unique")
    for ln in src.splitlines():  # an unindented row starting with a digit must be a valid 'N. ' entry
        if re.match(r"\d", ln) and not re.match(r"\d+\.\s+\S", ln):
            problems.append(f"Sources: entry not numbered as 'N. ': {ln.strip()[:40]}")
    if items and unavailable:
        problems.append("Sources: search was unavailable, so there is no source list; write 'none: search unavailable'")
    if not items and not unavailable:
        problems.append("Sources: no numbered sources")
    for s in items:
        if not has_locator(s):
            problems.append(f"source without locator or 'unverified': {s.strip()[:70]}")
    for n in nums:
        if n != str(int(n)):
            problems.append(f"Sources: number {n} has a leading zero; write {int(n)}. (numbers are plain integers)")
    reads = re.findall(r"^\s*Read past the abstract:[ \t]*(.*)$", src, re.IGNORECASE | re.MULTILINE)
    if items and not reads:
        problems.append("Sources: say which were read past the abstract ('Read past the abstract: 1, 2' or 'none')")
    if len(reads) > 1:
        problems.append("Sources: 'Read past the abstract:' appears more than once; keep exactly one")
    for r in reads[:1]:
        cited = re.findall(r"\d+", r)
        if items and not cited and "none" not in r.lower():
            problems.append("Sources: 'Read past the abstract:' needs source numbers or 'none'")
        for c in cited:
            if str(int(c)) not in {str(int(n)) for n in nums}:
                problems.append(f"Sources: 'Read past the abstract:' cites source {c}, which is not in the list")

    stripped = re.sub(r"`[^`\n]*`", "", text)
    left = PLACEHOLDER_RE.findall(stripped)
    if left:
        problems.append(f"{len(left)} unfilled placeholder(s) left from the template, first: {left[0]}")

    problems += _uncertainty_problems(text)
    return list(dict.fromkeys(problems))


def main(argv: list[str]) -> int:
    args = argv[1:]
    if len(args) != 3 or args[0] != "--candidates":
        print(__doc__)
        return 2
    path, cpath = Path(args[2]), Path(args[1])
    try:
        text = path.read_text(encoding="utf-8")
        candidates = cpath.read_text(encoding="utf-8")
    except OSError as e:
        print(f"{e.filename}: cannot read: {e.strerror}", file=sys.stderr)
        return 2
    problems = check(text, candidates)
    for p in problems:
        print(f"{path}: {p}")
    if not problems:
        print(f"{path}: landscape check passed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
