#!/usr/bin/env python3
"""Check a filled beamtime or experiment log written in the template's layout.

Usage:
    python3 check_log.py <log.md>
    python3 check_log.py --self-test

Exit code 0: no findings. 1: findings. 2: unreadable input. Standard library only;
needs Python 3.11 or newer (ISO 8601 offsets in datetime.fromisoformat).

Finding codes:
    a  required heading, table column or labelled bullet missing
    b  field empty, left as a placeholder, or row malformed (write `not recorded`)
    c  scan numbers repeated, missing or going backwards
    d  timestamp unreadable, without UTC offset or clock source, or out of order
    e  deviation without a reason (`n/a`, `none`, `tbd`, `-` or blank do not count), or
       Planned differing from Actual while the deviation cell says `none` or `n/a`;
       Actual is exactly `as planned` or `as planned (<source>)`, anything else is a deviation;
       an Actual of `not recorded` is accepted, since an unknown value is not a difference
    f  scan row naming a sample ID, instrument-state record (IS1, ...) or spot that is not
       in its list; a sample ID repeated in the specimen register; a cumulative dose with
       no spot index, which leaves the dose at a spot unchecked
    g  cumulative dose falls at the same sample and spot index without a `reset` note

The check proves the form of the log, not that the values are true. It does not verify clock
labels: two times that share a label are not proved to come from one clock.

shortcut: one-line bullets and one-line table rows only; a literal "|" inside a cell is
not supported. Upgrade to a markdown parser if logs need multi-line cells.
shortcut: `as planned (<source>)` accepts any parenthesis without a word of departure
(except, but, changed, ...); a deviation worded without those words slips through.
"""

import argparse
import contextlib
import io
import re
import sys
import tempfile
from collections import Counter
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

HEADINGS = (
    "header",
    "specimen register",
    "scan log",
    "events and deviations",
    "plan versus actual",
    "data and transfer checklist",
    "after the run",
)
SPECIMEN_COLUMNS = ("sample id", "batch", "preparation", "history", "age zero", "role")
SCAN_COLUMNS = (
    "scan no",
    "start time",
    "sample id",
    "protocol step",
    "planned",
    "actual",
    "instrument state",
    "cumulative dose",
    "monitor",
    "deviation",
    "files",
)
# Labelled bullets ("- Label: value") each section must carry; matched as substrings of the
# normalised label. The pre-run record lives in Header.
LABELS = {
    "header": (
        "proposal id",
        "run plan version",
        "claim under test",
        "positive control",
        "negative control",
        "dose limit",
        "capability map",
        "protocol order",
        "analysis plan",
        "stop and fallback",
        "clock offset",
    ),
    "plan versus actual": ("scans planned", "tier reached", "sentinel"),
    "data and transfer checklist": ("raw frames", "calibration", "metadata"),
    "after the run": ("exclusions", "re measure"),
}

_BULLET = re.compile(r"\s*[-*]\s+(?:\[[ xX]\]\s+)?([^:]+):\s*(.*)$")
_ISO = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?")
_REASON = re.compile(r"reason:\s*([^;|]*)", re.IGNORECASE)
_AS_PLANNED = re.compile(r"as\s+planned(?:\s*\(([^()]+)\))?")
_DEPARTS = re.compile(r"\b(?:except\w*|but|apart|instead|besides|other than|however|unless|although|differ\w*|chang\w*)\b")
_SPOT = re.compile(r"\bspot\s*#?\s*([\w.-]+)", re.IGNORECASE)
_DOSE = re.compile(r"(\d+(?:\.\d+)?(?:e[+-]?\d+)?)", re.IGNORECASE)
_STATE = re.compile(r"\bIS\d+\b", re.IGNORECASE)


class Finding(NamedTuple):
    code: str
    msg: str


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _clean(cell: str) -> str:
    return cell.strip().strip("`").strip(" .").lower()


def _blank(cell: str) -> bool:
    v = _clean(cell)
    return v in {"", "-", "--", "—", "?", "...", "tbd", "todo"} or "[fill in" in v or bool(
        re.fullmatch(r"<[^<>]*>", v)
    )


def _unknown(cell: str) -> bool:
    return _clean(cell) in {"none", "not recorded", "n/a"}


def _as_planned(actual: str) -> bool:
    m = _AS_PLANNED.fullmatch(_clean(actual))
    return m is not None and not (m.group(1) and _DEPARTS.search(m.group(1)))


def _has_reason(text: str) -> bool:
    for m in _REASON.finditer(text):
        v = _clean(m.group(1))
        if len(v) >= 3 and v not in {"n/a", "none"} and not _blank(v):
            return True
    return False


def _sections(text: str) -> list[tuple[str, list[str]]]:
    secs: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        m = re.match(r"##\s+(.+?)\s*$", line)
        if m:
            secs.append((_norm(m.group(1)), []))
        elif secs:
            secs[-1][1].append(line)
    return secs


def _table(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    rows: list[list[str]] = []
    for line in lines:
        s = line.strip()
        if not s.startswith("|"):
            continue
        s = s[1:].removesuffix("|")  # exactly one trailing pipe, so an empty last cell survives
        cells = [c.strip() for c in s.split("|")]
        if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):  # drop the separator row
            rows.append(cells)
    if not rows:
        return [], []
    head = [_norm(c) for c in rows[0]]
    # a repeated header row (one table per shift) is not a data row
    return rows[0], [r for r in rows[1:] if [_norm(c) for c in r] != head]


def _columns(head: list[str], wanted: tuple[str, ...], where: str, out: list[Finding]) -> dict[str, int]:
    if not head:
        out.append(Finding("a", f"{where}: no table found"))
        return {}
    idx: dict[str, int] = {}
    for key in wanted:
        hit = next((i for i, h in enumerate(head) if _norm(h).startswith(key) or (key == "monitor" and _norm(h).startswith("transmission"))), None)
        if hit is None:
            out.append(Finding("a", f"{where}: missing column '{key}'"))
        else:
            idx[key] = hit
    return idx


def _row_ok(row: list[str], head: list[str], where: str, label: str, out: list[Finding]) -> bool:
    if len(row) != len(head):
        out.append(Finding("b", f"{where} {label}: {len(row)} cells, expected {len(head)}"))
        return False
    for h, cell in zip(head, row):
        if _blank(cell):
            out.append(Finding("b", f"{where} {label}: '{h.split('(')[0].strip()}' is empty or a placeholder; write the value or `not recorded`"))
    return True


def _when(cell: str) -> tuple[datetime | None, str, str]:
    """Return (timezone-aware time or None, text after the time, problem or empty string)."""
    s = cell.strip().strip("`").lstrip("-* ")
    m = _ISO.match(s)
    if not m:
        return None, "", "no ISO 8601 date and time at the start"
    rest = s[m.end() :].strip(" ()[],;:-")
    try:
        dt = datetime.fromisoformat(m.group(0))
    except ValueError:
        return None, rest, f"unreadable timestamp '{m.group(0)}'"
    if dt.tzinfo is None:
        return None, rest, "no UTC offset (write +00:00 or Z)"
    return dt, rest, ""


def _check_scans(
    rows: list[list[str]],
    head: list[str],
    idx: dict[str, int],
    lists: tuple[set[str], set[str], set[str]],
    out: list[Finding],
) -> None:
    reg_ids, states, spots = lists
    nums: list[int] = []
    prev: datetime | None = None
    dose_at: dict[str, float] = {}
    for n, row in enumerate(rows, 1):
        label = row[idx["scan no"]] if "scan no" in idx and len(row) == len(head) else f"row {n}"
        if not _row_ok(row, head, "scan log", f"scan {label}", out) or len(idx) < len(SCAN_COLUMNS):
            continue
        c = {key: row[i] for key, i in idx.items()}
        if not _blank(c["scan no"]) and not _unknown(c["scan no"]):
            m = re.search(r"(\d+)\s*$", c["scan no"])
            if m:
                nums.append(int(m.group(1)))
            else:
                out.append(Finding("c", f"scan log row {n}: scan number '{c['scan no']}' does not end in digits"))
        start = c["start time"]
        if not _blank(start) and not _unknown(start):
            dt, rest, problem = _when(start)
            if problem:
                out.append(Finding("d", f"scan {label}: start time: {problem}"))
            else:
                if not rest:
                    out.append(Finding("d", f"scan {label}: no clock source after the timestamp"))
                if prev is not None and dt is not None and dt < prev:
                    out.append(Finding("d", f"scan {label}: starts before the scan above it ({start.strip()})"))
                prev = dt
        dev, planned, actual = c["deviation"], c["planned"], c["actual"]
        if _blank(dev) or _clean(dev) == "not recorded":
            pass
        elif _clean(dev) in {"none", "n/a"}:
            same = _clean(actual) in {_clean(planned), "not recorded"} or _as_planned(actual)
            if not same:
                out.append(Finding("e", f"scan {label}: Planned and Actual differ but Deviation is `{_clean(dev)}`"))
        elif not _has_reason(dev):
            out.append(Finding("e", f"scan {label}: deviation without 'reason: <why>'"))
        sid = c["sample id"]
        if reg_ids and not _blank(sid) and not _unknown(sid) and _clean(sid) not in reg_ids:
            out.append(Finding("f", f"scan {label}: sample ID '{sid}' is not in the specimen register"))
        for rec in _STATE.findall(c["instrument state"]):
            if rec.lower() not in states:
                out.append(Finding("f", f"scan {label}: instrument-state record '{rec}' is not listed under the scan table"))
        dose = c["cumulative dose"]
        if not _SPOT.search(dose) and not _blank(dose) and not _unknown(dose) and _DOSE.search(dose):
            out.append(Finding("f", f"scan {label}: cumulative dose '{dose.strip()}' has no spot index (write `<value> (spot <index>)`), so dose at a spot cannot be checked"))
        if sp := _SPOT.search(dose):
            name = f"{sid.strip()} spot {sp.group(1)}"
            key = _norm(name)
            if key not in spots:
                out.append(Finding("f", f"scan {label}: no stage coordinates listed for '{name}' (add '- {name}: <stage x, y, z with units>')"))
            if num := _DOSE.match(dose.strip("` ")):
                val = float(num.group(1))
                if val < dose_at.get(key, 0.0) and "reset" not in (dose + dev).lower():
                    out.append(Finding("g", f"scan {label}: cumulative dose {val:g} is below {dose_at[key]:g} already logged at '{name}'; new spot, or say `reset`"))
                dose_at[key] = val
    for dup in sorted(v for v, k in Counter(nums).items() if k > 1):
        out.append(Finding("c", f"scan number {dup} appears more than once"))
    for a, b in pairwise(nums):
        if b < a:
            out.append(Finding("c", f"scan {b} is listed after scan {a}"))
    if nums:
        uniq = sorted(set(nums))
        gaps = [(a + 1, b - 1) for a, b in pairwise(uniq) if b - a > 1]  # from the interval ends: a typo of 10**9 allocates nothing
        total = sum(hi - lo + 1 for lo, hi in gaps)
        if gaps:
            shown = (", ".join(str(n) for lo, hi in gaps for n in range(lo, hi + 1)) if total <= 50
                     else ", ".join(f"{lo}-{hi}" if hi > lo else str(lo) for lo, hi in gaps[:10]) + f" ... ({total} missing in all)")
            out.append(Finding("c", f"missing scan number(s) {shown} (add a row, even for an aborted scan)"))


def _check_events(lines: list[str], out: list[Finding]) -> None:
    prev: datetime | None = None
    for line in lines:
        s = line.strip()
        listed = s.startswith(("-", "*")) or _ISO.match(s) or re.match(r"\W*DEVIATION", s)  # a bare DEVIATION line counts
        if not listed or _unknown(s.lstrip("-* ")):
            continue
        dt, _, problem = _when(s)
        if problem:
            out.append(Finding("d", f"events: '{s[:50]}': {problem}"))
        else:
            if prev is not None and dt is not None and dt < prev:
                out.append(Finding("d", f"events: '{s[:50]}' is earlier than the line above it"))
            prev = dt
        if "DEVIATION" in s and not _has_reason(s):
            out.append(Finding("e", f"events: deviation without 'reason: <why>': '{s[:50]}'"))


def check(text: str) -> list[Finding]:
    out: list[Finding] = []
    secs = _sections(text)
    body: dict[str, list[str]] = {}
    for key in HEADINGS:
        found = [lines for title, lines in secs if title.startswith(key)]
        if not found:
            out.append(Finding("a", f"missing heading '## {key}'"))
            continue
        body[key] = [ln for lines in found for ln in lines]
        if not any(ln.strip() for ln in body[key]):
            out.append(Finding("b", f"'{key}' is empty; write `none` or `not recorded`"))
    for key, wanted in LABELS.items():
        if key not in body:
            continue
        have = [_norm(m.group(1)) for ln in body[key] if (m := _BULLET.match(ln))]
        out += [
            Finding("a", f"'{key}': missing labelled bullet '{w}' (write '- <label>: <value>')")
            for w in wanted
            if not any(w in h for h in have)
        ]
    for key, lines in body.items():
        for ln in lines:
            m = _BULLET.match(ln)
            if key != "events and deviations" and m and _blank(m.group(2)):
                out.append(Finding("b", f"'{key}': '{m.group(1).strip()}' is empty or a placeholder; write the value or `not recorded`"))
            elif "[fill in" in ln.lower() and not ln.lstrip().startswith("|"):
                out.append(Finding("b", f"'{key}': placeholder left in '{ln.strip()[:50]}'"))
            if re.match(r"\s*[-*]\s+\[ \]", ln):
                out.append(Finding("b", f"'{key}': unticked item '{ln.strip()[:50]}'; tick it or say why not"))

    reg_ids: set[str] = set()
    if "specimen register" in body:
        head, rows = _table(body["specimen register"])
        idx = _columns(head, SPECIMEN_COLUMNS, "specimen register", out)
        if head and not rows:
            out.append(Finding("b", "specimen register: no rows"))
        for row in rows:
            if _row_ok(row, head, "specimen register", row[0] if row else "row", out) and "sample id" in idx:
                cell = row[idx["sample id"]]
                if not _blank(cell) and _clean(cell) in reg_ids:
                    out.append(Finding("f", f"specimen register: sample ID '{cell}' appears more than once"))
                reg_ids.add(_clean(cell))
    if "scan log" in body:
        head, rows = _table(body["scan log"])
        idx = _columns(head, SCAN_COLUMNS, "scan log", out)
        if head and not rows:
            out.append(Finding("b", "scan log: no rows"))
        labels = [_norm(m.group(1)) for ln in body["scan log"] if (m := _BULLET.match(ln))]
        states = {lab for lab in labels if re.fullmatch(r"is\d+", lab)}
        spots = {lab for lab in labels if re.search(r"\bspot\b", lab)}
        _check_scans(rows, head, idx, (reg_ids, states, spots), out)
    _check_events(body.get("events and deviations", []), out)
    return out


FAULTY = """# Faulty log
## Header
- Run or proposal ID: X1
- Run-plan version: v1
- Claim under test: c
- Positive control: p
- Negative control:
- Dose limit: d
- Capability map: m
- Protocol order: P1
- Analysis plan: a
- Stop and fallback rules: s
## Specimen register
| Sample ID | Batch and synthesis date | Preparation | History since last erase | Age zero defined as | Role |
|---|---|---|---|---|---|
| S1 | B1 | cured | not recorded | erase end | training arm |
## Scan log
| Scan no. | Start time and clock source | Sample ID | Protocol step | Planned | Actual | Instrument state | Cumulative dose at this spot | Monitor or transmission | Deviation and reason | Files |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2031-03-14T09:00:00+00:00 controller | S1 | P1 | q1 | as planned | IS1 | 1 | m1 | none | f1 |
| 2 | 2031-03-14T09:10:00+00:00 controller | S1 | P1 | q1 | as planned | IS1 | 2 | m2 | none | f2 |
| 2 | 2031-03-14T09:05:00+00:00 controller | S1 | P1 | q1 | q3 | IS1 | 3 | m3 | none | f3 |
| not recorded | not recorded | S1 | P1 | q1 | as planned | IS1 | 4 | m4 | none | f4 |
| 5 | 2031-03-14T09:20:00 controller | S9 | P2 | q1 | q2 | IS1 | | m5 | skipped a frame | f5 |
## Events and deviations
- 2031-03-14T09:30:00+00:00 DEVIATION: dropped step P3
- 2031-03-14T09:25:00+00:00 note
## Plan versus actual
- Scans planned: 5
"""


def self_test() -> None:
    here = Path(__file__).resolve().parent
    example = here.parent / "references" / "example-log.md"
    assert example.is_file(), f"missing {example}"
    clean = check(example.read_text(encoding="utf-8"))
    assert clean == [], f"example log must pass, got {clean}"
    lines = example.read_text(encoding="utf-8").splitlines()
    i = next(n for n, ln in enumerate(lines) if ln.startswith("| Scan no."))
    again = lines[: i + 8] + lines[i : i + 2] + lines[i + 8 :]  # header repeated mid-table, as a table per shift would
    assert check("\n".join(again)) == [], "a repeated table header must not count as a scan row"

    found = check(FAULTY)
    assert {f.code for f in found} == set("abcdef"), found
    for code, fragment in (
        ("a", "missing heading '## after the run'"),
        ("a", "'header': missing labelled bullet 'clock offset'"),
        ("b", "'Negative control' is empty"),
        ("b", "'Cumulative dose at this spot' is empty"),
        ("c", "scan number 2 appears more than once"),
        ("c", "missing scan number(s) 3, 4"),
        ("d", "starts before the scan above it"),
        ("d", "no UTC offset"),
        ("d", "events: '- 2031-03-14T09:25:00+00:00 note' is earlier"),
        ("e", "Planned and Actual differ but Deviation is `none`"),
        ("e", "scan 5: deviation without 'reason"),
        ("e", "events: deviation without"),
        ("f", "sample ID 'S9' is not in the specimen register"),
    ):
        assert any(f.code == code and fragment in f.msg for f in found), (code, fragment, found)
    assert not any("not recorded" in f.msg and f.code in "cd" for f in found), found  # unknown values are skipped, not flagged

    text = "\n".join(lines)

    def edit(n: int, *pairs: tuple[str, str], src: str = text) -> list[Finding]:
        """Check the example with cells of scan row n replaced; every old cell must be present."""
        row = next(ln for ln in src.splitlines() if ln.startswith(f"| {n} |"))
        new = row
        for old, rep in pairs:
            assert old in new, (n, old)
            new = new.replace(old, rep, 1)
        return check(src.replace(row, new, 1))

    def hit(found: list[Finding], code: str, fragment: str) -> bool:
        return any(f.code == code and fragment in f.msg for f in found)

    # `as planned` is exact, or `as planned (<source>)`; any other wording after it is a deviation
    assert edit(4, ("| as planned |", "| as planned (plan v3 section 4) |")) == []
    for bad in ("as planned except 0.2 s exposure", "as planned (except 0.2 s exposure)", "as planned, 0.2 s exposure", "as planned ()"):
        assert hit(edit(4, ("| as planned |", f"| {bad} |")), "e", "Planned and Actual differ"), bad
    assert edit(4, ("| as planned |", "| as planned except 0.2 s exposure |"), ("| none |", "| exposure 0.2 s; reason: detector saturation |")) == []
    assert hit(edit(4, ("| as planned |", "| 0.2 s |"), ("| none |", "| n/a |")), "e", "Planned and Actual differ")
    # a reason of n/a, none, tbd, - or nothing is no reason
    for bad in ("n/a", "none", "tbd", "-", ""):
        assert hit(edit(4, ("| none |", f"| exposure changed; reason: {bad}; decided by operator A |")), "e", "deviation without"), bad
    # a DEVIATION line without a bullet is still read
    tail = "\n## Plan versus actual"
    assert tail in text
    found = check(text.replace(tail, "DEVIATION: dropped step P3\n2031-03-14T18:00:00+00:00 controller DEVIATION: skipped P4; reason: n/a" + tail, 1))
    assert sum(f.code == "e" and f.msg.startswith("events: deviation without") for f in found) == 2, found
    assert hit(found, "d", "events: 'DEVIATION: dropped step P3'"), found
    # records named in a row must exist: instrument state, spot coordinates, register ID
    assert hit(edit(4, ("| IS1 |", "| IS9 |")), "f", "instrument-state record 'IS9'")
    assert hit(edit(4, ("10 (spot 1)", "10 (spot 7)")), "f", "S1 spot 7")
    s1 = next(ln for ln in lines if ln.startswith("| S1 |"))
    assert hit(check(text.replace(s1, s1 + "\n" + s1, 1)), "f", "'S1' appears more than once")
    assert hit(check(text.replace("Monitor or transmission", "Beam", 1)), "a", "missing column 'monitor'")
    assert check(text.replace("Monitor or transmission", "Transmission (%)", 1)) == []  # a transmission column is accepted
    with tempfile.TemporaryDirectory() as tmp:  # a log that is not UTF-8 is unreadable input (exit 2), not a traceback
        unreadable = Path(tmp) / "bad.md"
        unreadable.write_bytes(b"\xff\xfe not utf-8")
        with contextlib.redirect_stderr(io.StringIO()):  # the expected error message is not test output
            assert main([str(unreadable)]) == 2
    assert hit(edit(9, ("28 (spot 1)", "28")), "f", "has no spot index")  # a dose without a spot index is flagged, not skipped
    assert not hit(edit(9, ("28 (spot 1)", "not recorded")), "f", "has no spot index")
    big = edit(9, ("| 9 |", "| 900000000 |"))  # a typo in the scan number must not allocate the whole interval
    assert hit(big, "c", "-899999999 ... (") and hit(big, "c", " missing in all)"), big  # intervals, not 9e8 numbers
    # dose may not fall at one sample and spot unless the spot changes or the row says `reset`
    assert hit(edit(9, ("28 (spot 1)", "12 (spot 1)")), "g", "cumulative dose 12")
    assert edit(9, ("28 (spot 1)", "12 (spot 1, reset)")) == []
    anchor = "- S1 spot 1:"
    assert anchor in text
    two_spots = text.replace(anchor, "- S1 spot 2: stage x 1.00 mm, y 1.00 mm\n" + anchor, 1)
    assert edit(9, ("28 (spot 1)", "12 (spot 2)"), src=two_spots) == []

    template = here.parents[1] / "experiment-designer" / "references" / "beamtime-log-template.md"
    if template.is_file():  # the checker's headings and columns must match the template it checks
        drift = [f for f in check(template.read_text(encoding="utf-8")) if f.code == "a" and ("heading" in f.msg or "column" in f.msg)]
        assert drift == [], drift
        raw = template.read_text(encoding="utf-8")
        assert check(raw), "an unfilled template must be flagged"
        rows = {"| Sample ID": "| S1 | B1 | cured | none | anneal end | training arm |",
                "| Scan no.": "| 1 | 2031-03-14T09:00:00+00:00 controller | S1 | P1 | q1 | as planned | IS1 | 1 (spot 1) | m1 | none | f1 |"}
        filled: list[str] = []
        for ln in re.sub(r"\[fill in[^\]]*\]", "value", raw).replace("- [ ]", "- [x]").splitlines():
            filled.append(ln)
            if ln.startswith("|---") and len(filled) > 1:
                filled += [row for head, row in rows.items() if filled[-2].startswith(head)]
        assert check("\n".join(filled)) == [], "the template, filled with placeholder values, must pass"
    print("self-test OK")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a filled beamtime or experiment log.")
    parser.add_argument("log", nargs="?", help="path to the filled log (markdown)")
    parser.add_argument("--self-test", action="store_true", help="run the built-in assertions and exit")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.log:
        parser.error("give a log file or --self-test")
    try:
        text = Path(args.log).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as err:  # a log that is not UTF-8 is unreadable input, exit 2, not a traceback
        print(f"cannot read {args.log}: {err}", file=sys.stderr)
        return 2
    found = check(text)
    for f in found:
        print(f"[{f.code}] {f.msg}")
    print(f"{len(found)} finding(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
