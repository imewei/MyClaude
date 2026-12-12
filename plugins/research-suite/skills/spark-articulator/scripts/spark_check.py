#!/usr/bin/env python3
"""
spark_check.py
Structural check of the spark-articulator artifacts.

    --stage 1  01_primitives.md : Fragments table (ID | Fragment | Category | Status),
                                  Empty categories, Most consequential unknown
    --stage 2  02_map.md        : Relations table (From | Relation | To | Why),
                                  Anomalies and tensions, Directions (3 or more)
    --stage 3  03_candidates.md : 5 to 10 idea cards, 4 or more distinct operations,
                                  a Challenge or Reframe card, an (unconventional)
                                  card, Portfolio note

Every stage also fails on unfilled template placeholders (`<...>`, TBD, TODO).
Every required section, table and card field is read exactly once: a duplicate
`## ` section, a second table inside a table section, a repeated card field, or
a repeated fragment or direction id is a finding that names it.

With `--primitives 01_primitives.md`, F-ids in stages 2 and 3 must resolve to
Stage 1 fragments and Stage 2 needs a relation across two categories.

With `--map 02_map.md`, a direction D<n> cited in a card's `**Fragments.**` field
(for example `F2, F5; D1`) must be one of the Stage 2 Directions.

Importable: `check(text, stage, primitives=None, map_text=None) -> list[str]` (empty = pass).
CLI: `python spark_check.py --stage N path [--primitives path] [--map path]`
Exit codes: 0 pass, 1 findings, 2 usage or unreadable file.
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

CATEGORIES = ("Observation", "Problem", "Mechanism", "Assumption", "Contradiction", "Opportunity", "Resource", "Unknown")
STATUSES = ("fact", "observation", "inference", "speculation")
RELATIONS = ("causal", "conditional", "contradicts", "complements")
TENSION_TAGS = ("unexplained anomaly", "conflicting assumption", "boundary condition", "missing mechanism", "cross-domain transfer")
OPERATIONS = ("Challenge", "Explain", "Extend", "Integrate", "Transfer", "Simplify", "Generalize", "Reframe", "Predict", "Intervene")
CARD_FIELDS = ("Operation", "Problem", "Insight", "Contribution", "Evidence required", "Greatest uncertainty", "Fragments")

# `<text>` placeholder: no space after `<` or before `>`, so "a < b and c > d" is not matched.
_PLACEHOLDER_RE = re.compile(r"<(?![\s=!])[^<>\n]{1,100}?(?<![\s=-])>|\b(?:TBD|TODO)\b")
_FID_RE = re.compile(r"\bF\d+\b")
_SEP_CELL = re.compile(r"^:?-{2,}:?$|^:?-+:?$")


def _load_live_text():  # type: ignore[no-untyped-def]
    path = Path(__file__).resolve().parents[2] / "_research-commons" / "scripts" / "live_text.py"
    spec = importlib.util.spec_from_file_location("_spark_live_text", path)
    if spec is None or spec.loader is None or not path.exists():
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_LT = _load_live_text()


def _live(text: str) -> str:
    """Markdown with HTML comments and fenced blocks blanked: examples are not declarations."""
    return _LT.live_text(text) if _LT else re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)


def _unterminated(label: str, text: str | None) -> list[str]:
    if text is None or _LT is None:
        return []
    return [f"{label}: {m}" for m in _LT.unterminated(text)]


def section(text: str, heading: str) -> str | None:
    """Body of a `## heading` section up to the next `## `, or None if absent."""
    m = re.search(rf"^##[ \t]+{re.escape(heading)}[ \t]*$\n?(.*?)(?=^##[ \t]|\Z)", text, re.DOTALL | re.MULTILINE)
    return m.group(1) if m else None


STAGE_SECTIONS = {
    1: ("Fragments", "Empty categories", "Most consequential unknown"),
    2: ("Relations", "Anomalies and tensions", "Directions"),
    3: ("Portfolio note",),
}


def _dup_sections(text: str, names: tuple[str, ...], where: str = "") -> list[str]:
    out = []
    for name in names:
        n = len(re.findall(rf"^##[ \t]+{re.escape(name)}[ \t]*$", text, re.MULTILINE))
        if n > 1:
            out.append(f"{where}duplicate section '## {name}' ({n} times); keep exactly one")
    return out


def _table_blocks(body: str) -> int:
    """Number of separate runs of table lines in a section body."""
    runs, inside = 0, False
    for ln in body.splitlines():
        is_row = ln.strip().startswith("|")
        runs += is_row and not inside
        inside = is_row
    return runs


def table(body: str) -> tuple[list[str], list[list[str]]]:
    """(header cells, data rows) of the first markdown table in body; ([], []) if none."""
    rows: list[list[str]] = []
    for ln in body.splitlines():
        s = ln.strip()
        if not s.startswith("|"):
            if rows:
                break
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if all(_SEP_CELL.match(c) for c in cells):
            continue
        rows.append(cells)
    return (rows[0], rows[1:]) if rows else ([], [])


def _table_section(text: str, heading: str, columns: tuple[str, ...], problems: list[str]) -> list[list[str]]:
    body = section(text, heading)
    if body is None:
        problems.append(f"missing '## {heading}' section")
        return []
    if _table_blocks(body) > 1:
        problems.append(f"{heading}: more than one table; keep exactly one")
    header, rows = table(body)
    if [h.lower() for h in header] != [c.lower() for c in columns]:
        problems.append(f"{heading}: table header must be {' | '.join(columns)}")
        return []
    if not rows:
        problems.append(f"{heading}: table has no rows")
    bad = [r for r in rows if len(r) != len(columns)]
    if bad:
        problems.append(f"{heading}: {len(bad)} row(s) with the wrong number of cells")
    return [r for r in rows if len(r) == len(columns)]


def fragments_of(primitives: str) -> dict[str, str]:
    """F-id to category from a Stage 1 artifact."""
    body = section(_live(primitives), "Fragments") or ""
    _, rows = table(body)
    return {r[0]: r[2] for r in rows if len(r) >= 3 and re.fullmatch(r"F\d+", r[0])}


def _resolve(ids: list[str], known: dict[str, str] | None, where: str, problems: list[str]) -> None:
    if known is None:
        return
    for i in sorted({i for i in ids if re.fullmatch(r"F\d+", i)}, key=lambda s: int(s[1:])):
        if i not in known:
            problems.append(f"{where}: {i} does not resolve to a Stage 1 fragment")


def _stage1(text: str, problems: list[str]) -> None:
    rows = _table_section(text, "Fragments", ("ID", "Fragment", "Category", "Status"), problems)
    seen: set[str] = set()
    used: set[str] = set()
    for fid, frag, cat, status in rows:
        if not re.fullmatch(r"F\d+", fid):
            problems.append(f"Fragments: ID '{fid}' must look like F1, F2, ...")
        elif fid in seen:
            problems.append(f"Fragments: duplicate ID {fid}")
        seen.add(fid)
        if not frag:
            problems.append(f"Fragments: {fid} has an empty Fragment")
        if cat not in CATEGORIES:
            problems.append(f"Fragments: {fid} category '{cat}' not in {{{', '.join(CATEGORIES)}}}")
        else:
            used.add(cat)
        if status not in STATUSES:
            problems.append(f"Fragments: {fid} status '{status}' not in {{{', '.join(STATUSES)}}}")
    empty = section(text, "Empty categories")
    if empty is None:
        problems.append("missing '## Empty categories' section")
    elif not empty.strip():
        problems.append("Empty categories: list the empty categories or write 'none'")
    elif rows:
        # only the head of each line counts ("- Mechanism: no Observation explains it" lists Mechanism)
        heads = [re.split(r":|\(| - ", ln)[0] for ln in empty.splitlines()]
        listed = {c for c in CATEGORIES if any(re.search(rf"\b{c}\b", h) for h in heads)}
        if empty.strip().lower().rstrip(".") == "none":
            missing = [c for c in CATEGORIES if c not in used]
            if missing:
                problems.append(f"Empty categories: says none but {', '.join(missing)} has no fragment")
        else:
            for c in sorted(listed & used):
                problems.append(f"Empty categories: {c} is listed but has a fragment")
            for c in CATEGORIES:
                if c not in used and c not in listed:
                    problems.append(f"Empty categories: {c} has no fragment and is not listed")
    unk = section(text, "Most consequential unknown")
    if unk is None:
        problems.append("missing '## Most consequential unknown' section")
    elif len([ln for ln in unk.splitlines() if ln.strip()]) != 1:
        problems.append("Most consequential unknown: must be exactly one non-empty line")


_REF_RE = re.compile(r"\b(causal|conditional|contradicts|complements)\b\W*(?:between\s+)?(F\d+)\s*(to|and|->|\u2192|,|&)\s*(F\d+)", re.IGNORECASE)
_DIRECTED = ("causal", "conditional")


def _cites_row(rel: str, a: str, sep: str, b: str, pairs: list[tuple[str, str, str]]) -> bool:
    """A direction's `<relation> Fa to Fb` reference against the Relations rows; directed relations keep their order."""
    rel = rel.lower()
    if rel in _DIRECTED:
        return sep.lower() in ("to", "->", "\u2192") and (a, rel, b) in pairs
    return (a, rel, b) in pairs or (b, rel, a) in pairs


def _stage2(text: str, known: dict[str, str] | None, problems: list[str]) -> None:
    rows = _table_section(text, "Relations", ("From", "Relation", "To", "Why"), problems)
    cross = False
    pairs: list[tuple[str, str, str]] = []
    for frm, rel, to, why in rows:
        pairs.append((frm, rel, to))
        for end in (frm, to):
            if not re.fullmatch(r"F\d+", end):
                problems.append(f"Relations: '{end}' must be an F-id")
        if rel not in RELATIONS:
            problems.append(f"Relations: relation '{rel}' not in {{{', '.join(RELATIONS)}}}")
        if not why:
            problems.append(f"Relations: {frm} to {to} has an empty Why")
        _resolve([frm, to], known, "Relations", problems)
        if known and frm in known and to in known and known[frm] != known[to]:
            cross = True
    if known is not None and rows and not cross:
        problems.append("Relations: no relation links fragments of two different categories")
    body = section(text, "Anomalies and tensions")
    if body is None:
        problems.append("missing '## Anomalies and tensions' section")
    else:
        bullets = [ln for ln in body.splitlines() if re.match(r"\s*[-*]\s+\S", ln)]
        if not bullets:
            problems.append("Anomalies and tensions: no bullets")
        tag_re = re.compile(r"^\s*[-*]\s+(?:\[|\*\*)?(" + "|".join(TENSION_TAGS) + r")\b", re.IGNORECASE)
        for b in bullets:
            if not tag_re.match(b):
                problems.append(f"Anomalies and tensions: bullet lacks a tag from {{{', '.join(TENSION_TAGS)}}}: {b.strip()[:60]}")
    body = section(text, "Directions")
    if body is None:
        problems.append("missing '## Directions' section")
        return
    starts = list(re.finditer(r"^\s*(?:[-*]\s+)?(?:\*\*)?(D\d+)\b", body, re.MULTILINE))
    names = [m.group(1) for m in starts]
    for dup in sorted({n for n in names if names.count(n) > 1}):
        problems.append(f"Directions: duplicate direction id {dup}")
    if len(set(names)) < 3:
        problems.append(f"Directions: found {len(set(names))}, expected 3 or more distinct (D1, D2, D3, ...)")
    for i, m in enumerate(starts):
        chunk = body[m.start(): starts[i + 1].start() if i + 1 < len(starts) else len(body)]
        ids = _FID_RE.findall(chunk)
        named = [r for r in RELATIONS if re.search(rf"\b{r}\b", chunk, re.IGNORECASE)]
        if not ids:
            problems.append(f"Directions: {m.group(1)} cites no F-id")
        if not named:
            problems.append(f"Directions: {m.group(1)} names no relation type it grew from")
        elif ids and not any(_cites_row(r, a, sep, b, pairs) for r, a, sep, b in _REF_RE.findall(chunk)):
            problems.append(
                f"Directions: {m.group(1)} must cite a row of the Relations table as '<relation> F<from> to F<to>' "
                f"(causal and conditional are ordered; contradicts and complements may use 'and')"
            )
        _resolve(ids, known, f"Directions {m.group(1)}", problems)


def directions_of(map_text: str) -> set[str]:
    """D-ids that start a line in the Stage 2 `## Directions` section."""
    body = section(_live(map_text), "Directions") or ""
    return set(re.findall(r"^\s*(?:[-*]\s+)?(?:\*\*)?(D\d+)\b", body, re.MULTILINE))


def _stage3(text: str, known: dict[str, str] | None, problems: list[str], directions: set[str] | None = None) -> None:
    heads = list(re.finditer(r"^###[ \t]+(C\d+):[ \t]*(.*)$", text, re.MULTILINE))
    if not 5 <= len(heads) <= 10:
        problems.append(f"cards: found {len(heads)}, expected 5 to 10 ('### C1: title')")
    ids = [h.group(1) for h in heads]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        problems.append(f"cards: duplicate card id {dup}")
    ops: list[str] = []
    for i, h in enumerate(heads):
        cid, title = h.group(1), h.group(2).strip()
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        card = text[h.end():end]
        nxt = re.search(r"^##[ \t]", card, re.MULTILINE)  # a following `## Portfolio note` is not card text
        card = card[: nxt.start()] if nxt else card
        if not title:
            problems.append(f"{cid}: empty title")
        fields: dict[str, str] = {}
        marks = list(re.finditer(r"\*\*([A-Za-z ]+?)\.\*\*", card))
        for j, m in enumerate(marks):
            fields.setdefault(m.group(1), card[m.end(): marks[j + 1].start() if j + 1 < len(marks) else len(card)].strip())
        for f in CARD_FIELDS:
            n = sum(m.group(1) == f for m in marks)
            if n > 1:
                problems.append(f"{cid}: duplicate field **{f}.** ({n} times); keep exactly one")
            if f not in fields:
                problems.append(f"{cid}: missing field **{f}.**")
            elif not fields[f]:
                problems.append(f"{cid}: field **{f}.** is empty")
        op = fields.get("Operation", "").split(" ")[0].strip(".,;:*") if fields.get("Operation") else ""
        if op and op not in OPERATIONS:
            problems.append(f"{cid}: operation '{op}' not in {{{', '.join(OPERATIONS)}}}")
        elif op:
            ops.append(op)
        fids = _FID_RE.findall(fields.get("Fragments", ""))
        if "Fragments" in fields and not fids:
            problems.append(f"{cid}: Fragments cites no F-id")
        _resolve(fids, known, f"{cid} Fragments", problems)
        if directions is not None:
            for d in sorted(set(re.findall(r"\bD\d+\b", fields.get("Fragments", ""))), key=lambda x: int(x[1:])):
                if d not in directions:
                    problems.append(f"{cid} Fragments: {d} is not a direction in the Stage 2 map")
    if heads and len(set(ops)) < 4:
        problems.append(f"operations: {len(set(ops))} distinct, expected at least 4")
    if heads and not {"Challenge", "Reframe"} & set(ops):
        problems.append("operations: no Challenge or Reframe card (challenge a dominant assumption)")
    if heads and not any("(unconventional)" in h.group(2).lower() for h in heads):
        problems.append("cards: none is marked '(unconventional)' in its title")
    note = section(text, "Portfolio note")
    if note is None:
        problems.append("missing '## Portfolio note' section")
    elif not note.strip():
        problems.append("Portfolio note: empty")


def check(text: str, stage: int, primitives: str | None = None, map_text: str | None = None) -> list[str]:
    """Problems found in a stage artifact (empty list = pass)."""
    if stage not in (1, 2, 3):
        return [f"unknown stage {stage}; expected 1, 2 or 3"]
    problems: list[str] = []
    if _LT is None:
        problems.append("cannot load _research-commons/scripts/live_text.py")
    for label, src in (("this file", text), ("primitives", primitives), ("map", map_text)):
        problems.extend(_unterminated(label, src))
    text = _live(text)
    problems.extend(_dup_sections(text, STAGE_SECTIONS[stage]))
    known = fragments_of(primitives) if primitives is not None else None
    if primitives is not None:
        prim = _live(primitives)
        problems.extend(_dup_sections(prim, ("Fragments",), "primitives: "))
        ids = [r[0] for r in table(section(prim, "Fragments") or "")[1] if r]
        for dup in sorted({i for i in ids if ids.count(i) > 1}):
            problems.append(f"primitives: duplicate fragment id {dup}")
    if map_text is not None:
        problems.extend(_dup_sections(_live(map_text), ("Directions",), "map: "))
    if known is not None and not known:
        problems.append("primitives: no fragments found in the Stage 1 file")
    if stage == 1:
        _stage1(text, problems)
    elif stage == 2:
        _stage2(text, known, problems)
    else:
        _stage3(text, known, problems, directions_of(map_text) if map_text is not None else None)
    holes = sorted({m.group(0) for m in _PLACEHOLDER_RE.finditer(text)})
    if holes:
        shown = ", ".join(holes[:5]) + (" ..." if len(holes) > 5 else "")
        problems.append(f"unfilled template placeholder(s): {shown}")
    return problems


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Check a spark-articulator artifact.", usage="spark_check.py --stage {1,2,3} path [--primitives path] [--map path]")
    ap.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    ap.add_argument("path")
    ap.add_argument("--primitives", help="01_primitives.md, to resolve F-ids in stages 2 and 3")
    ap.add_argument("--map", help="02_map.md, to resolve D-ids cited in Stage 3 cards")
    try:
        args = ap.parse_args(argv[1:])
    except SystemExit as e:
        return 0 if e.code == 0 else 2
    try:
        text = Path(args.path).read_text(encoding="utf-8")
        prim = Path(args.primitives).read_text(encoding="utf-8") if args.primitives else None
        dmap = Path(args.map).read_text(encoding="utf-8") if args.map else None
    except OSError as e:
        print(f"cannot read: {e}", file=sys.stderr)
        return 2
    problems = check(text, args.stage, prim, dmap)
    for p in problems:
        print(f"{args.path}: {p}")
    if not problems:
        print(f"{args.path}: stage {args.stage} check passed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
