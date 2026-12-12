#!/usr/bin/env python3
"""
evidence_check.py
Structural check of a Stage 8 08_evidence.md (minimum viable evidence).

Checks:
- the claim-to-evidence matrix has the seven columns, a claim type from
  {improves, causes, explains, generalizes, efficient, robust}, and for every
  claim filled refuting evidence, alternative explanations and a minimum
  meaningful outcome (placeholders, none, n/a and tbd do not count);
- the design table has four columns and every row names a control or baseline
  and the alternative explanation it rules out (a named alternative with no
  control is a hole; a control with no alternative is padding);
- the pilot section has content or says "none feasible, because ...";
- claim ids are unique in the matrix and in the falsifiability blocks;
- every claim tagged (hypothesis) has a falsifiability block with the four
  properties, each written `pass: <rationale>`; `fail` and anything else are
  findings. With `--architecture 07_architecture.md` the central claim must have
  a readable Type and an `**ID.** K<n>`; its matrix row carries that id, and when
  the type is hypothesis the row itself must be tagged (hypothesis) and so gets
  a falsifiability block;
- the shared "## Weakest assumption" block (via _research-commons uncertainty.py);
- an optional "## Detailed plan" has its core subsections, and says the
  capability map rests on an estimate when T3_prototype.md is not used;
- unfilled template placeholders (<...>, TODO, TBD) anywhere.

- with --architecture, the central claim's matrix row quotes the 07 `**Claim.**`
  verbatim (whitespace and case normalized) and, for a hypothesis, its
  falsifiability block has exactly one dedicated `- Refuted if:` line equal to the 07 `**Refuted if.**` text, so the
  outcome, units and threshold cannot drift between Stage 7 and Stage 8;
- with --landscape 04_landscape.md, every control or baseline in the design table
  is a method of 04's "Standard evaluation methods and baselines" table, or is
  declared on a line `Replaced baseline: <old> -> <new>: <reason of 8+ words>`
  whose <old> is such a method;

Every required section, subsection, property line and `**Field.**` line is read
exactly once; a conflicting duplicate is a finding that names it (a second
`## Pilot`, a second `- Direct:` line, a second `**Type.**` in 07).

Usage:
    python evidence_check.py [--architecture path/to/07_architecture.md] [--landscape path/to/04_landscape.md] path/to/08_evidence.md
Exit codes: 0 pass, 1 findings, 2 usage or unreadable file.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

CLAIM_TYPES = {"improves", "causes", "explains", "generalizes", "efficient", "robust"}
MATRIX_COLUMNS = [
    "claim",
    "claim type",
    "evidence required",
    "supporting evidence",
    "refuting evidence",
    "alternative explanations",
    "minimum meaningful outcome",
]
DESIGN_COLUMNS = ["independent", "dependent", "control", "alternative"]
PROPERTIES = ("Direct", "Achievable", "Pre-specified", "Distinguishing")
PLAN_SECTIONS = ["capability map", "pre-registered metrics", "controls", "power analysis", "risk register"]

_EMPTY_RE = re.compile(r"^(|-+|\.{2,}|…|tbd|todo|none|n/?a|\?+)$", re.IGNORECASE)
_PLACEHOLDER_RE = re.compile(r"^(<[^<>]*>|\[[^\]]*\])$")
_ANGLE_RE = re.compile(r"<(?!https?:)[^<>\n]+>")


def _load_uncertainty() -> ModuleType | None:
    path = Path(__file__).resolve().parents[2] / "_research-commons" / "scripts" / "uncertainty.py"
    spec = importlib.util.spec_from_file_location("_spark_uncertainty", path)
    if spec is None or spec.loader is None or not path.exists():
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
    m = re.search(rf"^##\s+{re.escape(heading)}[^\n]*\n(.*?)(?=^##\s|\Z)", text, re.DOTALL | re.MULTILINE)
    return m.group(1) if m else None


def table(body: str) -> list[list[str]]:
    rows = []
    for line in body.splitlines():
        if line.startswith("|") and not re.match(r"\|[-:\s|]+\|?$", line):
            # inline code keeps its content; only the backtick marks go
            rows.append([c.replace("`", "").strip() for c in line.strip().strip("|").split("|")])
    return rows


def empty(cell: str) -> bool:
    c = cell.strip().strip("*_ ")
    return bool(_EMPTY_RE.match(c) or _PLACEHOLDER_RE.match(c))


def _strip_noise(text: str) -> str:
    return _live(text)


SECTIONS = ("Claim-to-evidence matrix", "Design table", "Pilot", "Falsifiability check", "Detailed plan", "Weakest assumption")
CENTRAL_FIELDS = ("Type", "ID", "Claim", "Refuted if")


def _dup_sections(text: str, names: tuple[str, ...], where: str = "") -> list[str]:
    out = []
    for name in names:
        n = len(re.findall(rf"^##\s+{re.escape(name)}\b", text, re.MULTILINE))
        if n > 1:
            out.append(f"{where}duplicate section '## {name}' ({n} times); keep exactly one")
    return out


def _table_blocks(body: str) -> int:
    """Number of separate runs of table lines in a section body."""
    runs, inside = 0, False
    for ln in body.splitlines():
        is_row = ln.startswith("|")
        runs += is_row and not inside
        inside = is_row
    return runs


def _vn(s: str) -> str:
    """Whitespace-, case- and emphasis-normalized text for verbatim comparison."""
    return " ".join(re.sub(r"[`*_]", "", s).split()).casefold().rstrip(" .")


def _tok(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def _contains(cell: str, name: str) -> bool:
    n = _tok(name)
    return bool(n) and f" {n} " in f" {_tok(cell)} "


def _field(body: str, name: str) -> str:
    m = re.search(rf"^\s*\*\*{re.escape(name)}\.\*\*[ \t]*(.*?)(?=^\s*\*\*[A-Z][^*\n]*\.\*\*|\Z)", body, re.DOTALL | re.MULTILINE)
    return " ".join(m.group(1).split()) if m else ""


def _claim_cells(body: str) -> dict[str, str]:
    """Claim id to the text of its claim cell."""
    out: dict[str, str] = {}
    for r in table(body)[1:]:
        m = re.match(r"\W*([A-Za-z]+\d+)\b", r[0]) if r else None
        if m:
            out.setdefault(m.group(1), r[0])
    return out


def _baselines(landscape: str) -> list[str]:
    """Method names from 04 `### Standard evaluation methods and baselines`."""
    text = _live(landscape)
    m = re.search(r"^###\s+Standard evaluation methods and baselines[^\n]*\n(.*?)(?=^#{2,3}\s|\Z)", text, re.DOTALL | re.MULTILINE)
    return [r[0] for r in table(m.group(1))[1:] if r and not empty(r[0])] if m else []


_REPLACED_RE = re.compile(r"^\s*[-*]?\s*Replaced baseline:\s*(.+?)\s*(?:->|\u2192)\s*(.+?)\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
MIN_REASON_WORDS = 8


def _replacements(text: str, baselines: list[str], problems: list[str]) -> list[str]:
    """New names declared by valid `Replaced baseline:` lines; invalid lines become findings."""
    news: list[str] = []
    for old, new, reason in _REPLACED_RE.findall(text):
        if not any(_contains(old, b) or _contains(b, old) for b in baselines):
            problems.append(f"Replaced baseline: '{old[:40]}' is not a baseline in 04_landscape.md; name the Stage 4 baseline being replaced")
        elif len(reason.split()) < MIN_REASON_WORDS:
            problems.append(f"Replaced baseline '{old[:30]}' -> '{new[:30]}': give a reason of at least {MIN_REASON_WORDS} words, including what the new control still rules out")
        else:
            news.append(new)
    return news


def _matrix(body: str, problems: list[str]) -> dict[str, bool]:
    """Check the matrix; return every claim id mapped to whether it is tagged (hypothesis)."""
    rows = table(body)
    if len(rows) < 2:
        problems.append("claim-to-evidence matrix has no data row")
        return {}
    header = [h.lower() for h in rows[0]]
    if header != MATRIX_COLUMNS:
        problems.append(f"matrix columns must be: {' | '.join(MATRIX_COLUMNS)}")
        return {}
    ids: dict[str, bool] = {}
    for r in rows[1:]:
        if len(r) != len(MATRIX_COLUMNS):
            problems.append(f"matrix row '{r[0][:30]}' has {len(r)} cells, needs {len(MATRIX_COLUMNS)}")
            continue
        claim = r[0]
        label = claim[:30] or "(blank)"
        idm = re.match(r"\W*([A-Za-z]+\d+)\b", claim)
        if empty(claim):
            problems.append("matrix row with no claim")
            continue
        tagged = bool(re.search(r"\(hypothesis\)", claim, re.IGNORECASE))
        if idm and idm.group(1) in ids:
            problems.append(f"duplicate claim id {idm.group(1)} in the matrix; each claim needs its own id")
        elif idm:
            ids[idm.group(1)] = tagged
        elif tagged:
            problems.append(f"hypothesis claim '{label}' needs an id such as K1 to link its falsifiability block")
        if r[1].strip("*_ ").lower() not in CLAIM_TYPES:
            problems.append(f"claim '{label}': claim type '{r[1]}' is not one of {', '.join(sorted(CLAIM_TYPES))}")
        for i in (2, 3, 4, 5, 6):
            if empty(r[i]):
                problems.append(f"claim '{label}': '{MATRIX_COLUMNS[i]}' is empty or a placeholder")
    return ids


def _design(body: str, problems: list[str], baselines: list[str] | None = None, replacements: list[str] | None = None) -> None:
    rows = table(body)
    if len(rows) < 2:
        problems.append("design table has no data row")
        return
    header = [h.lower() for h in rows[0]]
    if len(header) != 4 or not all(h.startswith(p) for h, p in zip(header, DESIGN_COLUMNS, strict=True)):
        problems.append("design table columns must be: independent variable, dependent variable or metric, control or baseline, alternative explanation ruled out")
        return
    for r in rows[1:]:
        if len(r) != 4:
            problems.append(f"design row '{r[0][:30]}' has {len(r)} cells, needs 4")
            continue
        label = r[0][:30] or "(blank)"
        if empty(r[0]) or empty(r[1]):
            problems.append(f"design row '{label}': intervention and metric must be filled")
        elif not re.search(r"\d|unknown|unestimated", r[1], re.IGNORECASE):
            problems.append(f"design row '{label}': metric states no expected effect size (give a number or write 'unknown')")
        if empty(r[2]) and not empty(r[3]):
            problems.append(f"design row '{label}': alternative '{r[3][:40]}' is named but has no control (a hole)")
        elif empty(r[3]) and not empty(r[2]):
            problems.append(f"design row '{label}': control has no named alternative it rules out (padding)")
        elif empty(r[2]) and empty(r[3]):
            problems.append(f"design row '{label}': control and alternative are both missing")
        if baselines is not None and not empty(r[2]):
            for part in (p.strip() for p in r[2].split(";") if p.strip()):
                if not any(_contains(part, b) for b in [*baselines, *(replacements or [])]):
                    problems.append(
                        f"design row '{label}': control '{part[:40]}' is not a Stage 4 baseline in 04_landscape.md; "
                        "use one, or add 'Replaced baseline: <old> -> <new>: <reason>'"
                    )


def _pilot(body: str | None, problems: list[str]) -> None:
    if body is None:
        problems.append("missing '## Pilot' section")
        return
    b = " ".join(body.split())
    if re.match(r"^none feasible\b", b, re.IGNORECASE):
        if not re.match(r"^none feasible,?\s+because\s+\S{3,}", b, re.IGNORECASE):
            problems.append("pilot says 'none feasible' without 'because <reason>'")
    elif len(b.split()) < 5 or empty(b):
        problems.append("pilot is empty: describe the smallest pilot or write 'none feasible, because ...'")


_PASS_RE = re.compile(r"^\**pass\b\**[\s:;,.\-]*(\w\S*(?:\s+\S+)+)", re.IGNORECASE)  # shortcut: two words stand in for "a rationale"


def _falsifiability(body: str | None, hypotheses: list[str], problems: list[str]) -> None:
    if body is None:
        problems.append("missing '## Falsifiability check' section")
        return
    for hid in hypotheses:
        if len(re.findall(rf"^###\s+{re.escape(hid)}\b", body, re.MULTILINE)) > 1:
            problems.append(f"{hid}: more than one '### {hid}' falsifiability block")
        m = re.search(rf"^###\s+{re.escape(hid)}\b[^\n]*\n(.*?)(?=^#{{2,3}}\s|\Z)", body, re.DOTALL | re.MULTILINE)
        if not m:
            problems.append(f"{hid}: hypothesis claim has no '### {hid}' falsifiability block")
            continue
        for prop in PROPERTIES:
            if len(re.findall(rf"^\s*-\s*\*{{0,2}}{prop}\*{{0,2}}:", m.group(1), re.MULTILINE | re.IGNORECASE)) > 1:
                problems.append(f"{hid}: more than one '- {prop}:' line in its falsifiability block; keep exactly one")
            pm = re.search(rf"^\s*-\s*\*{{0,2}}{prop}\*{{0,2}}:\*{{0,2}}\s*(.*)$", m.group(1), re.MULTILINE | re.IGNORECASE)
            val = pm.group(1).replace("`", "").strip() if pm else ""
            if not pm or empty(val):
                problems.append(f"{hid}: falsifiability property '{prop}' is missing or a placeholder")
            elif re.match(r"\**fail\b", val, re.IGNORECASE):
                problems.append(f"{hid}: kill criterion fails property '{prop}'; fix the claim before Stage 9")
            elif not _PASS_RE.match(val):
                problems.append(f"{hid}: property '{prop}' must read 'pass: <rationale>' (or 'fail: <reason>'), got '{val[:40]}'")
    if not hypotheses and empty(" ".join(body.split())):
        problems.append("falsifiability check is empty: write 'n/a, no hypothesis-type claim'")


def _detailed_plan(body: str | None, problems: list[str]) -> None:
    if body is None:
        return
    for name in PLAN_SECTIONS:
        n = len(re.findall(rf"^###\s+[^\n]*{re.escape(name)}", body, re.IGNORECASE | re.MULTILINE))
        if n == 0:
            problems.append(f"detailed plan: missing '### ... {name}' subsection")
        elif n > 1:
            problems.append(f"detailed plan: more than one '### ... {name}' subsection; keep exactly one")
    if "T3_prototype.md" not in body and not re.search(r"rests on an estimate", body, re.IGNORECASE):
        problems.append("detailed plan: without T3_prototype.md, say the capability map 'rests on an estimate'")


def _central_claim(architecture: str) -> tuple[str, str, str, str]:
    """(type, id, claim text, refuted-if text) of the Central claim in 07_architecture.md; empty strings when unreadable."""
    body = section(_strip_noise(architecture), "Central claim") or ""
    t = re.search(r"\*\*Type\.\*\*\s*`?\**\s*(hypothesis|proposition|evaluation-criteria)\b", body, re.IGNORECASE)
    i = re.search(r"\*\*ID\.\*\*\s*`?\**\s*([A-Za-z]+\d+)\b", body)
    return (t.group(1).lower() if t else "", i.group(1) if i else "", _field(body, "Claim"), _field(body, "Refuted if"))


def _central_problems(architecture: str, ids: dict[str, bool], cells: dict[str, str], falsifiability: str | None) -> list[str]:
    ctype, cid, claim, refuted = _central_claim(architecture)
    out: list[str] = []
    if not ctype:
        out.append("07_architecture.md: central claim Type is missing or not hypothesis, proposition or evaluation-criteria")
    clean_arch = _strip_noise(architecture)
    out.extend(_dup_sections(clean_arch, ("Central claim",), "07_architecture.md: "))
    cbody = section(clean_arch, "Central claim") or ""
    for name in CENTRAL_FIELDS:
        n = len(re.findall(rf"^\s*\*\*{re.escape(name)}\.\*\*", cbody, re.MULTILINE))
        if n > 1:
            out.append(f"07_architecture.md: '## Central claim' has {n} '**{name}.**' fields; it needs exactly one so Stage 8 checks the right claim")
    if not cid:
        out.append("07_architecture.md: '## Central claim' has no '**ID.** K<n>' to link it to the matrix")
    elif cid not in ids:
        out.append(f"central claim {cid} has no row in the claim-to-evidence matrix")
    elif ctype == "hypothesis" and not ids[cid]:
        out.append(f"central claim {cid} is a hypothesis: tag its own matrix row (hypothesis); another claim's tag does not count")
    if cid in cells and claim and _vn(claim) not in _vn(cells[cid]):
        out.append(f"central claim {cid}: the matrix row does not quote the 07 **Claim.** verbatim; if the claim changed, loop back to Stage 7 first")
    if cid in ids and ids[cid] and ctype == "hypothesis" and refuted and falsifiability is not None:
        block = re.search(rf"^###\s+{re.escape(cid)}\b[^\n]*\n(.*?)(?=^#{{2,3}}\s|\Z)", falsifiability, re.DOTALL | re.MULTILINE)
        if block:
            lines = re.findall(r"^\s*-\s*\*{0,2}Refuted if\*{0,2}:\*{0,2}[ \t]*(.*)$", block.group(1), re.MULTILINE | re.IGNORECASE)
            if not lines:
                out.append(f"central claim {cid}: its falsifiability block needs a dedicated '- Refuted if:' line with the 07 **Refuted if.** text")
            elif len(lines) > 1:
                out.append(f"central claim {cid}: its falsifiability block has {len(lines)} '- Refuted if:' lines; keep exactly one")
            elif _vn(lines[0]) != _vn(refuted):
                out.append(f"central claim {cid}: the '- Refuted if:' line is not the 07 **Refuted if.** text verbatim")
    return out


def check(text: str, architecture: str | None = None, landscape: str | None = None) -> list[str]:
    problems: list[str] = [] if _LT else ["cannot load _research-commons/scripts/live_text.py"]
    for label, src in (("this file", text), ("07_architecture.md", architecture), ("04_landscape.md", landscape)):
        problems.extend(_unterminated(label, src))
    clean = _strip_noise(text)
    fal_body = section(clean, "Falsifiability check")
    problems.extend(_dup_sections(clean, SECTIONS))
    for name in ("Claim-to-evidence matrix", "Design table"):
        body = section(clean, name)
        if body is not None and _table_blocks(body) > 1:
            problems.append(f"'## {name}' has more than one table; keep exactly one")

    matrix = section(clean, "Claim-to-evidence matrix")
    if matrix is None:
        problems.append("missing '## Claim-to-evidence matrix' section")
        hypotheses: list[str] = []
    else:
        claim_ids = _matrix(matrix, problems)
        hypotheses = [i for i, tagged in claim_ids.items() if tagged]
        if architecture is not None:
            problems.extend(_central_problems(architecture, claim_ids, _claim_cells(matrix), fal_body))

    design = section(clean, "Design table")
    if design is None:
        problems.append("missing '## Design table' section")
    else:
        baselines: list[str] | None = None
        replacements: list[str] = []
        if landscape is not None:
            if len(re.findall(r"^###\s+Standard evaluation methods and baselines", _live(landscape), re.MULTILINE)) > 1:
                problems.append("04_landscape.md: more than one '### Standard evaluation methods and baselines' table; keep exactly one")
            baselines = _baselines(landscape)
            if not baselines:
                problems.append("04_landscape.md has no rows under '### Standard evaluation methods and baselines' to take controls from")
            replacements = _replacements(design, baselines, problems)
            if len(_REPLACED_RE.findall(clean)) > len(_REPLACED_RE.findall(design)):
                problems.append("a 'Replaced baseline:' line sits outside '## Design table'; move it into that section or it does not count")
        _design(design, problems, baselines, replacements)

    _pilot(section(clean, "Pilot"), problems)
    _falsifiability(fal_body, hypotheses, problems)
    _detailed_plan(section(clean, "Detailed plan"), problems)

    unc = _load_uncertainty()
    if unc is None:
        problems.append("cannot load _research-commons/scripts/uncertainty.py")
    else:
        problems.extend(unc.check_block(clean))

    bare = re.sub(r"`[^`\n]*`", "", clean)  # a placeholder-looking token inside inline code is content, not a template hole
    left = len(_ANGLE_RE.findall(bare)) + len(re.findall(r"\b(?:TODO|TBD)\b", bare))
    if left:
        problems.append(f"unfilled template: {left} placeholder(s) such as <...>, TODO or TBD remain")
    return problems


def main(argv: list[str]) -> int:
    args = argv[1:]
    paths: dict[str, Path] = {}
    while len(args) >= 2 and args[0] in ("--architecture", "--landscape"):
        paths[args[0]], args = Path(args[1]), args[2:]
    if len(args) != 1:
        print(__doc__)
        return 2
    path = Path(args[0])
    try:
        text = path.read_text(encoding="utf-8")
        arch = paths["--architecture"].read_text(encoding="utf-8") if "--architecture" in paths else None
        land = paths["--landscape"].read_text(encoding="utf-8") if "--landscape" in paths else None
    except OSError as e:
        print(f"{path}: cannot read: {e}", file=sys.stderr)
        return 2
    problems = check(text, arch, land)
    for p in problems:
        print(f"{path}: {p}")
    if not problems:
        print(f"{path}: evidence check passed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
