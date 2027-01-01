#!/usr/bin/env python3
"""
rank_ideas.py
Check a Stage 5 `05_selection.md` and print the recomputed weighted totals.

Weighted /100 = sum(weight * score / 5). Default weights 20/20/15/15/10/10/10
for Significance, Novelty, Feasibility, Testability, Mechanistic depth,
Resource alignment, Broader impact. Adapted weights are declared in the Scores
header, `Significance (25)`, and must sum to 100. Default bands (heuristics):
>=80 Strong, 65-79 Promising, 50-64 Marginal, <50 Weak; adapt them on a
`**Bands.** Strong >=80, Promising 65-79, Marginal 50-64, Weak <50` line.

Flags: a Hard rejection table missing a criterion column or holding a cell that
is not exactly yes or no; a Rejected value that contradicts a criterion marked
yes; duplicate candidate rows; scores outside 1-5 or non-numeric; weights not
summing to 100; stated total off by more than 0.5; stated band not matching;
a missing or hard-rejected primary or backup, or equal backups; a primary that
is not the top non-rejected candidate and has no `**Override reason.**` line;
a score with no one-line reason in Score notes; the shared Weakest assumption
block.

Declarations are read from live text (comments and fenced examples blanked), in 05 and
in the 04 it is linked to; an unterminated comment or fence is a finding.

Exactly one: each required heading and table, the Bands line, each score reason,
Primary, each Backup slot and the Override reason appear once; a duplicate gives no
value (and a finding) rather than the first declaration.

Stage 4 link (required on the command line): every candidate scored, rejected or
selected must be in the `Shortlist:` of 04_landscape.md; every shortlisted candidate needs a Hard
rejection row and, unless rejected, a Scores row; and a candidate whose Pass B
verdict is SOLVED must be rejected with Unresolved novelty yes. Primary and backups need an
eligible verdict (PARTIAL or OPEN; blank, SOLVED and UNCLEAR are not). If Stage 4 recorded
`search unavailable`, ranking stops with a finding.

Rejection is derived from the four criteria: a `yes` in any criterion column means
that criterion fails (all four are worded so yes is bad) and Rejected must be yes;
Rejected yes with every criterion no needs a '- C<n> reason: ...' line.

Usage:
    python rank_ideas.py --landscape path/to/04_landscape.md path/to/05_selection.md
Exit codes: 0 pass, 1 findings, 2 usage or unreadable file.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

WEIGHTS: tuple[float, ...] = (20.0, 20.0, 15.0, 15.0, 10.0, 10.0, 10.0)
DEFAULT_BANDS: tuple[tuple[str, float], ...] = (("Strong", 80.0), ("Promising", 65.0), ("Marginal", 50.0), ("Weak", float("-inf")))
CRITERIA = ("essential data inaccessible", "unacceptable ethics", "unresolved novelty",
            "cannot produce meaningful evidence")
CID_RE = re.compile(r"\bC\d+\b")
PLACEHOLDER_RE = re.compile(r"\[[A-Za-z<][^\]\n]*\](?!\()")


def band(total: float, bands: tuple[tuple[str, float], ...] = DEFAULT_BANDS) -> str:
    return next(name for name, low in bands if total >= low)


def weighted(scores: list[float], weights: tuple[float, ...] = WEIGHTS) -> float:
    return sum(w * s / 5 for w, s in zip(weights, scores))


def parse_bands(line: str) -> tuple[tuple[str, float], ...] | None:
    """Parse `Strong >=80, Promising 65-79, Marginal 50-64, Weak <50`; None if malformed.

    Strongest first: one `>=N` top band, ranges `lo-hi` whose `hi` meets the band above (hi is that
    band's lower bound, or one less), and a final `<N` equal to the lowest range's lower bound.
    """
    items = []
    for item in line.split(","):
        m = re.fullmatch(r"\s*([A-Za-z][\w ]*?)\s*(?:(>=|≥)\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)"
                         r"|(<)\s*(\d+(?:\.\d+)?))\s*\.?\s*", item)
        if not m:
            return None
        items.append(m)
    if len(items) < 3 or len({m.group(1) for m in items}) != len(items):
        return None
    out: list[tuple[str, float]] = []
    for i, m in enumerate(items):
        kind = "ge" if m.group(2) else "lt" if m.group(6) else "range"
        if kind != ("ge" if i == 0 else "lt" if i == len(items) - 1 else "range"):
            return None
        if kind == "ge":
            low = float(m.group(3))
        elif kind == "range":
            low, hi = float(m.group(4)), float(m.group(5))
            above = out[-1][1]
            if not low < hi or hi not in (above, above - 1) or low <= 0:
                return None
        else:
            if float(m.group(7)) != out[-1][1]:
                return None
            low = float("-inf")
        if kind != "lt" and not 0 < low <= 100:
            return None
        out.append((m.group(1), low))
    return tuple(out)


def declared_bands(scores: str, problems: list[str]) -> tuple[tuple[str, float], ...]:
    """Bands of the single `**Bands.**` line in the Scores section; the defaults if absent or faulty."""
    lines = re.findall(r"\*\*Bands\.\*\*[ \t]*([^\n]*)", scores)
    if len(lines) > 1:
        problems.append("Scores: '**Bands.**' appears more than once; keep exactly one")
    if len(lines) != 1:
        return DEFAULT_BANDS
    bands = parse_bands(lines[0])
    if bands is None:
        problems.append("Scores: '**Bands.**' line must read like 'Strong >=80, Promising 65-79, Marginal 50-64, Weak <50'")
    return bands or DEFAULT_BANDS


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


def _once_checks(text: str, problems: list[str]) -> None:
    """Every required heading appears exactly once; a second copy could hide a conflicting declaration."""
    for h in ("Hard rejection", "Scores", "Score notes", "Portfolio", "Weakest assumption"):
        n = len(re.findall(rf"^##[ \t]+{re.escape(h)}[ \t]*$", text, re.MULTILINE))
        if n != 1:
            problems.append(f"'## {h}' must appear exactly once, found {n}")


def _single_table(body: str, label: str, problems: list[str]) -> None:
    if len([ln for ln in body.splitlines() if re.match(r"^\s*\|[\s:|-]+\|?\s*$", ln)]) > 1:
        problems.append(f"{label}: more than one table; keep exactly one")


def table(body: str) -> tuple[list[str], list[list[str]]]:
    rows = [ln.strip() for ln in body.splitlines() if ln.strip().startswith("|")]
    rows = [r for r in rows if not re.match(r"^\|[\s:|-]+\|?$", r)]
    cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
    return (cells[0], cells[1:]) if cells else ([], [])


def _cid(cell: str) -> str:
    m = CID_RE.search(cell)
    return m.group(0) if m else ""


def _num(cell: str) -> float | None:
    m = re.match(r"\s*(\d+(?:\.\d+)?)", cell)
    return float(m.group(1)) if m else None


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


def _landscape_facts(text: str) -> tuple[list[str], dict[str, str], bool, tuple[str, ...], list[str]]:
    path = Path(__file__).resolve().parent / "landscape_check.py"
    spec = importlib.util.spec_from_file_location("_spark_landscape_check", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    shortlist, verdicts, facts_problems = mod.landscape_facts(text)
    return shortlist, verdicts, mod.search_unavailable(text), mod.ELIGIBLE_VERDICTS, facts_problems


def analyse(text: str, landscape: str | None = None) -> tuple[dict[str, float], list[str]]:
    """Return ({candidate: recomputed total}, findings). `landscape` is the text of 04_landscape.md."""
    problems: list[str] = unterminated(text)
    text = live(text)
    totals: dict[str, float] = {}
    _once_checks(text, problems)

    _single_table(section(text, "Hard rejection"), "Hard rejection", problems)
    hdr, rows = table(section(text, "Hard rejection"))
    rejected: dict[str, bool] = {}
    listed: set[str] = set()  # also rows whose cells are faulty: those have their own finding
    novelty: dict[str, str] = {}
    names = [h.strip().lower() for h in hdr]
    cols = [names.index(c) for c in CRITERIA if c in names]
    rcol = names.index("rejected") if "rejected" in names else -1
    if rcol < 0 or len(cols) != len(CRITERIA) or not rows:
        problems.append("Hard rejection: table needs the four criterion columns (essential data inaccessible, "
                        "unacceptable ethics, unresolved novelty, cannot produce meaningful evidence), a 'Rejected' "
                        "column and one row per candidate")
    else:
        for r in rows:
            cid = _cid(r[0])
            cells = [c.strip().lower() for c in r]
            listed.add(cid)
            if len(r) != len(hdr) or not cid or any(cells[i] not in ("yes", "no") for i in [*cols, rcol]):
                problems.append(f"Hard rejection: row '{r[0][:30]}' needs a candidate id and exactly yes or no "
                                "in every criterion column and in Rejected")
                continue
            if cid in rejected:
                problems.append(f"Hard rejection: candidate {cid} appears in more than one row")
            rejected[cid] = cells[rcol] == "yes"
            novelty[cid] = cells[cols[CRITERIA.index("unresolved novelty")]]
            failing = any(cells[i] == "yes" for i in cols)
            if cells[rcol] == "no" and failing:
                problems.append(f"{cid}: a hard-rejection criterion is yes, so Rejected must be yes")
            if cells[rcol] == "yes" and not failing and not re.search(
                    rf"^\s*[-*]\s*{re.escape(cid)}\b[^:\n]*:[ \t]*\S+(?:[ \t]+\S+){{2,}}",
                    re.sub(r"^\|.*$", "", section(text, "Hard rejection"), flags=re.MULTILINE), re.MULTILINE):
                problems.append(f"{cid}: Rejected is yes but every criterion is no; mark the failing criterion yes, "
                                "or state the reason on a line '- C<n> reason: ...' under the table")

    sc = section(text, "Scores")
    _single_table(sc, "Scores", problems)
    hdr, rows = table(sc)
    weights = WEIGHTS
    declared = [re.search(r"\((\d+(?:\.\d+)?)\)\s*$", h) for h in hdr[1:8]]
    if len(hdr) != 10 or not all(re.sub(r"\s*\(.*$", "", h).strip() for h in hdr):
        problems.append("Scores: header needs a named Candidate column, 7 named criteria, Weighted /100 and Band columns")
        hdr = []
    elif any(declared):
        if not all(declared):
            problems.append("Scores: either declare a weight on every criterion header, like 'Novelty (20)', or on none")
        else:
            weights = tuple(float(m.group(1)) for m in declared if m)
            if abs(sum(weights) - 100) > 1e-6:
                problems.append(f"Scores: declared weights sum to {sum(weights):g}, not 100")
                weights = WEIGHTS
    bands = declared_bands(sc, problems)
    if not rows:
        problems.append("Scores: table is missing or empty")
    seen: set[str] = set()
    for r in rows:
        cid = _cid(r[0])
        if not cid or len(r) < 10:
            problems.append(f"Scores: row '{r[0][:30]}' needs a candidate id and 7 scores, total and band")
            continue
        if cid in seen:
            problems.append(f"Scores: candidate {cid} appears in more than one row")
        seen.add(cid)
        vals = [_num(c) for c in r[1:8]]
        if any(v is None or not 1 <= v <= 5 for v in vals):
            problems.append(f"{cid}: scores must be numbers from 1 to 5, got {r[1:8]}")
            continue
        total = weighted([v for v in vals if v is not None], weights)
        totals[cid] = total
        stated = _num(r[8])
        if stated is None or abs(stated - total) > 0.5:
            problems.append(f"{cid}: stated total '{r[8]}' does not match recomputed {total:.1f}")
        if re.sub(r"[*`]", "", r[9]).strip().rstrip(".").lower() != band(total, bands).lower():
            problems.append(f"{cid}: stated band '{r[9]}' does not match recomputed {band(total, bands)} ({total:.1f})")
        if cid not in listed:
            problems.append(f"{cid}: scored but missing from the Hard rejection table")

    notes = section(text, "Score notes")
    keys = [re.sub(r"\s*\(.*$", "", h).split()[0].lower() for h in hdr[1:8]] if hdr else []
    for cid in totals:
        for key in keys:
            n = len(re.findall(rf"^\s*[-*]\s*{re.escape(cid)}\b[^:\n]*\b{re.escape(key)}[^:\n]*:[ \t]*\S+(?:[ \t]+\S+){{2,}}",
                               notes, re.IGNORECASE | re.MULTILINE))
            if n == 0:
                problems.append(f"{cid}: no one-line reason (at least 3 words) for '{key}' in '## Score notes'")
            elif n > 1:
                problems.append(f"{cid}: more than one reason for '{key}' in '## Score notes'; keep exactly one")

    port = section(text, "Portfolio")

    def pick(label: str) -> str:
        """The candidate id of the single `**label.**` declaration; two declarations give '' and a finding."""
        ms = re.findall(rf"\*\*{label}\.\*\*[ \t]*([^\n]*)", port)
        if len(ms) > 1:
            problems.append(f"Portfolio: '**{label}.**' appears more than once; keep exactly one")
            return ""
        return _cid(ms[0]) if ms else ""

    primary = pick("Primary")
    if not primary:
        problems.append("Portfolio: '**Primary.** C<n>' is missing or not a candidate id")
    else:
        if primary not in totals:
            problems.append(f"Portfolio: primary {primary} is not in the Scores table")
        if rejected.get(primary):
            problems.append(f"Portfolio: primary {primary} is hard-rejected; a score cannot rescue it")
        survivors = {c: t for c, t in totals.items() if not rejected.get(c)}
        if primary in survivors and survivors[primary] < max(survivors.values()) - 1e-9:
            top = max(survivors, key=lambda c: survivors[c])
            if len(re.findall(r"\*\*Override reason\.\*\*", port)) > 1:
                problems.append("Portfolio: '**Override reason.**' appears more than once; keep exactly one")
            elif not re.search(r"\*\*Override reason\.\*\*[ \t]*[^\s\[<]", port):
                problems.append(f"Portfolio: primary {primary} ({survivors[primary]:.1f}) is not the top non-rejected "
                                f"candidate {top} ({survivors[top]:.1f}); add an '**Override reason.**' line")
    b1 = pick("Backup 1")
    if not b1:
        problems.append("Portfolio: '**Backup 1.** C<n>' is missing")
    b2 = pick("Backup 2")
    if b1 and b1 == b2:
        problems.append("Portfolio: Backup 1 and Backup 2 must be different candidates")
    for label, b in (("Backup 1", b1), ("Backup 2", b2)):
        if b and (b not in totals or rejected.get(b) or b == primary):
            problems.append(f"Portfolio: {label} {b} must be a scored, non-rejected candidate other than the primary")
    if PLACEHOLDER_RE.search(re.sub(r"`[^`\n]*`", "", port)):
        problems.append("Portfolio: unfilled placeholder left from the template")

    if landscape is not None:
        shortlist, verdicts, unavailable, eligible, facts_problems = _landscape_facts(landscape)
        problems += [f"04_landscape.md: {fp}" for fp in facts_problems + unterminated(landscape)]
        if unavailable:
            problems.append("Stage 4 recorded 'search unavailable', so every verdict is UNCLEAR and nothing can be ranked; "
                            "retry the search (rerun Stage 4) before Stage 5")
        if not shortlist:
            problems.append("04_landscape.md has no 'Shortlist:' line, so candidates cannot be tied to Stage 4")
        for cid in shortlist:
            if cid not in listed and cid not in seen:
                problems.append(f"{cid}: on the Stage 4 Shortlist but missing from the Hard rejection table")
            elif rejected.get(cid) is False and cid not in seen:
                problems.append(f"{cid}: not rejected, so it needs a row in the Scores table")
        picked = {c for c in (primary, b1, b2) if c}
        for cid in sorted(set(rejected) | set(totals) | picked):
            if shortlist and cid not in shortlist:
                problems.append(f"{cid}: not in the Stage 4 Shortlist {shortlist}; Stage 5 may only rank candidates "
                                "that passed Pass B")
            if cid in picked and not unavailable and verdicts.get(cid, "") not in eligible:
                problems.append(f"{cid}: Pass B verdict is '{verdicts.get(cid) or 'missing'}'; a primary or backup needs one of "
                                f"{list(eligible)} (UNCLEAR means retry the search)")
            if verdicts.get(cid) == "SOLVED" and (not rejected.get(cid) or novelty.get(cid) != "yes"):
                problems.append(f"{cid}: Pass B verdict is SOLVED, so it is ineligible (primary, backup or scored survivor); "
                                "mark Unresolved novelty yes and Rejected yes")

    problems += _uncertainty_problems(text)
    return totals, list(dict.fromkeys(problems))


def check(text: str, landscape: str | None = None) -> list[str]:
    return analyse(text, landscape)[1]


def main(argv: list[str]) -> int:
    args = argv[1:]
    if len(args) != 3 or args[0] != "--landscape":
        print(__doc__)
        return 2
    path, lpath = Path(args[2]), Path(args[1])
    try:
        text = path.read_text(encoding="utf-8")
        landscape = lpath.read_text(encoding="utf-8")
    except OSError as e:
        print(f"{e.filename}: cannot read: {e.strerror}", file=sys.stderr)
        return 2
    totals, problems = analyse(text, landscape)
    bands = declared_bands(section(live(text), "Scores"), [])
    for cid, t in sorted(totals.items(), key=lambda kv: -kv[1]):
        print(f"{cid}: recomputed {t:.1f}/100 ({band(t, bands)})")
    for p in problems:
        print(f"{path}: {p}")
    if not problems:
        print(f"{path}: selection check passed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
