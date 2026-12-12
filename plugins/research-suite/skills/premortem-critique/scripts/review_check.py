#!/usr/bin/env python3
"""
review_check.py
Structural check of a 09_review.md produced by premortem-critique (Stage 9).

Checks:
- `## Reviewer perspectives` table: the eight perspectives, each exactly once;
  Severity in {fatal, major, minor}; Resolution is a scope change, a validation
  step, `loop-back to stage N` (N in 1-8) or `accepted risk`; `accepted risk`
  is not allowed on a fatal objection;
- `## Fatal flaws` is exactly `none unresolved` (optional trailing period) or
  a list of bullets that each name `loop-back to stage N`; anything else,
  including extra text after the sentinel, is a finding;
- `## Loop-backs` has one record per changed earlier artifact whenever a
  resolution is a loop-back or an objection is fatal, each
  `- done: Stage N, 0N_name.md: what changed` or
  `- pending: Stage N, 0N_name.md: what must change`;
- `## Premortem` has a narrative and at least two failure clusters, each with
  a cheapest early signal;
- `## Kill switch` and `## Bottleneck route` are filled; each route line says
  what it pivots to and which assumption that relaxes. With `--architecture`,
  the route is the review's covered-aims list: one `- Aim N:` line for every
  aim in 07_architecture.md's Aims table and none for an aim it lacks;
- `## Decision` has exactly one `- Decision:` line carrying Proceed | Refine | Pivot | Abandon, the highest-priority
  uncertainty and the next action;
- the shared `## Weakest assumption` block (via _research-commons/uncertainty.py);
- no unfilled template placeholders.

Two levels:
- structural (default): the review is well formed and may be saved. An open
  fatal flaw or a Pivot/Abandon decision is structurally valid. Passing this
  level is what lets Stage 9 be recorded in `stages_completed`.
- `--gate`: additionally fails (findings prefixed `gate:`) while a fatal flaw is
  unresolved, any loop-back record is `pending`, or the decision is Pivot or
  Abandon. Only a `--gate` pass makes the project eligible for concept-note
  assembly.

The review header (before the first `##`) must hold exactly one line
`Primary idea: C<n> ...`; with `--selection 05_selection.md` that id must equal
the Stage 5 `**Primary.**`. With `--gate --state _state.yaml` the state is read
by the strict loader in _research-commons/state_io.py and validated as a
completed core (schema, current_stage, stages_completed, empty stale list,
primary_idea, core_complete, tracks and their files, overrides, last_updated);
its `top_uncertainty` must equal the review's `Highest-priority uncertainty`
line. The final message says exactly what was checked.

Usage:
    python review_check.py [--gate] [--architecture 07_architecture.md]
                           [--selection 05_selection.md]
                           [--state _state.yaml] path/to/09_review.md
Exit codes: 0 pass, 1 findings, 2 usage or unreadable file.
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

PERSPECTIVES = (
    "domain expert",
    "novelty skeptic",
    "theorist",
    "methodologist",
    "statistician",
    "feasibility reviewer",
    "funding reviewer",
    "impact reviewer",
)
REQUIRED_HEADINGS = (
    "Reviewer perspectives",
    "Fatal flaws",
    "Loop-backs",
    "Premortem",
    "Kill switch",
    "Bottleneck route",
    "Decision",
    "Weakest assumption",
)
SEVERITIES = ("fatal", "major", "minor")
DECISIONS = ("proceed", "refine", "pivot", "abandon")
LOOPBACK_RE = re.compile(r"^loop-back to stage\s+(\d+)\b")
LOOPBACK_RECORD_RE = re.compile(
    r"^[-*]\s+(done|pending)\s*:\s*Stage\s+([1-8])\s*,\s*(0[1-8]_[a-z]+\.(?:md|tex))\s*:\s*\S", re.IGNORECASE
)
SENTINEL_RE = re.compile(r"none unresolved\.?")
FLAW_BULLET_RE = re.compile(r"^[-*]\s+.*\bloop-back to stage\s+[1-8]\b", re.IGNORECASE)
ARTIFACT_RE = re.compile(r"\b0[1-8]_[a-z]+\.(?:md|tex)\b")
PLACEHOLDER_RE = re.compile(r"<[A-Za-z][^<>\n]*>|\bTODO\b|\bTBD\b|\bFILL IN\b")
HEDGED_NARRATIVE_RE = re.compile(r"\bwe (?:might|may|could)\b|\bmight encounter\b", re.IGNORECASE)


def _live_mod():  # type: ignore[no-untyped-def]
    path = Path(__file__).resolve().parents[2] / "_research-commons" / "scripts" / "live_text.py"
    spec = importlib.util.spec_from_file_location("_spark_live_text", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def live(text: str) -> str:
    """Text with HTML comments and fenced blocks blanked: examples never satisfy a declaration."""
    return str(_live_mod().live_text(text))


def _unterminated(text: str, name: str) -> list[str]:
    return [f"{name}: {p}" for p in _live_mod().unterminated(text)]


def _load_uncertainty():  # type: ignore[no-untyped-def]
    path = Path(__file__).resolve().parents[2] / "_research-commons" / "scripts" / "uncertainty.py"
    spec = importlib.util.spec_from_file_location("_spark_uncertainty", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def section(text: str, heading: str) -> str:
    m = re.search(rf"^##\s+{re.escape(heading)}[^\n]*\n(.*?)(?=^##\s|\Z)", text, re.DOTALL | re.MULTILINE)
    return m.group(1) if m else ""


def heading_count(text: str, heading: str, level: int = 2) -> int:
    return len(re.findall(rf"^#{{{level}}}[ \t]+{re.escape(heading)}\b[^\n]*$", text, re.MULTILINE))


def _exactly_once(text: str, problems: list[str]) -> None:
    """Every required heading, and the Premortem subsections, may appear at most once;
    the first match would otherwise hide a conflicting later section."""
    for h in REQUIRED_HEADINGS:
        n = heading_count(text, h)
        if n > 1:
            problems.append(f"'## {h}' appears {n} times; keep exactly one")
    for h in ("Narrative", "Clusters"):
        n = heading_count(section(text, "Premortem"), h, 3)
        if n > 1:
            problems.append(f"'### {h}' appears {n} times under '## Premortem'; keep exactly one")


def subsection(body: str, heading: str) -> str:
    m = re.search(rf"^###\s+{re.escape(heading)}[^\n]*\n(.*?)(?=^###\s|\Z)", body, re.DOTALL | re.MULTILINE)
    return m.group(1) if m else ""


def table_rows(body: str) -> list[list[str]]:
    rows = []
    for line in body.splitlines():
        if line.startswith("|") and not re.match(r"\|[-:\s|]+\|?$", line):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def _clean(cell: str) -> str:
    return re.sub(r"[*`_]", "", cell).strip().lower()


def _filled(body: str) -> bool:
    return bool(re.sub(r"[\s\-*|]", "", body))


def _perspective_rows(text: str, problems: list[str]) -> list[dict[str, str]]:
    rows = table_rows(section(text, "Reviewer perspectives"))
    if not rows:
        problems.append("missing '## Reviewer perspectives' table")
        return []
    header = [_clean(c) for c in rows[0]]
    idx: dict[str, int] = {}
    for key in ("perspective", "objection", "severity", "resolution"):
        if key not in header:
            problems.append(f"perspectives table: missing column '{key}'")
        else:
            idx[key] = header.index(key)
    if len(idx) < 4:
        return []
    out: list[dict[str, str]] = []
    for r in rows[1:]:
        if len(r) <= max(idx.values()):
            problems.append(f"perspectives table: short row '{r[0] if r else ''}'")
            continue
        out.append({k: r[i] for k, i in idx.items()})
    return out


def _loopback_records(body: str, problems: list[str]) -> list[tuple[str, int, str]]:
    """Parse '## Loop-backs' bullets into (status, stage, artifact)."""
    records: list[tuple[str, int, str]] = []
    for ln in body.splitlines():
        if not ln.strip() or ln[0] in " \t":
            continue
        m = LOOPBACK_RECORD_RE.match(ln)
        if not m or not m.group(3).startswith(f"0{m.group(2)}_"):
            problems.append(
                "'## Loop-backs' record must read '- done: Stage N, 0N_name.md: what changed' "
                f"or '- pending: Stage N, 0N_name.md: what must change': {ln.strip()[:60]}"
            )
            continue
        if any(st == int(m.group(2)) and art == m.group(3) for _, st, art in records):
            problems.append(f"'## Loop-backs' records Stage {m.group(2)}, {m.group(3)} more than once; write one record per artifact")
        records.append((m.group(1).lower(), int(m.group(2)), m.group(3)))
    return records


def _decision(text: str, problems: list[str] | None = None) -> str | None:
    """The single '- Decision:' value (lower case first word), or None."""
    lines = re.findall(r"^\s*-\s*Decision:[ \t]*\**[ \t]*(.*)$", section(text, "Decision"), re.MULTILINE | re.IGNORECASE)
    if len(lines) != 1:
        if problems is not None:
            problems.append(
                "'## Decision' needs a '- Decision:' line" if not lines else "'## Decision' has more than one '- Decision:' line"
            )
        return None
    val = lines[0].strip().lower()
    first = re.match(r"(\w+)", val)
    if "|" in val or not first or first.group(1) not in DECISIONS:
        if problems is not None:
            problems.append("decision must be one of Proceed, Refine, Pivot, Abandon")
        return None
    return first.group(1)


def _fatal_flaws_open(body: str, problems: list[str]) -> bool:
    """Validate '## Fatal flaws'; return True when a flaw is still open."""
    lines = [ln for ln in body.splitlines() if ln.strip()]
    if not lines:
        problems.append("missing or empty '## Fatal flaws'")
        return False
    if SENTINEL_RE.fullmatch(_clean(lines[0])) and len(lines) == 1:
        return False
    if SENTINEL_RE.match(_clean(lines[0])):
        problems.append("'## Fatal flaws' must be exactly 'none unresolved' with nothing after it; list open flaws as loop-back bullets instead")
        return True
    for ln in lines:
        if ln[0] in " \t":  # continuation of the previous bullet
            continue
        if not FLAW_BULLET_RE.match(ln):
            problems.append(f"'## Fatal flaws' line is neither 'none unresolved' nor a bullet naming 'loop-back to stage N' (1-8): {ln.strip()[:60]}")
    return True


def architecture_aims(text: str, problems: list[str] | None = None) -> set[int]:
    """Aim numbers listed in 07_architecture.md's Aims table (duplicates are reported)."""
    aims: set[int] = set()
    for row in table_rows(section(live(text), "Aims"))[1:]:
        m = re.fullmatch(r"aim\s*(\d+)", _clean(row[0])) if row else None
        if m:
            n = int(m.group(1))
            if n in aims and problems is not None:
                problems.append(f"07_architecture.md lists Aim {n} more than once")
            aims.add(n)
        elif problems is not None:
            problems.append(f"07_architecture.md Aims row without a parseable aim id (expected 'Aim <number>'): {(row[0] if row else '')[:30]!r}")
    return aims


def _aim_coverage(route_lines: list[str], architecture: str, problems: list[str]) -> None:
    n_aims = heading_count(live(architecture), "Aims")
    if n_aims > 1:
        problems.append(f"07_architecture.md has '## Aims' {n_aims} times; keep exactly one")
    expected = architecture_aims(architecture, problems)
    if not expected:
        problems.append("--architecture: no 'Aim N' rows found in the Aims table of the architecture file")
        return
    covered: set[int] = set()
    for ln in route_lines:
        m = re.match(r"-\s*\**aim\s*(\d+)\b", ln.strip(), re.IGNORECASE)
        if m:
            covered.add(int(m.group(1)))
        else:
            problems.append(f"bottleneck route line must start with '- Aim N:' when aims are checked: {ln.strip()[:60]}")
    for n in sorted(expected - covered):
        problems.append(f"review does not cover Aim {n}, which 07_architecture.md lists")
    for n in sorted(covered - expected):
        problems.append(f"review covers Aim {n}, which 07_architecture.md does not have")


def _portfolio(selection: str, problems: list[str] | None = None) -> str:
    """Body of the live '## Portfolio' section of 05_selection.md (the only place the Primary counts)."""
    text = live(selection)
    n = heading_count(text, "Portfolio")
    if n > 1 and problems is not None:
        problems.append(f"--selection: '## Portfolio' appears {n} times; keep exactly one")
    return section(text, "Portfolio")


def selection_primary(text: str) -> str | None:
    """The Stage 5 `**Primary.** C<n>` id in the live '## Portfolio' section; None unless exactly one."""
    found = re.findall(r"\*\*Primary\.\*\*[ \t]*(C\d+)\b", _portfolio(text))
    return found[0] if len(found) == 1 else None


def _primary_declaration(text: str, problems: list[str]) -> str | None:
    """The single header line 'Primary idea: C<n>' (before the first '##'); None if invalid."""
    header = re.split(r"^##\s", text, maxsplit=1, flags=re.MULTILINE)[0]
    lines = [ln for ln in header.splitlines() if re.match(r"\s*Primary idea:", ln)]
    if len(lines) != 1:
        problems.append(f"review header needs exactly one 'Primary idea: C<n>' line before the first '##' heading (found {len(lines)})")
        return None
    m = re.match(r"\s*Primary idea:\s*\**\s*(C\d+)\b", lines[0])
    if not m:
        problems.append("review header 'Primary idea:' line must start with a candidate id such as C1")
        return None
    return m.group(1)


def _primary_matches(text: str, selection: str, problems: list[str]) -> None:
    body = _portfolio(selection, problems)
    primary = selection_primary(selection)
    if primary is None:
        n = len(re.findall(r"\*\*Primary\.\*\*", body))
        problems.append(
            "--selection: no '**Primary.** C<n>' found in the live '## Portfolio' section of the selection file"
            if n == 0
            else f"--selection: '**Primary.**' appears {n} times in '## Portfolio' (or without a C<n> id); keep exactly one"
        )
        return
    declared = _primary_declaration(text, [])
    if declared is not None and declared != primary:
        problems.append(f"review's 'Primary idea: {declared}' differs from the Stage 5 primary {primary}")


def check(text: str, architecture: str | None = None, selection: str | None = None) -> list[str]:
    problems: list[str] = _unterminated(text, "review")
    if architecture is not None:
        problems += _unterminated(architecture, "architecture")
    if selection is not None:
        problems += _unterminated(selection, "selection")
    text = live(text)
    _exactly_once(text, problems)
    _primary_declaration(text, problems)
    if selection is not None:
        _primary_matches(text, selection, problems)
    rows = _perspective_rows(text, problems)

    seen: dict[str, int] = {}
    fatal_rows = 0
    loop_targets: list[int] = []
    for r in rows:
        name = _clean(r["perspective"])
        if name not in PERSPECTIVES:
            problems.append(f"unknown perspective '{r['perspective']}'")
            continue
        seen[name] = seen.get(name, 0) + 1
        if not _filled(r["objection"]):
            problems.append(f"{name}: empty objection")
        sev = _clean(r["severity"])
        if sev not in SEVERITIES:
            problems.append(f"{name}: severity must be fatal, major or minor (got '{r['severity']}')")
        fatal_rows += sev == "fatal"
        res = _clean(r["resolution"])
        m = LOOPBACK_RE.match(res)
        if m:
            n = int(m.group(1))
            if 1 <= n <= 8:
                loop_targets.append(n)
            else:
                problems.append(f"{name}: loop-back target must be stage 1-8")
        elif res.startswith("accepted risk"):
            if sev == "fatal":
                problems.append(f"{name}: a fatal objection cannot be an accepted risk")
        elif not res.startswith(("scope change", "validation step")):
            problems.append(
                f"{name}: resolution must start with scope change, validation step, "
                f"'loop-back to stage N' or accepted risk (got '{r['resolution']}')"
            )
    if rows:
        for p in PERSPECTIVES:
            if seen.get(p, 0) == 0:
                problems.append(f"missing perspective: {p}")
            elif seen[p] > 1:
                problems.append(f"perspective listed {seen[p]} times: {p}")

    # Fatal flaws: exact sentinel or loop-back bullets
    unresolved = _fatal_flaws_open(section(text, "Fatal flaws"), problems)
    lb = section(text, "Loop-backs")
    if fatal_rows or loop_targets:
        if not _filled(lb) or re.match(r"\s*none\b", lb, re.IGNORECASE):
            problems.append("'## Loop-backs' must list the changed earlier artifacts (a fatal objection or loop-back exists)")
        else:
            recorded = {n for _, n, _ in _loopback_records(lb, problems)}
            for n in sorted(set(loop_targets)):
                if n not in recorded:
                    problems.append(f"'## Loop-backs' has no record for the artifact of stage {n}")
    elif _filled(lb) and not re.match(r"\s*none\b", lb, re.IGNORECASE):
        _loopback_records(lb, problems)

    # Premortem
    pm = section(text, "Premortem")
    if not _filled(pm):
        problems.append("missing or empty '## Premortem'")
    else:
        narrative = subsection(pm, "Narrative") or pm.split("### Clusters")[0]
        if len(narrative.split()) < 40:
            problems.append("premortem narrative is too short to name months, incidents and decisions")
        if HEDGED_NARRATIVE_RE.search(narrative):
            problems.append("premortem narrative uses future-conditional phrasing; write it in the past tense")
        crows = table_rows(subsection(pm, "Clusters") or pm)
        if crows:
            header = [_clean(c) for c in crows[0]]
            sig_i = next((i for i, h in enumerate(header) if "early signal" in h), None)
            body_rows = crows[1:]
            if sig_i is None:
                problems.append("premortem clusters table needs an 'Early signal' column")
            else:
                if len(body_rows) < 2:
                    problems.append("premortem needs at least two failure clusters by root cause")
                for crow in body_rows:
                    if len(crow) <= sig_i or not _filled(crow[sig_i]):
                        problems.append(f"premortem cluster '{crow[0] if crow else ''}' has no early signal")
        else:
            problems.append("premortem needs a clusters table (Cluster | Root cause | Early signal)")

    # Kill switch and bottleneck route
    if not _filled(section(text, "Kill switch")):
        problems.append("missing or empty '## Kill switch'")
    br = section(text, "Bottleneck route")
    lines = [ln for ln in br.splitlines() if ln.strip().startswith("-")]
    if not lines:
        problems.append("'## Bottleneck route' needs one '- Aim N: if X fails, pivot to Y, which relaxes Z' line per aim")
    for ln in lines:
        low = ln.lower()
        if "pivot to" not in low or "relaxes" not in low:
            problems.append(f"bottleneck route line lacks 'pivot to' or 'relaxes': {ln.strip()[:60]}")
    seen_aims: set[int] = set()
    for ln in lines:
        m = re.match(r"-\s*\**aim\s*(\d+)\b", ln.strip(), re.IGNORECASE)
        if m and int(m.group(1)) in seen_aims:
            problems.append(f"bottleneck route has more than one '- Aim {m.group(1)}:' line; write exactly one per aim")
        if m:
            seen_aims.add(int(m.group(1)))
    if architecture is not None:
        _aim_coverage(lines, architecture, problems)

    # Decision
    dec = section(text, "Decision")
    decision = _decision(text, problems)
    if decision == "proceed" and unresolved:
        problems.append("decision Proceed contradicts an unresolved fatal flaw")
    for label in ("Highest-priority uncertainty", "Next action"):
        found = re.findall(rf"^\s*-\s*{label}:[ \t]*(.*)$", dec, re.MULTILINE | re.IGNORECASE)
        if not any(v.strip() for v in found):
            problems.append(f"'## Decision' is missing '{label}'")
        elif len(found) > 1:
            problems.append(f"'## Decision' has more than one '{label}' line; write exactly one")


    problems.extend(_load_uncertainty().check_block(text))

    for lineno, line in enumerate(text.splitlines(), start=1):
        if PLACEHOLDER_RE.search(line):
            problems.append(f"unfilled template placeholder on line {lineno}: {line.strip()[:60]}")
            break
    return problems


def _load_state_io():  # type: ignore[no-untyped-def]
    path = Path(__file__).resolve().parents[2] / "_research-commons" / "scripts" / "state_io.py"
    spec = importlib.util.spec_from_file_location("_spark_state_io", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def review_uncertainty(text: str) -> str | None:
    """The review's '## Decision' line 'Highest-priority uncertainty:' (the Stage 9 top uncertainty)."""
    found = re.findall(r"^\s*-\s*Highest-priority uncertainty:[ \t]*(.*)$", section(live(text), "Decision"), re.MULTILINE | re.IGNORECASE)
    return found[0].strip() if len(found) == 1 and found[0].strip() else None


def state_problems(
    state_text: str, workspace: Path, primary: str | None = None, uncertainty: str | None = None
) -> list[str]:
    """Findings (prefixed `gate:`) when _state.yaml does not allow assembly."""
    io = _load_state_io()
    state, load_problems = io.load_state(state_text)
    problems = [f"_state.yaml: {p}" for p in load_problems]
    problems += io.validate_state(state, workspace, primary, uncertainty)
    return [f"gate: {p}" if not p.startswith("gate:") else p for p in problems]


def gate_problems(
    text: str,
    architecture: str | None = None,
    state: str | None = None,
    selection: str | None = None,
    workspace: Path | None = None,
) -> list[str]:
    """Structural problems plus the concept-note eligibility checks.

    A review with an open fatal flaw or a Pivot/Abandon decision is
    structurally valid but not eligible for assembly. With `state`, a non-empty
    `stale:` list or an incomplete `stages_completed` also fails.
    """
    problems = check(text, architecture, selection)
    text = live(text)
    scratch: list[str] = []
    if _fatal_flaws_open(section(text, "Fatal flaws"), scratch):
        problems.append("gate: fatal flaw unresolved; loop back and revise the earlier artifact before the concept note")
    for status, n, artifact in _loopback_records(section(text, "Loop-backs"), scratch):
        if status == "pending":
            problems.append(f"gate: loop-back to stage {n} ({artifact}) is still pending; mark it done once the file is changed")
    decision = _decision(text)
    if decision in ("pivot", "abandon"):
        problems.append(f"gate: decision {decision.capitalize()} does not proceed to the concept note")
    if state is not None:
        primary = selection_primary(selection) if selection is not None else None
        problems.extend(state_problems(state, workspace or Path("."), primary, review_uncertainty(text)))
    return problems


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="review_check.py", description="Stage 9 review check")
    parser.add_argument("review")
    parser.add_argument("--gate", action="store_true", help="also check eligibility for the concept note")
    parser.add_argument("--architecture", help="07_architecture.md: require the review to cover exactly its aims")
    parser.add_argument("--selection", help="05_selection.md: the review's and the state's primary idea must equal its Primary")
    parser.add_argument("--state", help="_state.yaml (with --gate): require empty stale: and stages 1-9 completed")
    try:
        ns = parser.parse_args(argv[1:])
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 2
    if ns.state and not ns.gate:
        print("--state needs --gate", file=sys.stderr)
        return 2

    def read(p: str) -> str | None:
        try:
            return Path(p).read_text(encoding="utf-8")
        except OSError as e:
            print(f"{p}: cannot read: {e}", file=sys.stderr)
            return None

    text = read(ns.review)
    arch = read(ns.architecture) if ns.architecture else None
    state = read(ns.state) if ns.state else None
    sel = read(ns.selection) if ns.selection else None
    if text is None or (ns.architecture and arch is None) or (ns.state and state is None) or (ns.selection and sel is None):
        return 2
    problems = gate_problems(text, arch, state, sel, Path(ns.state).parent if ns.state else None) if ns.gate else check(text, arch, sel)
    for p in problems:
        print(f"{ns.review}: {p}")
    if not problems:
        checked = ["review"] + (["07 aim coverage"] if arch is not None else []) + (["05 primary"] if sel is not None else [])
        checked += ["_state.yaml"] if state is not None else []
        scope = " + ".join(checked)
        if ns.gate:
            unchecked = [n for n, ok in (("_state.yaml (stale, stages, schema, current_stage)", state is not None), ("primary_idea vs 05", state is not None and sel is not None)) if not ok]
            print(f"{ns.review}: Stage 9 gate passed on: {scope}" + (f"; NOT checked: {', '.join(unchecked)}; run workspace_check.py before assembly" if unchecked else ""))
        else:
            print(f"{ns.review}: structure valid ({scope})")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
