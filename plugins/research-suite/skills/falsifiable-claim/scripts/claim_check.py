#!/usr/bin/env python3
"""
claim_check.py
Structural check of the two falsifiable-claim artifacts.

Stage 6 (06_argument.md):
- `## Primary idea` names a candidate (C<n>);
- seven headed sections (1. Context ... 7. Contribution), each filled and a
  single sentence;
- the Central insight has a because / since / so that clause with content and
  is a different sentence from the Evidence sentence;
- `## Pitch` is a single paragraph equal to the seven sentences joined in order
  (case, whitespace and punctuation are ignored);
- Context (what is known) and any sentence that attributes a result to the
  literature (et al., "(Author 2021)", "has been shown", "prior work") carry a
  real locator (`doi:10.xxxx/...` or `10.xxxx/...`, `arXiv:NNNN.NNNNN`, a URL,
  or `[n]` that resolves to entry n of the `## Sources` list of the file given
  with --landscape, where the entry itself has a locator or UNVERIFIED and its number is unique) or the
  word UNVERIFIED. Every [n] and F-id in any sentence is validated even when a
  direct locator is also present. A sentence with no literature cue
  may instead cite a Stage 1 observation by fragment id (F3), which keeps the
  project's own provenance; with --primitives the F-id must be a row of its `## Fragments` table;
- the shared `## Weakest assumption` block (uncertainty.py).

With --selection 05_selection.md and --candidates 03_candidates.md, the
`## Primary idea` id must equal the Stage 5 `**Primary.**` and resolve to a
`### C<n>:` card in Stage 3. With --landscape, a direct locator (DOI, arXiv id,
URL) must also appear in 04 `## Sources`; a new one is added and verified in
Stage 4 first (loop back), or written UNVERIFIED.

Stage 7 (07_architecture.md):
- objective and central question filled (the question contains a '?');
- `## Central claim`: exactly one `**ID.** K<n>` line (the stable id Stage 8 carries into its matrix and
  falsifiability block); Type in hypothesis | proposition | evaluation-criteria;
  a hypothesis needs `**Refuted if.**` with a number or an explicit event-order
  criterion ("onset precedes ...", see templates/claim_schema.md); the other types need
  `**Fails if.**` and/or `**Evaluation criteria.**`;
- aims table with the 9 columns and 1 to 5 filled rows;
- dependency check filled;
- feasibility table (Quantity | Estimate | Floor or budget | Verdict) and an
  overall verdict in {reachable, below the noise floor, unknown: <what is missing>};
- theory track `Needed: yes|no, because ...`;
- with --argument 06_argument.md: `## Central claim` carries `**Primary.** C<n>`
  equal to the Stage 6 primary and `**Central insight.**` quoted verbatim
  (whitespace-normalized) from Stage 6 sentence 5;
- the shared `## Weakest assumption` block.

Every required section and every `**Field.**` line is read exactly once: a
duplicate heading or field (a conflicting second `## Primary idea`, a second
`**Type.**`) is a finding that names it, because "first match wins" would
otherwise let the original pass while the copy says something else.

Usage:
    python claim_check.py --stage 6 path/to/06_argument.md [--landscape 04_landscape.md] [--primitives 01_primitives.md]
                          [--selection 05_selection.md] [--candidates 03_candidates.md]
    python claim_check.py --stage 7 path/to/07_architecture.md [--argument 06_argument.md]
    python claim_check.py path/to/07_architecture.md     # stage from file name
Exit codes: 0 pass, 1 findings, 2 usage or unreadable file.
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

SEVEN = ["Context", "Limitation", "Consequence", "Knowledge gap", "Central insight", "Evidence", "Contribution"]
CLAIM_TYPES = ("hypothesis", "proposition", "evaluation-criteria")
AIM_COLUMNS = [
    "Aim", "Purpose", "Question", "Hypothesis or proposition", "Methodology",
    "Data", "Success criteria", "Limitations", "Alternative strategy",
]
FEASIBILITY_COLUMNS = 4  # Quantity | Estimate | Floor or budget | Verdict
VERDICT_RE = re.compile(r"^(reachable|below the noise floor|unknown)\b(.*)$", re.IGNORECASE | re.DOTALL)
BECAUSE_RE = re.compile(r"\b(?:because|since|so that)\b\s+(?:\S+\s+){2}\S+", re.IGNORECASE)
MIN_FAIL_WORDS = 4  # shortcut: word count is a proxy for "says something"; upgrade if padding appears

_LOCATOR_RE = re.compile(
    r"\b10\.\d{4,9}/\S+|https?://\S+|\barxiv:\s*(?:\d{4}\.\d{4,5}|[a-z.\-]+/\d{7})|\bunverified\b", re.IGNORECASE
)
_REF_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_FID_RE = re.compile(r"\bF\d+\b")
# shortcut: cue words approximate "attributes a result to the literature"; widen if real citations slip past
_LITERATURE_RE = re.compile(
    r"\bet al\b|\([A-Z][^()]*\b(?:19|20)\d\d\)|\bliterature\b|\bprior work\b|\bprevious (?:work|studies|reports)\b"
    r"|\b(?:has|have) been (?:shown|reported|demonstrated)\b|\breported\b|\bpublished\b",
    re.IGNORECASE,
)
# supported non-numeric Refuted-if forms: event order, or a named absence (documented in templates/claim_schema.md)
_ORDER_RE = re.compile(
    r"\b(?:precedes?|preceded|follows|followed by|prior to|earlier than|later than|ahead of|in advance of)\b"
    r"|\b(?:is|are|was|were) (?:not|never) (?:observed|detected|seen)\b|\b(?:does|do) not (?:appear|occur|show|exhibit)\b",
    re.IGNORECASE,
)


def _load_uncertainty():  # type: ignore[no-untyped-def]
    path = Path(__file__).resolve().parents[2] / "_research-commons" / "scripts" / "uncertainty.py"
    spec = importlib.util.spec_from_file_location("_spark_uncertainty", path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except OSError:
        return None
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


def section(text: str, heading_re: str) -> str | None:
    """Body of the first `## <heading>` section, or None when the heading is absent."""
    m = re.search(rf"^##\s+{heading_re}[^\n]*\n(.*?)(?=^##\s|\Z)", text, re.DOTALL | re.MULTILINE)
    return m.group(1).strip() if m else None


def field(body: str, name: str) -> str | None:
    m = re.search(
        rf"^\s*\*\*{re.escape(name)}\.\*\*[ \t]*(.*?)(?=^\s*\*\*[A-Z][^*\n]*\.\*\*|\Z)",
        body, re.DOTALL | re.MULTILINE,
    )
    return " ".join(m.group(1).split()) if m else None


def table_rows(body: str) -> list[list[str]]:
    rows = []
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("|") and not re.match(r"\|[-:\s|]+\|?$", line):
            rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows


def is_placeholder(s: str | None) -> bool:
    s = (s or "").strip()
    return not s or bool(re.fullmatch(r"\[[^\]]*\]|<[^>]*>", s))


def sentence_count(s: str) -> int:
    s = " ".join(s.split())
    s = re.sub(r"\b(?:e\.g|i\.e|vs|et al|cf|approx|Fig|Eq)\.", lambda m: m.group(0).replace(".", "\x00"), s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=\d)\.(?=\d)", "\x00", s)
    return len([p for p in re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z])", s) if p.strip()])


STAGE6_SECTIONS = {
    "Primary idea": r"Primary idea",
    **{f"{i}. {n}": rf"{i}\.?\s+{n}" for i, n in enumerate(SEVEN, start=1)},
    "Pitch": r"Pitch",
    "Weakest assumption": r"Weakest assumption",
}
STAGE7_SECTIONS = {
    n: re.escape(n)
    for n in ("Overarching objective", "Central question", "Central claim", "Aims", "Dependency check",
              "Feasibility screen", "Theory track", "Weakest assumption")
}
CLAIM_FIELDS = ("Primary", "Central insight", "ID", "Type", "Claim", "Refuted if", "Fails if", "Evaluation criteria")


def _dup_sections(text: str, sections: dict[str, str], where: str = "") -> list[str]:
    out = []
    for name, rx in sections.items():
        n = len(re.findall(rf"^##\s+{rx}\b", text, re.MULTILINE))
        if n > 1:
            out.append(f"{where}duplicate section '## {name}' ({n} times); keep exactly one")
    return out


def _dup_fields(body: str, names: tuple[str, ...], where: str) -> list[str]:
    out = []
    for name in names:
        n = len(re.findall(rf"^\s*\*\*{re.escape(name)}\.\*\*", body, re.MULTILINE))
        if n > 1:
            out.append(f"{where} has {n} **{name}.** fields; keep exactly one")
    return out


def _table_blocks(body: str) -> int:
    """Number of separate runs of table lines in a section body."""
    runs, inside = 0, False
    for ln in body.splitlines():
        is_row = ln.strip().startswith("|")
        runs += is_row and not inside
        inside = is_row
    return runs


def _norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _uncertainty_problems(text: str) -> list[str]:
    mod = _load_uncertainty()
    if mod is None:
        return ["cannot load _research-commons/scripts/uncertainty.py"]
    return list(mod.check_block(text))


_DOI_KEY = re.compile(r"\b(10\.\d{4,9}/[^\s,;()\[\]<>]+)", re.IGNORECASE)
_ARXIV_KEY = re.compile(r"\barxiv(?::\s*|\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5}|[a-z.\-]+/\d{7})", re.IGNORECASE)
_URL_KEY = re.compile(r"https?://[^\s,;()\[\]<>]+", re.IGNORECASE)


def _locator_keys(s: str) -> set[str]:
    """Canonical keys of the direct locators in a text, so a DOI written as a URL still matches the bare DOI."""
    keys = {"doi:" + m.group(1).rstrip(".:").lower() for m in _DOI_KEY.finditer(s)}
    keys |= {"arxiv:" + m.group(1).lower() for m in _ARXIV_KEY.finditer(s)}
    for m in _URL_KEY.finditer(s):
        url = m.group(0).rstrip(".:").lower()
        if not _DOI_KEY.search(url) and not _ARXIV_KEY.search(url):
            keys.add("url:" + re.sub(r"^https?://(?:www\.)?", "", url).rstrip("/"))
    return keys


class _Sources:
    """The numbered `## Sources` list of 04_landscape.md: sourced entries, ambiguous numbers, and whether any entry parsed."""

    def __init__(self, landscape: str) -> None:
        body = section(_live(landscape), r"Sources") or ""
        parts = re.split(r"^\s*(\d+)[.)]\s", body, flags=re.MULTILINE)  # [pre, n1, entry1, n2, entry2, ...]
        numbers = [int(n) for n in parts[1::2]]
        self.parsed = bool(numbers)
        self.keys = _locator_keys(body)
        self.duplicates = {n for n in numbers if numbers.count(n) > 1}
        # a real record has a locator or an explicit UNVERIFIED tag
        self.sourced = {int(n) for n, entry in zip(parts[1::2], parts[2::2], strict=True) if _LOCATOR_RE.search(entry)}


def _fragment_ids(primitives: str) -> set[str]:
    """F-ids that are rows of the `## Fragments` table; an F-id mentioned elsewhere does not count."""
    rows = table_rows(section(_live(primitives), r"Fragments") or "")
    return {r[0] for r in rows if r and re.fullmatch(r"F\d+", r[0])}


def _reference_problem(name: str, sent: str, sources: _Sources | None, fids: set[str] | None) -> str | None:
    """First dangling [n] or F-id in the sentence, checked even when a direct locator is also present."""
    for g in _REF_RE.findall(sent):
        for n in (int(x) for x in g.split(",")):
            if sources is None:
                return f"'{name}' cites [{n}] but no --landscape file was given to resolve it; pass --landscape or use a DOI, arXiv id or URL"
            if not sources.parsed:
                return f"'{name}' cites [{n}], but the --landscape file has no numbered '## Sources' list to resolve it"
            if n in sources.duplicates:
                return f"'{name}' cites [{n}], but source number {n} appears more than once in 04_landscape.md '## Sources', so the reference is ambiguous"
            if n not in sources.sourced:
                return f"'{name}' cites [{n}], which is not a sourced entry (locator or UNVERIFIED) of 04_landscape.md '## Sources'"
    if sources is not None and not re.search(r"\bunverified\b", sent, re.IGNORECASE):
        for key in sorted(_locator_keys(sent) - sources.keys):
            return (f"'{name}' cites {key.split(':', 1)[1]}, which is not in 04_landscape.md '## Sources'; "
                    "add and verify it in Stage 4 first (loop back), or write UNVERIFIED")
    if fids is not None:
        for i in _FID_RE.findall(sent):
            if i not in fids:
                return f"'{name}' cites {i}, which is not a row of the Stage 1 '## Fragments' table"
    return None


def _has_source(sent: str) -> bool:
    """A direct locator, a [n] reference (validated separately), or a project fragment id on a sentence with no literature cue."""
    return bool(_LOCATOR_RE.search(sent) or _REF_RE.search(sent) or (_FID_RE.search(sent) and not _LITERATURE_RE.search(sent)))


def _primary_id(text: str) -> str:
    m = re.search(r"\bC\d+\b", section(text, r"Primary idea") or "")
    return m.group(0) if m else ""


def _primary_problems(pid: str, selection: str | None, candidates: str | None) -> list[str]:
    out: list[str] = []
    if selection is not None:
        sel = _live(selection)
        out.extend(_dup_sections(sel, {"Portfolio": "Portfolio"}, "05_selection.md: "))
        port = section(sel, r"Portfolio") or ""  # a **Primary.** in Score notes or elsewhere does not count
        m = re.search(r"\*\*Primary\.\*\*\s*\[?\s*(C\d+)\b", port)
        if len(re.findall(r"^\s*\*\*Primary\.\*\*", port, re.MULTILINE)) > 1:
            out.append("05_selection.md '## Portfolio' has more than one '**Primary.**' line; keep exactly one")
        if not m:
            out.append("05_selection.md '## Portfolio' has no readable '**Primary.** C<n>' to compare the Stage 6 primary against")
        elif pid and pid != m.group(1):
            out.append(f"'## Primary idea' is {pid}, but Stage 5 selected {m.group(1)}; a backup needs a Stage 5 re-selection first")
    if candidates is not None and pid:
        cards = len(re.findall(rf"^###[ \t]+{pid}:", _live(candidates), re.MULTILINE))
        if cards == 0:
            out.append(f"'## Primary idea' {pid} has no '### {pid}:' card in 03_candidates.md")
        elif cards > 1:
            out.append(f"03_candidates.md has {cards} '### {pid}:' cards; the primary must resolve to exactly one")
    return out


def check_stage6(
    text: str,
    landscape: str | None = None,
    primitives: str | None = None,
    selection: str | None = None,
    candidates: str | None = None,
) -> list[str]:
    problems: list[str] = _dup_sections(text, STAGE6_SECTIONS)
    idea = section(text, r"Primary idea")
    if is_placeholder(idea) or not re.search(r"\bC\d+\b", idea or ""):
        problems.append("'## Primary idea' must name a candidate such as C2 with its title")
    problems.extend(_primary_problems(_primary_id(text), selection, candidates))

    sentences: dict[str, str] = {}
    for i, name in enumerate(SEVEN, start=1):
        body = section(text, rf"{i}\.?\s+{re.escape(name)}\b")
        if body is None:
            problems.append(f"missing section '## {i}. {name}'")
        elif is_placeholder(body):
            problems.append(f"'{i}. {name}' is empty or still a placeholder")
        else:
            sentences[name] = " ".join(body.split())
            n = sentence_count(body)
            if n != 1:
                problems.append(f"'{i}. {name}' must be a single sentence, found {n}")

    insight, evidence = sentences.get("Central insight"), sentences.get("Evidence")
    if insight and not BECAUSE_RE.search(insight):
        problems.append("Central insight needs a because / since / so that clause saying why the approach should work")
    if insight and evidence:
        a, b = _tokens(insight), _tokens(evidence)
        if a == b or (a | b and len(a & b) / len(a | b) >= 0.8):
            problems.append("Central insight and Evidence are the same sentence; the insight explains why it works, the evidence says how validity is established")

    if landscape is not None:
        problems.extend(_dup_sections(_live(landscape), {"Sources": "Sources"}, "04_landscape.md: "))
    if primitives is not None:
        problems.extend(_dup_sections(_live(primitives), {"Fragments": "Fragments"}, "01_primitives.md: "))
    sources = _Sources(landscape) if landscape is not None else None
    fids = _fragment_ids(primitives) if primitives is not None else None
    for name, sent in sentences.items():
        msg = _reference_problem(name, sent, sources, fids)
        if msg is None and (name == "Context" or _LITERATURE_RE.search(sent)) and not _has_source(sent):
            msg = f"'{name}' states a literature claim without a locator (doi:10.xxxx/..., arXiv:NNNN.NNNNN, URL, or [n] from Sources) or the word UNVERIFIED"
        if msg:
            problems.append(msg)

    pitch = section(text, r"Pitch")
    if is_placeholder(pitch):
        problems.append("'## Pitch' is missing, empty or a placeholder")
    elif re.search(r"\n\s*\n", pitch or ""):
        problems.append("'## Pitch' must be one paragraph")
    elif len(sentences) == len(SEVEN) and _norm(pitch or "") != _norm(" ".join(sentences[n] for n in SEVEN)):
        problems.append("'## Pitch' must be the seven sentences joined in order, same wording")
    return problems + _uncertainty_problems(text)


def _filled(problems: list[str], body: str | None, label: str) -> bool:
    if body is None:
        problems.append(f"missing section '## {label}'")
    elif is_placeholder(body):
        problems.append(f"'{label}' is empty or still a placeholder")
    else:
        return True
    return False


def _verdict_problem(cell: str, where: str) -> str | None:
    v = re.sub(r"[`*]", "", cell).strip()
    m = VERDICT_RE.match(v)
    if not m:
        return f"{where}: verdict must be reachable, below the noise floor or unknown: <what is missing>"
    if m.group(1).lower() == "unknown" and len(m.group(2).strip(" :;,.()-")) < 5:
        return f"{where}: 'unknown' must say what is missing"
    return None


def _verbatim(s: str) -> str:
    """Whitespace-normalized text with surrounding quote or code marks removed."""
    return " ".join(s.split()).strip("\"'`> ")


def _anchor_problems(claim: str, argument: str) -> list[str]:
    arg = _live(argument)
    out: list[str] = _dup_sections(arg, {k: STAGE6_SECTIONS[k] for k in ("Primary idea", "5. Central insight")}, "06_argument.md: ")
    pid = _primary_id(arg)
    if not pid:
        out.append("06_argument.md has no live '## Primary idea' naming C<n> to compare against")
    if not (section(arg, r"5\.?\s+Central insight\b") or "").strip():
        out.append("06_argument.md has no live '## 5. Central insight' to quote")
    m = re.search(r"\bC\d+\b", field(claim, "Primary") or "")
    if not m:
        out.append("Central claim needs '**Primary.** C<n>' naming the Stage 6 primary idea")
    elif pid and m.group(0) != pid:
        out.append(f"Central claim Primary is {m.group(0)}, but 06_argument.md argues for {pid}")
    insight = " ".join((section(arg, r"5\.?\s+Central insight\b") or "").split())
    quoted = field(claim, "Central insight")
    if is_placeholder(quoted):
        out.append("Central claim needs '**Central insight.**' quoting Stage 6 sentence 5 verbatim")
    elif insight and _verbatim(quoted or "") != _verbatim(insight):
        out.append("Central claim '**Central insight.**' is not the Stage 6 central insight verbatim; change 06 first or quote it exactly")
    return out


def check_stage7(text: str, argument: str | None = None) -> list[str]:
    problems: list[str] = _dup_sections(text, STAGE7_SECTIONS)
    _filled(problems, section(text, r"Overarching objective"), "Overarching objective")
    q = section(text, r"Central question")
    if _filled(problems, q, "Central question") and "?" not in (q or ""):
        problems.append("Central question must be phrased as a question ('?')")

    claim = section(text, r"Central claim")
    if claim is None:
        problems.append("missing section '## Central claim'")
    else:
        ctype = re.sub(r"[`*.\s]", "", (field(claim, "Type") or "")).lower()
        if argument is not None:
            problems.extend(_anchor_problems(claim, argument))
        if ctype not in CLAIM_TYPES:
            problems.append("Central claim Type must be hypothesis, proposition or evaluation-criteria")
        problems.extend(_dup_fields(claim, CLAIM_FIELDS, "Central claim"))
        if not re.fullmatch(r"[`*\s]*K\d+[`*.\s]*", field(claim, "ID") or ""):
            problems.append("Central claim needs a stable **ID.** such as K1, which Stage 8 carries into its matrix")
        if is_placeholder(field(claim, "Claim")):
            problems.append("Central claim needs a filled **Claim.** sentence")
        refuted, fails, crit = (field(claim, n) for n in ("Refuted if", "Fails if", "Evaluation criteria"))
        if ctype == "hypothesis":
            if is_placeholder(refuted):
                problems.append("a hypothesis needs a **Refuted if.** clause")
            elif not re.search(r"\d", refuted or "") and not _ORDER_RE.search(refuted or ""):
                problems.append("**Refuted if.** has no number, threshold or explicit event-order criterion, so it is not pre-specified")
        elif ctype in CLAIM_TYPES:
            stated = [v for v in (fails, crit) if not is_placeholder(v) and len((v or "").split()) >= MIN_FAIL_WORDS]
            if not stated:
                problems.append(f"a {ctype} needs **Fails if.** and/or **Evaluation criteria.** (a stated way to fail, at least {MIN_FAIL_WORDS} words)")

    aims = section(text, r"Aims")
    if aims is not None and _table_blocks(aims) > 1:
        problems.append("Aims has more than one table; keep exactly one")
    rows = table_rows(aims or "")
    if aims is None:
        problems.append("missing section '## Aims'")
    elif len(rows) < 2:
        problems.append("Aims table has no data row")
    else:
        header = [c.lower() for c in rows[0]]
        if header != [c.lower() for c in AIM_COLUMNS]:
            problems.append("Aims table columns must be: " + " | ".join(AIM_COLUMNS))
        elif not 1 <= len(rows) - 1 <= 5:
            problems.append(f"Aims table needs 1 to 5 rows, found {len(rows) - 1}")
        for r in rows[1:]:
            if len(r) != len(AIM_COLUMNS):
                problems.append(f"aim row '{r[0] if r else '(blank)'}' has {len(r)} cells, needs {len(AIM_COLUMNS)}")
            else:
                empty = [AIM_COLUMNS[i] for i, c in enumerate(r) if is_placeholder(c)]
                if empty:
                    problems.append(f"aim '{r[0] or '(blank)'}': empty or placeholder cells: {', '.join(empty)} (write 'n/a, because ...' if truly not applicable)")

    _filled(problems, section(text, r"Dependency check"), "Dependency check")

    feas = section(text, r"Feasibility screen")
    if feas is None:
        problems.append("missing section '## Feasibility screen'")
    else:
        if _table_blocks(feas) > 1:
            problems.append("Feasibility screen has more than one table; keep exactly one")
        problems.extend(_dup_fields(feas, ("Verdict",), "Feasibility screen"))
        frows = table_rows(feas)
        if len(frows) < 2:
            problems.append("Feasibility screen table has no data row")
        for r in frows[1:]:
            if len(r) != FEASIBILITY_COLUMNS:
                problems.append(f"feasibility row '{r[0] if r else '(blank)'}' needs {FEASIBILITY_COLUMNS} cells (Quantity | Estimate | Floor or budget | Verdict)")
                continue
            vp = _verdict_problem(r[-1], f"feasibility row '{r[0]}'")
            if vp:
                problems.append(vp)
            elif not r[-1].lower().lstrip("`* ").startswith("unknown") and (is_placeholder(r[1]) or not re.search(r"\d", r[1])):
                problems.append(f"feasibility row '{r[0]}': Estimate needs an order of magnitude (a number)")
        overall = field(feas, "Verdict")
        if is_placeholder(overall):
            problems.append("Feasibility screen needs an overall **Verdict.** line")
        else:
            vp = _verdict_problem(overall or "", "overall feasibility verdict")
            if vp:
                problems.append(vp)
            elif re.match(r"[`*\s]*reachable", overall or "", re.IGNORECASE) and any(
                len(r) == FEASIBILITY_COLUMNS and "below the noise floor" in r[-1].lower() for r in frows[1:]
            ):
                problems.append("overall verdict is reachable but a row is below the noise floor")

    theory = section(text, r"Theory track")
    if len(re.findall(r"Needed:", theory or "")) > 1:
        problems.append("Theory track has more than one 'Needed:' line; keep exactly one")
    if _filled(problems, theory, "Theory track"):
        m = re.search(r"Needed:\s*\**\s*(yes|no)\b(.*)", theory or "", re.IGNORECASE | re.DOTALL)
        if not m:
            problems.append("Theory track must start 'Needed: yes' or 'Needed: no'")
        elif not re.search(r"\bbecause\b\s*\S{3,}", m.group(2), re.IGNORECASE):
            problems.append("Theory track decision needs a reason ('because ...')")
    return problems + _uncertainty_problems(text)


def check(
    text: str,
    stage: int,
    landscape: str | None = None,
    primitives: str | None = None,
    selection: str | None = None,
    candidates: str | None = None,
    argument: str | None = None,
) -> list[str]:
    problems = [] if _LT else ["cannot load _research-commons/scripts/live_text.py"]
    for label, src in (("this file", text), ("04_landscape.md", landscape), ("01_primitives.md", primitives),
                       ("05_selection.md", selection), ("03_candidates.md", candidates), ("06_argument.md", argument)):
        problems.extend(_unterminated(label, src))
    text = _live(text)
    if stage == 6:
        return problems + check_stage6(text, landscape, primitives, selection, candidates)
    if stage == 7:
        return problems + check_stage7(text, argument)
    raise ValueError(f"stage must be 6 or 7, got {stage}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Check a falsifiable-claim artifact.", usage="claim_check.py [--stage {6,7}] path [--landscape p] [--primitives p] [--selection p] [--candidates p] [--argument p]")
    ap.add_argument("--stage", type=int)
    ap.add_argument("path", type=Path)
    ap.add_argument("--landscape", type=Path, help="04_landscape.md, to resolve [n] source references in Stage 6")
    ap.add_argument("--primitives", type=Path, help="01_primitives.md, to resolve F-ids in Stage 6")
    ap.add_argument("--selection", type=Path, help="05_selection.md, whose Primary the Stage 6 primary must equal")
    ap.add_argument("--candidates", type=Path, help="03_candidates.md, in which the Stage 6 primary must have a card")
    ap.add_argument("--argument", type=Path, help="06_argument.md, whose primary and central insight Stage 7 must carry")
    try:
        args = ap.parse_args(argv[1:])
    except SystemExit as e:
        return 0 if e.code == 0 else 2
    path: Path = args.path
    stage = args.stage
    if stage is None:
        m = re.match(r"0?([67])_", path.name)
        stage = int(m.group(1)) if m else None
    if stage not in (6, 7):
        print(f"{path}: pass --stage 6 or --stage 7", file=sys.stderr)
        return 2
    try:
        text = path.read_text(encoding="utf-8")
        landscape = args.landscape.read_text(encoding="utf-8") if args.landscape else None
        primitives = args.primitives.read_text(encoding="utf-8") if args.primitives else None
        selection = args.selection.read_text(encoding="utf-8") if args.selection else None
        candidates = args.candidates.read_text(encoding="utf-8") if args.candidates else None
        argument = args.argument.read_text(encoding="utf-8") if args.argument else None
    except OSError as e:
        print(f"{path}: cannot read: {e}", file=sys.stderr)
        return 2
    problems = check(text, stage, landscape, primitives, selection, candidates, argument)
    for p in problems:
        print(f"{path}: {p}")
    if not problems:
        print(f"{path}: stage {stage} claim check passed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
