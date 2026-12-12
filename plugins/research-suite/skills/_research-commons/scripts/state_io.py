"""
state_io.py
The one strict reader and validator for a research-spark `_state.yaml`.

Stdlib only. `load_state` reads the documented subset of YAML and reports
anything outside it as a problem instead of guessing; `validate_state` checks a
loaded state for the completed core (every stage done, ready to assemble).

Subset: top-level `key: value` lines (bare or quoted keys, no duplicates);
scalars (bare, single or double quoted, integers, floats, true/false, null/~);
flow lists and flow maps (may span lines, may hold comments, one trailing
comma); block lists (`- item`) and one-level block maps; trailing comments.
Double-quoted scalars decode \\" \\\\ \\n \\t, single-quoted ones decode '' (any
other escape is reported). Not supported (reported): anchors, tags,
multi-line strings, nested collections, mapping items inside lists.

Used by premortem-critique/scripts/review_check.py (--gate --state) and, through
it, by research-spark/scripts/workspace_check.py.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

_KEY_RE = re.compile(r"""^(?:"([^"]+)"|'([^']+)'|([A-Za-z_][\w-]*))[ \t]*:(?:[ \t]+(.*)|[ \t]*)$""")
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?\d+\.\d*|[+-]?\.\d+|[+-]?\d+(?:\.\d*)?[eE][+-]?\d+")
TRACKS = ("theory", "prototype")
_TRACK_STATUS_RE = re.compile(r"pending|done|skipped \(\S.*\)")


def _quote_end(text: str, start: int) -> int:
    """Index of the quote closing the one opened at text[start], or -1 if it never closes."""
    q, i = text[start], start + 1
    while i < len(text):
        c = text[i]
        if q == '"' and c == "\\":
            i += 2
            continue
        if c == q:
            if q == "'" and text[i + 1 : i + 2] == "'":
                i += 2
                continue
            return i
        i += 1
    return -1


def _strip_comment(line: str) -> str:
    """Drop a trailing ` # comment` that is outside quotes."""
    i = 0
    while i < len(line):
        ch = line[i]
        if ch in "'\"" and (i == 0 or line[i - 1] in " \t[{,:("):
            end = _quote_end(line, i)
            if end < 0:
                return line.rstrip()
            i = end
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i].rstrip()
        i += 1
    return line.rstrip()


_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


def _unquote(raw: str) -> str:
    """Decode a whole quoted scalar: double quotes support \\\" \\\\ \\n \\t, single quotes support ''."""
    if _quote_end(raw, 0) != len(raw) - 1:
        raise ValueError(f"malformed quoted value {raw[:30]}")
    q, out, i = raw[0], "", 1
    while i < len(raw) - 1:
        c = raw[i]
        if q == '"' and c == "\\":
            nxt = raw[i + 1]
            if nxt not in _ESCAPES:
                raise ValueError(f"unsupported escape '\\{nxt}' (supported: \\\" \\\\ \\n \\t)")
            out += _ESCAPES[nxt]
            i += 2
        elif q == "'" and c == "'":
            out += "'"
            i += 2
        else:
            out += c
            i += 1
    return out


def _scalar(raw: str) -> Any:
    """Parse one scalar; raises ValueError on malformed quoting or an unsupported escape."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        return _unquote(raw)
    if raw in ("true", "false"):
        return raw == "true"
    if raw in ("null", "~", ""):
        return None
    if _INT_RE.fullmatch(raw):
        return int(raw)
    if _FLOAT_RE.fullmatch(raw):
        return float(raw)
    return raw


def _val(raw: str, where: str, problems: list[str]) -> Any:
    try:
        return _scalar(raw)
    except ValueError as e:
        problems.append(f"'{where}': {e}")
        return None


def _split_top(body: str) -> list[str] | None:
    """Split on commas outside quotes and parentheses; None if quotes or parens are unbalanced."""
    parts: list[str] = []
    cur, depth, i = "", 0, 0
    while i < len(body):
        ch = body[i]
        if ch in "'\"" and (not cur.strip() or cur.rstrip()[-1:] in ":,[{("):
            end = _quote_end(body, i)
            if end < 0:
                return None
            cur += body[i : end + 1]
            i = end + 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
            i += 1
            continue
        cur += ch
        i += 1
    if depth != 0:
        return None
    parts.append(cur)
    return parts


def _flow(text: str, close: str, key: str, problems: list[str]) -> Any:
    """Parse a flow list or map whose body (without the opener) is `text`."""
    if close not in text:
        problems.append(f"'{key}': unterminated flow collection")
        return None
    head, tail = text.rsplit(close, 1)
    if tail.strip():
        problems.append(f"'{key}': text after the closing '{close}'")
        return None
    parts = _split_top(head)
    if parts is None:
        problems.append(f"'{key}': unbalanced quotes or parentheses in the flow collection")
        return None
    if parts and not parts[-1].strip():
        parts.pop()
    if not all(p.strip() for p in parts):
        problems.append(f"'{key}': empty entry between commas")
        return None
    if close == "]":
        for p in parts:
            if p.strip()[:1] in ("[", "{"):
                problems.append(f"'{key}': nested collections are not supported")
                return None
        return [_val(p, key, problems) for p in parts]
    out: dict[str, Any] = {}
    for p in parts:
        m = _KEY_RE.match(p.strip())
        if not m:
            problems.append(f"'{key}': flow map entry is not 'name: value': {p.strip()[:40]}")
            return None
        name = m.group(1) or m.group(2) or m.group(3)
        if name in out:
            problems.append(f"'{key}': duplicate key '{name}'")
        out[name] = _val(m.group(4) or "", f"{key}.{name}", problems)
    return out


def load_state(text: str) -> tuple[dict[str, Any], list[str]]:
    """Parse `_state.yaml` text. Returns (mapping, problems); problems are never silent."""
    state: dict[str, Any] = {}
    problems: list[str] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        raw = lines[i]
        i += 1
        line = _strip_comment(raw)
        if not line.strip():
            continue
        if line[0] in " \t":
            problems.append(f"line {i}: indented text outside any key: {line.strip()[:40]}")
            continue
        if line.startswith("-"):
            problems.append(f"line {i}: list item outside any key")
            continue
        m = _KEY_RE.match(line)
        if not m:
            problems.append(f"line {i}: not 'key: value': {line[:40]}")
            continue
        key = m.group(1) or m.group(2) or m.group(3)
        rest = (m.group(4) or "").strip()
        if key in state:
            problems.append(f"duplicate top-level key '{key}'")
        if rest[:1] in ("|", ">", "&", "*", "!"):
            problems.append(f"'{key}': unsupported YAML construct '{rest[:1]}'")
            state[key] = None
            continue
        if rest[:1] in ("[", "{"):
            close = "]" if rest[0] == "[" else "}"
            body = rest[1:]
            while close not in body and i < len(lines):
                body += " " + _strip_comment(lines[i]).strip()
                i += 1
            state[key] = _flow(body, close, key, problems)
            continue
        if rest:
            state[key] = _val(rest, key, problems)
            continue
        block: list[str] = []
        while i < len(lines):
            nxt = _strip_comment(lines[i])
            if not nxt.strip():
                i += 1
                continue
            if nxt[0] in " \t" or nxt.startswith("-"):
                block.append(nxt)
                i += 1
                continue
            break
        if not block:
            state[key] = None
        elif all(b.lstrip().startswith("-") for b in block):
            items: list[Any] = []
            for b in block:
                item = b.lstrip()[1:].strip()
                if _KEY_RE.match(item):
                    problems.append(f"'{key}': mapping items inside a list are not supported: {item[:40]}")
                    continue
                if item[:1] in ("[", "{", "|", ">"):
                    problems.append(f"'{key}': nested collections are not supported: {item[:40]}")
                    continue
                items.append(_val(item, key, problems))
            state[key] = items
        elif not any(b.lstrip().startswith("-") for b in block):
            mapping: dict[str, Any] = {}
            for b in block:
                mm = _KEY_RE.match(b.strip())
                if not mm:
                    problems.append(f"'{key}': block map line is not 'name: value': {b.strip()[:40]}")
                    continue
                name = mm.group(1) or mm.group(2) or mm.group(3)
                if name in mapping:
                    problems.append(f"'{key}': duplicate key '{name}'")
                val = (mm.group(4) or "").strip()
                if not val:
                    problems.append(f"'{key}.{name}': nested collections are not supported")
                mapping[name] = _val(val, f"{key}.{name}", problems)
            state[key] = mapping
        else:
            problems.append(f"'{key}': mixes list items and map entries")
            state[key] = None
    return state, problems


def load_state_file(path: Path) -> tuple[dict[str, Any], list[str]]:
    try:
        return load_state(path.read_text(encoding="utf-8"))
    except OSError as e:
        return {}, [f"cannot read {path}: {e}"]


def normalize_text(value: str) -> str:
    """Whitespace, case and trailing-period insensitive form for comparing statements."""
    return re.sub(r"\s+", " ", re.sub(r"[*`]", "", value)).strip().rstrip(".").strip().lower()


def validate_state(
    state: dict[str, Any],
    ws: Path,
    primary: str | None = None,
    uncertainty: str | None = None,
) -> list[str]:
    """Findings when `state` does not describe a completed, assembly-ready core.

    Required keys: schema, idea_slug, current_stage, stages_completed,
    core_complete, primary_idea, stale (present, `[]`), tracks (a mapping, `{}`
    when no track has started) and top_uncertainty. Optional: overrides (absent
    means none; when present a list) and last_updated (absent is fine; when
    present ISO-8601). A bare `key:` is null and fails every typed key.

    `primary` is the Stage 5 primary id and `uncertainty` the Stage 9 review's
    'Highest-priority uncertainty' text; each is compared only when given.
    """
    out: list[str] = []

    def is_int(v: Any) -> bool:
        return type(v) is int

    if not is_int(state.get("schema")) or state["schema"] != 2:
        out.append("'schema' must be exactly the integer 2 (nine-stage layout)")
    slug = state.get("idea_slug")
    if not isinstance(slug, str) or not slug.strip():
        out.append("'idea_slug' must be a non-empty string")
    if not is_int(state.get("current_stage")) or state["current_stage"] != 9:
        out.append("'current_stage' must be 9 once all nine stages are complete")
    done = state.get("stages_completed")
    if not isinstance(done, list) or not all(is_int(n) for n in done):
        out.append("'stages_completed' must be a list of stage numbers")
    elif sorted(done) != list(range(1, 10)):
        out.append(f"'stages_completed' must be exactly 1-9 with no repeats (got {done})")
    if "stale" not in state:
        out.append("'stale' must be present as an empty list '[]'")
    elif not isinstance(state["stale"], list):
        out.append("'stale' must be a list (an empty '[]' before assembly)")
    elif state["stale"]:
        out.append("'stale' is not empty; re-run the stale stages and clear it before assembly")
    pid = state.get("primary_idea")
    ids = re.findall(r"\bC\d+\b", pid) if isinstance(pid, str) else []
    if len(ids) != 1:
        out.append("'primary_idea' must name exactly one candidate id such as C1" + (f" (the Stage 5 primary is {primary})" if primary else ""))
    elif primary is not None and ids[0] != primary:
        out.append(f"'primary_idea' {ids[0]} differs from the Stage 5 primary {primary}")
    core = state.get("core_complete")
    if not isinstance(core, bool):
        out.append("'core_complete' must be true or false")
    elif core and not (ws / "proposal_draft.md").is_file():
        out.append("'core_complete' is true but proposal_draft.md does not exist")
    out.extend(_tracks(state.get("tracks"), ws))
    if "overrides" in state and not isinstance(state["overrides"], list):
        out.append("'overrides' must be a list when present (omit it, or write '[]', for none)")
    if "last_updated" in state:
        lu = state["last_updated"]
        try:
            valid = isinstance(lu, str) and bool(datetime.fromisoformat(lu))
        except ValueError:
            valid = False
        if not valid:
            out.append(f"'last_updated' must be an ISO-8601 date or timestamp (got {lu!r})")
    top = state.get("top_uncertainty")
    if not isinstance(top, str) or not top.strip():
        out.append("'top_uncertainty' must be a non-empty string")
    elif uncertainty is not None and normalize_text(top) != normalize_text(uncertainty):
        out.append("'top_uncertainty' differs from the Stage 9 review's 'Highest-priority uncertainty' line; copy that line into it")
    return out


def _tracks(tracks: Any, ws: Path) -> list[str]:
    if not isinstance(tracks, dict):
        return ["'tracks' must be a mapping such as {theory: pending, prototype: pending}"]
    out: list[str] = []
    for name, status in tracks.items():
        if name not in TRACKS:
            out.append(f"'tracks' has unknown key '{name}' (only theory and prototype)")
        elif not isinstance(status, str) or not _TRACK_STATUS_RE.fullmatch(status):
            out.append(f"'tracks.{name}' must be pending, done or 'skipped (<reason>)' (got {status!r})")
    needs = {
        "theory": ("artifacts/T1_theory.md", "artifacts/T2_formalism.tex"),
        "prototype": ("artifacts/T3_prototype.md", "code/", "artifacts/T2_formalism.tex"),
    }
    for name, files in needs.items():
        if tracks.get(name) != "done":
            continue
        for rel in files:
            path = ws / rel
            ok = path.is_dir() and any(path.iterdir()) if rel.endswith("/") else path.is_file()
            if not ok:
                out.append(f"track '{name}' is marked done but {rel} is missing{' or empty' if rel.endswith('/') else ''}")
    return out
