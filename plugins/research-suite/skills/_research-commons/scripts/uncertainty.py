#!/usr/bin/env python3
"""
uncertainty.py
Check the shared `## Weakest assumption` block that every research-spark
artifact from Stage 4 onward ends with.

Required block (exact labels):

    ## Weakest assumption
    - Assumption: <one sentence>
    - Collapses the idea if wrong: yes | no
    - Cheapest test: <one sentence>
    - Changes direction if resolved: yes | no

Importable: `check_block(text) -> list[str]` returns problems (empty = pass).
CLI: `python uncertainty.py path/to/artifact.md`; exit 0 pass, 1 findings,
2 usage or unreadable file.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

_BLOCK_RE = re.compile(r"^##\s+Weakest assumption\s*\n(.*?)(?=^##\s|\Z)", re.DOTALL | re.MULTILINE)
_YESNO = re.compile(r"^(?:yes|no)\.?$", re.IGNORECASE)


def _fields(body: str, label: str) -> list[str]:
    return [m.group(1).strip() for m in re.finditer(rf"^[ \t]*-[ \t]*{re.escape(label)}:[ \t]*(.*)$", body, re.MULTILINE)]


def _live_module() -> Any:
    path = Path(__file__).resolve().parent / "live_text.py"
    spec = importlib.util.spec_from_file_location("_spark_live_text", path)
    if spec is None or spec.loader is None:  # pragma: no cover
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_block(text: str) -> list[str]:
    live = _live_module()
    hidden = [f"weakest-assumption block: {p}" for p in live.unterminated(text)]
    text = str(live.live_text(text))
    return hidden + _check_live(text)


def _check_live(text: str) -> list[str]:
    m = _BLOCK_RE.search(text)
    if not m:
        return ["missing '## Weakest assumption' block"]
    body = m.group(1)
    problems: list[str] = []
    if len(re.findall(r"^##[ \t]+Weakest assumption[ \t]*$", text, re.MULTILINE | re.IGNORECASE)) > 1:
        problems.append("more than one '## Weakest assumption' block: keep exactly one")
    for label in ("Assumption", "Cheapest test", "Collapses the idea if wrong", "Changes direction if resolved"):
        if len(_fields(body, label)) > 1:
            problems.append(f"weakest-assumption block: '{label}' appears more than once")
    for label in ("Assumption", "Cheapest test"):
        vs = _fields(body, label)
        v = vs[0] if vs else None
        if v is None:
            problems.append(f"weakest-assumption block: missing '{label}'")
        elif not v or (v.startswith("<") and v.endswith(">")) or (v.startswith("[") and v.endswith("]")):
            problems.append(f"weakest-assumption block: '{label}' is still a placeholder")
    for label in ("Collapses the idea if wrong", "Changes direction if resolved"):
        vs = _fields(body, label)
        v = vs[0] if vs else None
        if v is None:
            problems.append(f"weakest-assumption block: missing '{label}'")
        elif not _YESNO.match(v):
            problems.append(f"weakest-assumption block: '{label}' must be yes or no")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    path = Path(argv[1])
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        print(f"{path}: cannot read: {e}", file=sys.stderr)
        return 2
    problems = check_block(text)
    for p in problems:
        print(f"{path}: {p}")
    if not problems:
        print(f"{path}: uncertainty block ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
