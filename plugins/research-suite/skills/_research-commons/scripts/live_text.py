#!/usr/bin/env python3
"""Live text of a markdown artifact: what a reader actually sees as content.

HTML comments and fenced code blocks (``` or ~~~) are template examples, not
declarations. Every research-spark checker reads headings, fields and ids from
`live_text(text)` so a required declaration cannot be satisfied by an example.
Removed characters become blanks and newlines are kept, so line numbers and
heading positions in the result match the original file. Inline code spans stay.

One pass over the lines, following CommonMark for fences: an opening fence has
0 to 3 spaces of indent and a run of 3 or more backticks or tildes; the closing
fence has 0 to 3 spaces of indent, the same character, a run at least as long
as the opener, and nothing else on the line. Comment delimiters are recognised
only outside fenced code, so a fenced example may contain a literal `<!--`.

shortcut: backticks inside an info string and nested block-quote or list indent
are not modelled; upgrade if an artifact format ever needs them.
"""

from __future__ import annotations

import re

_FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_FENCE_CLOSE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*$")


def _scan(text: str) -> tuple[str, list[str]]:
    out: list[str] = []
    problems: list[str] = []
    fence = ""
    in_comment = False
    for line in text.split("\n"):
        if fence:
            close = _FENCE_CLOSE.match(line)
            if close and close.group(1)[0] == fence[0] and len(close.group(1)) >= len(fence):
                fence = ""
            out.append(" " * len(line))
            continue
        if not in_comment:
            opener = _FENCE_OPEN.match(line)
            if opener:
                fence = opener.group(1)
                out.append(" " * len(line))
                continue
        kept: list[str] = []
        pos = 0
        while pos < len(line):
            if in_comment:
                end = line.find("-->", pos)
                if end < 0:
                    kept.append(" " * (len(line) - pos))
                    pos = len(line)
                else:
                    kept.append(" " * (end + 3 - pos))
                    pos = end + 3
                    in_comment = False
            else:
                start = line.find("<!--", pos)
                if start < 0:
                    kept.append(line[pos:])
                    pos = len(line)
                else:
                    kept.append(line[pos:start])
                    in_comment = True
                    pos = start + 4
                    kept.append("    ")
        out.append("".join(kept))
    if in_comment:
        problems.append("an HTML comment is never closed, so the rest of the file is hidden")
    if fence:
        problems.append("a fenced code block is never closed, so the rest of the file is hidden")
    return "\n".join(out), problems


def live_text(text: str) -> str:
    """Return `text` with HTML comments and fenced blocks blanked out (line count preserved)."""
    return _scan(text)[0]


def unterminated(text: str) -> list[str]:
    """Findings for a comment or fence that never closes (it would hide the rest of the file)."""
    return _scan(text)[1]
