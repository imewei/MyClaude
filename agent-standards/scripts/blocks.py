"""Text functions for the managed block the installer keeps inside a user's own file.

A block is the lines from a begin marker to the end marker. Nothing here touches a character
outside the block, except that put_block ends the user's last line with a newline if it has none.
"""
import re

END = "<!-- agent-standards:end -->"
_BEGIN = re.compile(r"^[ \t]*<!-- agent-standards:begin (\S+) (\S+) -->[ \t]*\r?$", re.MULTILINE)
_END = re.compile(rf"^[ \t]*{re.escape(END)}[ \t]*\r?$", re.MULTILINE)
_ANY = re.compile(r"^[ \t]*<!-- agent-standards:(?:begin|end)\b", re.MULTILINE)  # a line that means to be a marker


class MarkerError(ValueError):
    """The markers do not form exactly one block."""


def find_block(text: str) -> tuple[int, int, str, str] | None:
    """(start, end, scope, version) of the one block, or None. end is past the end line's newline."""
    begins, ends = list(_BEGIN.finditer(text)), list(_END.finditer(text))
    if len(_ANY.findall(text)) != len(begins) + len(ends):
        raise MarkerError("a marker line is damaged")
    if not begins and not ends:
        return None
    if len(begins) != 1 or len(ends) != 1 or ends[0].start() < begins[0].end():
        raise MarkerError(f"expected one begin marker followed by one end marker, "
                          f"found {len(begins)} begin and {len(ends)} end")
    end = ends[0].end()
    if text.startswith("\n", end):
        end += 1
    return begins[0].start(), end, begins[0].group(1), begins[0].group(2)


def put_block(text: str | None, scope: str, version: str, content: str) -> str:
    """Replace the block in place, or append one. None means there is no file yet."""
    body = content if content.endswith("\n") else content + "\n"
    block = f"<!-- agent-standards:begin {scope} {version} -->\n{body}{END}\n"
    if not text:
        return block
    found = find_block(text)
    if found:
        return text[:found[0]] + block + text[found[1]:]
    return text + ("" if text.endswith("\n") else "\n") + block


def drop_block(text: str) -> str:
    """Remove the block and nothing else."""
    found = find_block(text)
    return text if found is None else text[:found[0]] + text[found[1]:]


outside = drop_block  # the user's own lines: the text with the block cut out
