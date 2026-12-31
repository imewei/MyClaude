#!/usr/bin/env python3
"""PostToolUse hook for science-suite Bash operations.

Checks compute job output for NaN/Inf indicating numerical instability.
"""

import json
import re
import shlex
import sys

from _hook_io import read_payload, wrap_context

# Bare word-boundary match so numpy/Julia/pandas whitespace-delimited output
# (e.g. "[ 1.  nan  2.]", "r_hat  nan") is caught. To avoid flagging
# "grep -rn nan src/", lines that look like a search-command invocation are
# skipped entirely rather than requiring nan/inf to sit next to punctuation.
SEARCH_CMD_RE = re.compile(r"(?:^\s*|[|;&$]\s*|\b(?:git|xargs|time|sudo)(?:\s+-\S+)*\s+)(?:grep|rg|ripgrep|ag|ack|fd|find)\s")
NAN_TOKEN = re.compile(r"(?<![\w.])(?<!\w-)-?nan\b(?!-\w)", re.IGNORECASE)
INF_TOKEN = re.compile(r"(?<![\w.])(?<!\w-)-?inf(?:inity)?\b(?!-\w)", re.IGNORECASE)
NUMERIC_BOUNDARY_CHARS = set("[](){}=:,.")
NEIGHBOUR_LEFT = re.compile(r"(?<![\w.])-?(?:nan|inf(?:inity)?)$", re.IGNORECASE)
NEIGHBOUR_RIGHT = re.compile(r"[+-]?(?:\d|(?:nan|inf(?:inity)?)j?\b(?!-\w))", re.IGNORECASE)  # j: "(nan+nanj)"
METRIC = r"(?:loss|residual|energy|error|grad(?:ient)?|norm|acc(?:uracy)?|r_?hat|rmse|mse|mae|mean|std)"
# "loss nan" may follow anything; "loss is nan" must open the line or follow a field, not sit inside a sentence.
METRIC_LEFT = re.compile(
    rf"(?:^|[\s_/(]){METRIC}$|(?:^|[\])}}:|;,>\d-])\s*(?:(?:the|train(?:ing)?|val(?:idation)?|test|total)[\s_]+)*{METRIC}\s+is$",
    re.IGNORECASE,
)
LIST_LEFT = re.compile(r"(?:\d\.?|(?<![\w.])(?:nan|inf(?:inity)?))\s*,$", re.IGNORECASE)
LIST_RIGHT = re.compile(r",\s*[+-]?(?:\.?\d|(?:nan|inf(?:inity)?)\b)", re.IGNORECASE)
# Prose: the pair "NaN/Inf", and a line that ends in "becomes NaN" or "without NaN".
PAIR = re.compile(r"\b(?:nan|inf(?:inity)?)/(?:nan|inf(?:inity)?)\b", re.IGNORECASE)
PROSE_LEFT = re.compile(r"\b(?:becomes?|became|without|no|not|or|and|to|for|as|of|than|if)$", re.IGNORECASE)


def _in_numeric_context(line: str, start: int, end: int) -> bool:
    """A nan/inf token counts only if it sits in a numeric-looking context: end of line; a value slot
    on the left (digit, "=", ":", aligned column); a metric name on the left with punctuation or a gap
    on the right; or numeric-looking neighbours on both sides. This excludes ordinary prose like
    "fix nan handling" and "(NaN loss, ...)".
    """
    if any(m.start() <= start < m.end() for m in PAIR.finditer(line)):
        return False
    left, right = line[:start], line[end:]
    ls, rs = left.rstrip(" \t"), right.lstrip(" \t")
    # A value slot on the left ("loss: nan at step 3", aligned column) or end of line is enough;
    # other punctuation also occurs in prose ("(NaN loss", "NaN, tracer errors"), so it needs both sides.
    if not rs and PROSE_LEFT.search(ls):
        return False
    if not rs or (ls and (ls[-1].isdigit() or ls[-1] in "=:" or len(left) - len(ls) >= 2)):
        return True
    gap_right = len(right) - len(rs) >= 2
    if METRIC_LEFT.search(ls) and (gap_right or rs[0] in ",.;()"):  # "loss nan, lr 1e-3", "Loss is NaN (step 4)"
        return True
    # A list item needs a numeric neighbour: "[1.0, nan, 2.0]" counts, "shape, dtype, NaN, units" does not.
    if (ls[-1:] == "," or rs[0] == ",") and not (LIST_LEFT.search(ls) or LIST_RIGHT.match(rs)):
        return False
    left_ok = not ls or ls[-1] in NUMERIC_BOUNDARY_CHARS or NEIGHBOUR_LEFT.search(ls)
    right_ok = rs[0] in NUMERIC_BOUNDARY_CHARS or gap_right or NEIGHBOUR_RIGHT.match(rs)
    return bool(left_ok and right_ok)


SEARCHERS = {"grep", "rg", "ripgrep", "ag", "ack", "fd", "find", "ls", "echo", "cd"}
READERS = {"cat", "sed", "head", "tail", "cut", "sort", "uniq", "wc", "nl"}
DATA_FILE = re.compile(r"\.(?:log|out|err|txt|csv|tsv|dat|json|jsonl)$", re.IGNORECASE)
SOURCE_FILE = re.compile(r"\.(?:md|rst|tex|py|jl|ipynb|toml|ya?ml|diff|patch)$", re.IGNORECASE)


# Substitutions, and options with which find, fd and rg run another program.
EXECUTES = re.compile(r"\$\(|`|[<>]\(|\s-{1,2}(?:exec|execdir|exec-batch|ok|okdir|pre|x|X)\b")
MATCH_FINDERS = {"grep", "rg", "ripgrep", "ag", "ack"}
# "src/a.py:12:" or "src/a.py-12-", as grep prints it.
SOURCE_MATCH = re.compile(r"^[^\s:]+\.(?:md|rst|tex|py|jl|ipynb|toml|ya?ml|diff|patch)(?::|-\d+-)", re.IGNORECASE)


def drop_source_text(command: str, output: str) -> str:
    """The output without the text that the command only quoted from source files; a NaN there was not computed."""
    if not shows_only_source(command):
        return output
    if searches_a_folder(command):  # the matches can come from logs too: keep every line not from a source file
        return "\n".join(line for line in output.splitlines() if not SOURCE_MATCH.match(line))
    return ""


def searches_a_folder(command: str) -> bool:
    """True if a grep-like part does more than search one source file, so only its output shows which files matched."""
    for operator, name, args in command_parts(command):
        operands = [a for a in args if not a.startswith("-")]
        if name in MATCH_FINDERS and operator != "|" and not (len(operands) == 2 and SOURCE_FILE.search(operands[1])):
            return True
    return False


def command_parts(command: str) -> list[tuple[str, str, list[str]]]:
    """(operator before it, program, arguments) of each part of a shell command. ValueError on an open quote."""
    lexer = shlex.shlex(re.sub(r"\d?>&\d|\d?>\s*/dev/null", "", command).replace("\n", ";"), posix=True, punctuation_chars=";|&")
    lexer.whitespace_split, lexer.commenters = True, ""
    parts: list[tuple[str, list[str]]] = [("", [])]
    for token in lexer:
        if set(token) <= set(";|&"):
            parts.append((token, []))
        else:
            parts[-1][1].append(token)
    named = [(operator, words[0].rsplit("/", 1)[-1], words[1:]) for operator, words in parts if words]
    return [
        (operator, "grep", args[args.index("grep") + 1 :]) if name == "git" and "grep" in args else (operator, name, args)
        for operator, name, args in named
    ]


def shows_only_source(command: str) -> bool:
    """True if every part of the command only searches or prints text, and none names a data or log file."""
    if EXECUTES.search(command):
        return False
    try:
        parts = command_parts(command)
    except ValueError:
        return False
    for operator, name, args in parts:
        if any(DATA_FILE.search(a) for a in args):
            return False
        if name == "git":
            if not {"diff", "show", "log", "status"} & set(args):
                return False
        elif name in READERS:
            files = [a for a in args if not a.startswith("-") and not a.lstrip("+").isdigit()]
            files = files[1:] if name == "sed" else files  # sed's first operand is its script
            if operator != "|" and not (files and all(SOURCE_FILE.search(a) for a in files)):
                return False
        elif name not in SEARCHERS:
            return False
    return bool(parts)


def extract_output(payload: dict) -> str:
    """Concatenate the Bash tool_response text fields."""
    response = payload.get("tool_response")
    if isinstance(response, str):
        return response
    if not isinstance(response, dict):
        return ""
    parts = [response.get(key) for key in ("stdout", "output", "stderr")]
    return "\n".join(p for p in parts if isinstance(p, str) and p)


def check_numerical_integrity(output: str) -> list:
    """Scan output for NaN/Inf appearing as numeric values, skipping search-command lines."""
    saw_nan = saw_inf = False
    for line in output.splitlines():
        if SEARCH_CMD_RE.search(line):
            continue
        if not saw_nan:
            saw_nan = any(_in_numeric_context(line, m.start(), m.end()) for m in NAN_TOKEN.finditer(line))
        if not saw_inf:
            saw_inf = any(_in_numeric_context(line, m.start(), m.end()) for m in INF_TOKEN.finditer(line))

    warnings = []
    if saw_nan:
        warnings.append("'nan' appears as a numeric value in the command output")
    if saw_inf:
        warnings.append("'inf' appears as a numeric value in the command output")
    return warnings


def main() -> None:
    """Check Bash output for numerical issues."""
    try:
        payload = read_payload()
        tool_input = payload.get("tool_input")
        command = tool_input.get("command") if isinstance(tool_input, dict) else None
        output = extract_output(payload)
        if isinstance(command, str):
            output = drop_source_text(command, output)
        warnings = check_numerical_integrity(output)

        result = {}
        if warnings:
            # A regex scan can warn on a hit; it cannot certify absence, so no
            # "clean" claim is emitted on the no-warnings path.
            ctx = "Numerical integrity check: " + "; ".join(warnings) + " — verify the computation did not diverge."
            result.update(wrap_context("PostToolUse", ctx))

        json.dump(result, sys.stdout)
    except Exception as e:
        print(f"PostToolUse hook error: {e}", file=sys.stderr)
        json.dump(
            {},
            sys.stdout,
        )


if __name__ == "__main__":
    main()
