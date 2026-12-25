#!/usr/bin/env python3
"""Write and check the `inputs` block of an eng-feature-dev validation.md.

  validation_inputs.py write [--root DIR] [--data-dir DIR ...] FILE...   print the block
  validation_inputs.py check [--root DIR] validation.md                  exit 0 only if it is current

`check` is the deploy gate and fails closed: it exits 0 only if there is exactly one `status:` line and it says
`pass`, the block parses with no malformed line and lists at least one file, every recorded file still hashes the
same, and every data directory still has the same files with the same hashes. Anything it cannot read or parse is
a problem, never a silent skip. Paths are relative to --root (default: the current directory, the repository
root) and may not leave it. The validation.md argument itself is read relative to the current directory.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

START, END = "<!-- inputs -->", "<!-- /inputs -->"
DIR_MARK = "# data-dir "
HASH_LINE = re.compile(r"([0-9a-f]{64})  (\S.*)")
ENTRY_LINE = re.compile(r"  [0-9a-f]{64}  \S.*")


def inside(root: Path, rel: str) -> Path:
    """`root / rel`, refusing an absolute path or one that resolves outside root."""
    path = (root / rel).resolve()
    if Path(rel).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"outside --root: {rel}")
    return root / rel


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _raise(err: OSError) -> None:
    raise err


def listing(directory: Path) -> list[str]:
    """Sorted `<sha256>  <relative name>` for every file under the directory.

    A symlinked subdirectory is refused: it would hide its contents from the record.
    """
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(directory, onerror=_raise):
        here = Path(dirpath)
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]  # bytecode, rewritten by every run
        for d in dirnames:
            if (here / d).is_symlink():
                raise ValueError(f"symlinked directory in data dir: {(here / d).relative_to(directory).as_posix()}")
        out += [f"{digest(here / f)}  {(here / f).relative_to(directory).as_posix()}" for f in filenames]
    return sorted(out)


def render(files: list[str], data_dirs: list[str], root: Path) -> str:
    lines = [START]
    lines += [f"{digest(inside(root, f))}  {f}" for f in sorted(set(files))]
    for d in sorted(set(data_dirs)):
        entries = listing(inside(root, d))
        if not entries:
            raise ValueError(f"data directory has no files: {d}")
        lines += [f"{DIR_MARK}{d}", *[f"  {e}" for e in entries]]
    return "\n".join([*lines, END])


def parse(text: str) -> tuple[list[tuple[str, str]], dict[str, list[str]]]:
    """The last inputs block as (file hashes, data-dir listings); ValueError on anything malformed."""
    blocks = re.findall(re.escape(START) + r"\n(.*?)" + re.escape(END), text, re.DOTALL)
    if not blocks:
        raise ValueError("no inputs block (write one with: validation_inputs.py write)")
    if text.count(START) != len(blocks) or text.count(END) != len(blocks):
        raise ValueError("unbalanced inputs markers")
    hashes: list[tuple[str, str]] = []
    dirs: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in blocks[-1].splitlines():
        if not line.strip():
            continue
        if line.startswith(DIR_MARK):
            name = line[len(DIR_MARK):]
            if name in dirs:
                raise ValueError(f"duplicate data-dir section: {name}")
            current = dirs[name] = []
        elif ENTRY_LINE.fullmatch(line) and current is not None:
            current.append(line[2:])
        elif (m := HASH_LINE.fullmatch(line)) and current is None:
            hashes.append((m.group(1), m.group(2)))
        else:
            raise ValueError(f"malformed inputs line: {line!r}")
    if not hashes:
        raise ValueError("inputs block lists no files")
    return hashes, dirs


def check(validation: Path, root: Path) -> list[str]:
    try:
        text = validation.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as err:
        return [f"cannot read {validation}: {err}"]
    problems: list[str] = []
    statuses = re.findall(r"^status:[ \t]*(\S*)", text, re.MULTILINE)
    if len(statuses) != 1:
        problems.append(f"expected one status line, found {len(statuses)}")
    elif statuses[0] != "pass":
        problems.append(f"status is {statuses[0] or 'empty'}, not pass")
    try:
        hashes, dirs = parse(text)
    except ValueError as err:
        return [*problems, str(err)]
    for want, rel in hashes:
        try:
            target = inside(root, rel)
            if not target.is_file():
                problems.append(f"missing: {rel}")
            elif digest(target) != want:
                problems.append(f"changed: {rel}")
        except (OSError, ValueError) as err:
            problems.append(f"unverifiable: {rel} ({err})")
    for rel, recorded in dirs.items():
        try:
            target = inside(root, rel)
            if not target.is_dir():
                problems.append(f"missing data-dir: {rel}")
                continue
            now = listing(target)
        except (OSError, ValueError) as err:
            problems.append(f"unverifiable data-dir: {rel} ({err})")
            continue
        if now != recorded:
            names = sorted({e.split("  ", 1)[1] for e in set(now) ^ set(recorded)})
            problems.append(f"data-dir changed: {rel} ({', '.join(names[:3]) or 'duplicate entries'})")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--root", type=Path, default=Path("."))
    w.add_argument("--data-dir", action="append", default=[])
    w.add_argument("files", nargs="+")
    c = sub.add_parser("check")
    c.add_argument("--root", type=Path, default=Path("."))
    c.add_argument("validation", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "write":
        for label, bad in (
            ("file", [f for f in args.files if not (args.root / f).is_file()]),
            ("directory", [d for d in args.data_dir if not (args.root / d).is_dir()]),
        ):
            if bad:
                print(f"not a {label}: {', '.join(bad)}", file=sys.stderr)
                return 2
        try:
            print(render(args.files, args.data_dir, args.root))
        except (OSError, ValueError) as err:
            print(err, file=sys.stderr)
            return 2
        return 0
    problems = check(args.validation, args.root)
    print("\n".join(problems) if problems else "ok: validation.md is current")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
