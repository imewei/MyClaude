#!/usr/bin/env python3
"""Write and check the `inputs` block of an eng-feature-dev validation.md.

  validation_inputs.py write [--root DIR] [--data-dir DIR ...] FILE...   print the block
  validation_inputs.py check [--root DIR] validation.md                  exit 0 only if it is current

`check` is the deploy gate: status is `pass`, every recorded file still hashes the same,
and every file in every data directory still has the same name and hash. Paths are relative to --root
(default: the current directory, the repository root).
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

START, END = "<!-- inputs -->", "<!-- /inputs -->"
DIR_MARK = "# data-dir "


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def listing(directory: Path) -> list[str]:
    """Sorted `<sha256>  <relative name>` for every file under the directory."""
    return sorted(
        f"{digest(p)}  {p.relative_to(directory).as_posix()}" for p in directory.rglob("*") if p.is_file()
    )


def render(files: list[str], data_dirs: list[str], root: Path) -> str:
    lines = [START]
    lines += [f"{digest(root / f)}  {f}" for f in sorted(files)]
    for d in sorted(data_dirs):
        lines.append(f"{DIR_MARK}{d}")
        lines += [f"  {name}" for name in listing(root / d)]
    return "\n".join([*lines, END])


def parse(text: str) -> tuple[list[tuple[str, str]], dict[str, list[str]]] | None:
    blocks = re.findall(re.escape(START) + r"\n(.*?)\n" + re.escape(END), text, re.DOTALL)
    if not blocks:  # the last block wins: a rerun appends a fresh one
        return None
    hashes: list[tuple[str, str]] = []
    dirs: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in blocks[-1].splitlines():
        if line.startswith(DIR_MARK):
            current = dirs.setdefault(line[len(DIR_MARK):], [])
        elif current is not None and line.startswith("  "):
            current.append(line[2:])
        elif (parts := line.split("  ", 1)) and len(parts) == 2:
            current = None
            hashes.append((parts[0], parts[1]))
    return hashes, dirs


def check(validation: Path, root: Path) -> list[str]:
    text = validation.read_text(encoding="utf-8")
    problems: list[str] = []
    status = re.search(r"^status:\s*(\S+)", text, re.MULTILINE)
    if not status or status.group(1) != "pass":
        problems.append(f"status is {status.group(1) if status else 'missing'}, not pass")
    parsed = parse(text)
    if parsed is None:
        return [*problems, "no inputs block (write one with: validation_inputs.py write)"]
    hashes, dirs = parsed
    for want, rel in hashes:
        target = root / rel
        if not target.is_file():
            problems.append(f"missing: {rel}")
        elif digest(target) != want:
            problems.append(f"changed: {rel}")
    for rel, recorded in dirs.items():
        target = root / rel
        now = listing(target) if target.is_dir() else []
        if now != recorded:
            diff = sorted(set(now) ^ set(recorded))
            problems.append(f"data-dir changed: {rel} ({len(diff)} entries differ, e.g. {diff[0].split('  ')[-1]})")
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
        missing = [f for f in args.files if not (args.root / f).is_file()]
        if missing:
            print(f"not a file: {', '.join(missing)}", file=sys.stderr)
            return 2
        absent = [d for d in args.data_dir if not (args.root / d).is_dir()]
        if absent:
            print(f"not a directory: {', '.join(absent)}", file=sys.stderr)
            return 2
        print(render(args.files, args.data_dir, args.root))
        return 0
    problems = check(args.validation, args.root)
    print("\n".join(problems) if problems else "ok: validation.md is current")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
