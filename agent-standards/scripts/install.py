"""Install the agent standards into user-level or project-level instruction files.

    python scripts/install.py user                                  # dry run: show what would change
    python scripts/install.py user --apply [--only claude,codex] [--include-omp]
    python scripts/install.py user --remove --apply                 # take the blocks out again
    python scripts/install.py project <repo> --profile python-jax [--apply]
    python scripts/install.py project <repo> --remove --apply
    python scripts/install.py rollback 20261213-201500-123456789    # undo one run

The rules go into a marked block inside each file (see blocks.py); everything outside the block is
the user's and is left alone. A missing file is created with only the block. The one exception is
~/.config/agent-standards/AGENTS.md, which the installer owns and writes whole.

Lifecycle: preflight (sources fresh, destinations readable and writable, conflicts and symlinks
found, all reported before anything is written) -> verified backups -> atomic per-file
replacement -> read-back verification -> install record. Any failure after the first write rolls
back every file this run touched. All file I/O is bytes, so line endings are never rewritten.
Codex uses $CODEX_HOME when it is set. OMP's global location is unverified, so it is installed
only with --include-omp or --only omp.
"""
import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blocks
from generate_templates import PROFILES, ROOT, USER_TARGETS, render, render_user

TOOLS = {"canonical": "agent-standards/AGENTS.md", "claude": "claude/CLAUDE.md", "codex": "codex/AGENTS.md",
         "antigravity": "antigravity/AGENTS.md", "omp": "omp/AGENTS.md"}
OLD_COPY = ("Policy: agent-standards-user", "Policy: scientific-agent-standards", "# Claude Code integration")
LIMITS = {"antigravity": 24_000, "codex": 32_768}  # bytes each tool reads from one file


@dataclass
class Target:
    dest: Path
    scope: str               # "user" or a profile name; goes into the begin marker
    src: Path                # the file under generated/
    rendered: str            # what the sources render for it now: the block body
    whole: bool = False      # the installer owns the whole file (no block)
    limit: int | None = None


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def select_tools(only: str | None, include_omp: bool) -> list[str]:
    if only is not None:
        names = [n.strip() for n in only.split(",") if n.strip()]
        if not names:  # e.g. an unset shell variable: must not mean "every tool"
            raise SystemExit(f"error: --only is empty; choose from {sorted(TOOLS)}")
        unknown = set(names) - set(TOOLS)
        if unknown:
            raise SystemExit(f"error: unknown tool(s) {sorted(unknown)}; choose from {sorted(TOOLS)}")
    else:
        names = [n for n in TOOLS if n != "omp" or include_omp]
    if "claude" in names and "canonical" not in names:
        names.append("canonical")  # CLAUDE.md imports it
    return [n for n in TOOLS if n in names]


def destination(home: Path, rel: str) -> Path:
    if rel == "codex/AGENTS.md" and os.environ.get("CODEX_HOME"):
        return Path(os.path.abspath(Path(os.environ["CODEX_HOME"]).expanduser())) / "AGENTS.md"  # records must not depend on cwd
    return home / USER_TARGETS[rel]


def writable(path: Path) -> bool:
    p = path.parent
    while not (p.exists() or p.is_symlink()):
        p = p.parent
    return p.is_dir() and os.access(p, os.W_OK)  # a file or a dangling link in the way is not a folder


def user_targets(home: Path, tools: list[str], remove: bool = False) -> list[Target]:
    expected = {} if remove else render_user()  # removing a block needs no rule text
    return [Target(destination(home, TOOLS[t]), "user", ROOT / "generated" / "user" / TOOLS[t],
                   expected.get(TOOLS[t], ""), whole=t == "canonical", limit=LIMITS.get(t)) for t in tools]


def project_targets(repo: Path, profile: str | None) -> list[Target]:
    """AGENTS.md and CLAUDE.md at the repository root. profile is None only when removing."""
    expected = render(profile) if profile else {}
    # Codex and Antigravity both read a project AGENTS.md, so the lower of their limits applies.
    return [Target(repo / name, profile or "", ROOT / "generated" / (profile or "") / name, expected.get(name, ""),
                   limit=min(LIMITS.values()) if name == "AGENTS.md" else None) for name in ("AGENTS.md", "CLAUDE.md")]


def say(*args) -> None:
    """print, except that a closed pipe must not stop an install or a rollback halfway."""
    try:
        print(*args)
    except OSError:
        pass


def codex_override(folder: Path) -> list[str]:
    """Codex looks for AGENTS.override.md before AGENTS.md in its home and in every project directory."""
    override = folder / "AGENTS.override.md"
    if override.is_file() and override.stat().st_size:
        return [f"{override} exists: Codex reads it INSTEAD of AGENTS.md, so the installed file would be ignored"]
    return []


def user_checks(home: Path, tools: list[str]) -> tuple[list[str], list[str]]:
    """Findings that only make sense for a home directory. Returns (blocking, warnings)."""
    blocking = codex_override(destination(home, "codex/AGENTS.md").parent) if "codex" in tools else []
    warnings = []
    # Antigravity and Claude Code combine every rule file they find, so these load alongside ours.
    cumulative = [home / ".gemini/GEMINI.md", home / ".gemini/config/AGENTS.md", home / ".gemini/config/GEMINI.md",
                  *sorted((home / ".gemini/config/rules").glob("*.md")),  # Antigravity scans this flat
                  *sorted((home / ".claude/rules").rglob("*.md"))]        # Claude Code recurses
    for f in cumulative:
        if f.is_file() and f.stat().st_size:
            warnings.append(f"{f} also loads (rules combine): check it for duplicates or conflicts")
    return blocking, warnings


def created_by_installer(home: Path, dest: Path) -> bool:
    """True if the newest live record that put this file's block there also created the file."""
    records = sorted((home / ".config/agent-standards/installs").glob("*.json"), reverse=True)
    for record in records:
        if record.name.endswith(".rolled-back.json"):
            continue
        try:
            entries = json.loads(record.read_text())["entries"]
        except (OSError, ValueError, KeyError):
            continue
        for e in entries:
            if e.get("dest") == str(dest) and e.get("action") != "update block":
                return e.get("action") == "create"
    return False


def imports_canonical(text: str) -> bool:
    """A home (@~/...), relative (@../...) or absolute path counts, anywhere in a line."""
    return re.search(r"@\S*" + re.escape(USER_TARGETS["agent-standards/AGENTS.md"]), text) is not None


def decide(t: Target, current: str | None, version: str, remove: bool, home: Path) -> tuple[str, str | None, str]:
    """(action, new text or None to delete, note) for a file that holds a block."""
    found = blocks.find_block(current) if current else None
    if remove:
        if not found or current is None:
            return "unchanged", current, ""
        text = blocks.drop_block(current)
        return "remove", (None if not text and created_by_installer(home, t.dest) else text), ""
    if current is None:
        return "create", blocks.put_block(None, t.scope, version, t.rendered), ""
    if current == t.rendered:  # a whole-file install by the old installer
        return "convert", blocks.put_block(None, t.scope, version, t.rendered), ""
    text = blocks.put_block(current, t.scope, version, t.rendered)
    if not found:
        return "add block", text, ""
    if text == current:
        return "unchanged", text, ""
    return "update block", text, f"  ({found[2]} {found[3]} -> {t.scope} {version})"


def preflight(targets: list[Target], home: Path, remove: bool):
    """Everything that can be known before writing. Returns (plan, errors, blocking, warnings)."""
    plan, errors, blocking, warnings = [], [], [], []
    version = (ROOT / "VERSION").read_text().strip()
    canonical, seen = None, {}
    if remove:  # real files before links, so that a link to one of them is the target skipped below
        targets = sorted(targets, key=lambda t: t.dest.is_symlink())
    for t in targets:
        dest = t.dest
        if first := seen.get(os.path.realpath(dest)):  # one links to the other, or CODEX_HOME is another tool's folder
            if not remove or first.is_symlink():  # when removing, the real file is enough, if there is one here
                errors.append(f"{dest} and {first} are the same file (a link, or CODEX_HOME set to another tool's folder): make them separate, then rerun")
            continue
        seen[os.path.realpath(dest)] = dest
        if not remove:
            if not t.src.is_file():
                errors.append(f"{t.src} is missing: run scripts/generate_templates.py")
                continue
            if t.src.read_bytes() != t.rendered.encode():
                errors.append(f"{t.src} is stale (differs from its sources): run scripts/generate_templates.py")
                continue
        if not writable(dest):
            errors.append(f"{dest} is not writable")
            continue
        before = current = None
        if dest.exists() or dest.is_symlink():
            if not dest.is_file():
                errors.append(f"{dest} exists but is not a regular file")
                continue
            try:
                before = dest.read_bytes()
                current = before.decode()
            except OSError as exc:
                errors.append(f"{dest}: {exc}")
                continue
            except UnicodeDecodeError:
                errors.append(f"{dest} is not valid UTF-8")
                continue
        if t.whole:
            if remove:
                canonical = {"dest": dest, "before": before}  # decided below, once the others are known
                continue
            action, text, note = ("unchanged" if current == t.rendered else "update" if before is not None else "create",
                                  t.rendered, "")
        else:
            try:
                action, text, note = decide(t, current, version, remove, home)
            except blocks.MarkerError as exc:
                errors.append(f"{dest}: {exc}; fix the markers by hand")
                continue
            mine = blocks.outside(current) if current is not None and action != "convert" else ""
            if imports_canonical(mine) or any(line.startswith(OLD_COPY) for line in mine.splitlines()):
                warnings.append(f"{dest} contains an older copy of the standards outside a block; remove those lines by hand")
            size = len(text.encode()) if text else 0
            if not remove and t.limit and size > t.limit:
                warnings.append(f"{dest} would be {size:,} bytes, over the {t.limit:,}-byte limit; "
                                "rules at the end of the file may be cut off")
        if action != "unchanged" and before is not None and not os.access(dest, os.W_OK):
            errors.append(f"{dest} is read-only")
        if dest.is_symlink() and action != "unchanged":
            blocking.append(f"{dest} is a symlink to {os.readlink(dest)}: this would replace the link "
                            "with a file (a later rollback restores the content, not the link). "
                            "Update the link's target yourself, or rerun with --force.")
        plan.append({"dest": dest, "action": action, "note": note, "before": before,
                     "text": None if text is None else text.encode()})

    if canonical and not errors:  # kept while ~/.claude/CLAUDE.md, as this run leaves it, still imports it
        claude = destination(home, "claude/CLAUDE.md")
        planned = next((i for i in plan if i["dest"] == claude), None)
        try:
            left = (planned["text"] or b"") if planned else claude.read_bytes() if claude.is_file() else b""
        except OSError as exc:
            return plan, [f"{claude}: {exc}"], blocking, warnings
        keep = imports_canonical(left.decode(errors="replace"))
        if keep and canonical["before"] is not None:
            warnings.append(f"{claude} still imports {canonical['dest']}; it was kept")
        gone = canonical["before"] is None
        if canonical["dest"].is_symlink() and not keep and not gone:
            blocking.append(f"{canonical['dest']} is a symlink to {os.readlink(canonical['dest'])}: removing it deletes the link. "
                            "Delete it yourself, or rerun with --force.")
        plan.insert(0, {**canonical, "note": "", "action": "unchanged" if keep or gone else "remove",
                        "text": canonical["before"] if keep else None})
    return plan, errors, blocking, warnings


UMASK = os.umask(0)
os.umask(UMASK)


def atomic_write(dest: Path, data: bytes, new_mode: int = 0o666 & ~UMASK) -> None:
    """new_mode is for a file that does not exist yet; an existing one keeps its own."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    mode = dest.stat().st_mode & 0o7777 if dest.is_file() else new_mode  # mkstemp's own is owner-only
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.tmp-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def as_left(dest: Path, installed_sha256: str | None) -> bool:
    """Is the file still in the state the run left it? A symlink never is."""
    if installed_sha256 is None:
        return not dest.exists() and not dest.is_symlink()
    return dest.is_file() and not dest.is_symlink() and sha(dest.read_bytes()) == installed_sha256


def still_imported_by(dest: Path, left: list[Path]) -> Path | None:
    """The CLAUDE.md that needs dest. left: the files this undo left alone. Entries put the imported file
    first, so undo reaches it after the CLAUDE.md."""
    rel = Path(USER_TARGETS["agent-standards/AGENTS.md"])
    if dest.parts[-len(rel.parts):] != rel.parts:  # not the canonical file, so perhaps a project's
        claude = dest.with_name("CLAUDE.md")
        needs = dest.name == "AGENTS.md" and claude in left and claude.is_file()
        return claude if needs and re.search(r"@(\./)?AGENTS\.md", claude.read_text(errors="replace")) else None
    claude = dest.parents[len(rel.parts) - 1] / USER_TARGETS["claude/CLAUDE.md"]
    return claude if claude.is_file() and imports_canonical(claude.read_text(errors="replace")) else None


def restore(entries: list[dict], same_run: bool = False) -> list[tuple[dict, str]]:
    """Undo entries newest first. Returns (entry, problem) for each one left for the user to sort out.

    same_run: the run that recorded the entries is undoing them. It records each one just before its
    write, so the last one may never have been written; a created file that is absent is then no problem.
    """
    problems = []
    for e in reversed(entries):
        dest = Path(e["dest"])
        try:
            if not as_left(dest, e["installed_sha256"]):  # the user got there first: theirs wins
                # ...unless it is the original already: never written, or put back by an interrupted rollback.
                # A created file that is gone stays a problem in a later rollback (the user removed it).
                if not ((same_run or e.get("backup_sha256")) and as_left(dest, e.get("backup_sha256"))):
                    problems.append((e, f"{dest} changed after installation; left as is"))
            elif e["backup"]:
                if not dest.parent.is_dir():
                    problems.append((e, f"{dest.parent} no longer exists; {dest} not restored"))
                    continue
                original = Path(e["backup"]).read_bytes()
                if e.get("backup_sha256") and sha(original) != e["backup_sha256"]:  # records before this field have none
                    problems.append((e, f"backup {e['backup']} changed since the install; {dest} not restored"))
                    continue
                atomic_write(dest, original, Path(e["backup"]).stat().st_mode & 0o7777)
                say(f"restored   {dest}")
            elif dest.is_file():
                left = [Path(p["dest"]) for p, _ in problems]
                if importer := still_imported_by(dest, left):
                    problems.append((e, f"{importer} still imports {dest}; left as is"))
                    continue
                dest.unlink()
                say(f"removed    {dest}")
        except OSError as exc:
            problems.append((e, f"{dest}: {exc}"))
    return problems


def write_record(path: Path, stamp: str, entries: list[dict], finished: bool = True) -> None:
    record = {"stamp": stamp, "version": (ROOT / "VERSION").read_text().strip(), "finished": finished, "entries": entries}
    atomic_write(path, json.dumps(record, indent=2).encode())


def apply(plan: list[dict], home: Path) -> int:
    now = time.time_ns()  # one reading, in UTC: stamps must sort in the order they were made
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now // 1_000_000_000)) + f"-{now % 1_000_000_000:09d}"
    base = home / ".config/agent-standards"
    changed = [i for i in plan if i["action"] != "unchanged"]
    entries: list[dict] = []
    record_file = base / "installs" / f"{stamp}.json"
    try:
        for item in changed:
            dest, before, backup = item["dest"], item["before"], None
            if before is not None:
                backup = base / "backups" / stamp / f"{sum(1 for e in entries if e['backup']) + 1}-{dest.name}"
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dest, backup, follow_symlinks=True)
            if backup:
                if backup.read_bytes() != before:
                    raise OSError(f"backup of {dest} did not verify")
                say(f"backup     {dest} -> {backup}")
            # Recorded, on disk too, before the write: an interrupt or a kill between the write and the
            # record would leave a changed file that the rollback does not know about.
            entries.append({"dest": str(dest), "backup": str(backup) if backup else None,
                            "backup_sha256": None if before is None else sha(before), "action": item["action"],
                            "installed_sha256": None if item["text"] is None else sha(item["text"])})
            write_record(record_file, stamp, entries, finished=False)
            # shortcut: an edit saved during the write itself is still lost; closing that needs file locks
            if (dest.read_bytes() if dest.is_file() else None) != before:
                entries.pop()  # not written, so nothing to undo
                raise OSError(f"{dest} changed since it was checked")
            if item["text"] is None:
                dest.unlink()
            else:
                atomic_write(dest, item["text"])
            say(f"{item['action']:<12} {dest}")
        for e in entries:
            if not as_left(Path(e["dest"]), e["installed_sha256"]):
                raise OSError(f"{e['dest']} did not verify after writing")
        if entries:
            write_record(record_file, stamp, entries)
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - any failure, Ctrl-C included, must roll back what was written
        say(f"error: {exc or type(exc).__name__}\nrolling back this run's changes")
        problems = restore(entries, same_run=True)
        for _, p in problems:
            say("ROLLBACK PROBLEM:", p)
        if not problems:
            with contextlib.suppress(OSError):
                record_file.unlink()
        else:  # keep what is needed to finish the job later, in the order it was recorded
            left = [e for e, _ in problems]
            try:
                write_record(record_file, stamp, [e for e in entries if e in left])
                say(f"{len(problems)} file(s) not undone; sort them out and run: python scripts/install.py rollback {stamp}")
            except OSError as err:
                say(f"could not record them ({err}); the original files are in {base / 'backups' / stamp}")
        return 3
    if entries:
        say(f"done; undo with: python scripts/install.py rollback {stamp}")
    else:
        say("nothing to change")
    return 0


def rollback(home: Path, stamp: str) -> int:
    if not re.fullmatch(r"\d{8}-\d{6}-\d{9}", stamp):  # not a path: a record names files to restore or delete
        print(f"error: {stamp!r} is not a stamp such as 20261213-201500-123456789")
        return 1
    record = home / ".config/agent-standards/installs" / f"{stamp}.json"
    if not record.is_file():
        print(f"error: no install record {record}")
        return 1
    data = json.loads(record.read_text())
    problems = restore(data["entries"], same_run=not data.get("finished", True))  # a killed run may not have written its last one
    for _, p in problems:
        say("ROLLBACK PROBLEM:", p)
    if not problems:
        record.rename(record.with_suffix(".rolled-back.json"))
        return 0
    left = [e for e, _ in problems]  # keep only these, so a retry handles just what was left alone
    atomic_write(record, json.dumps({**data, "entries": [e for e in data["entries"] if e in left]}, indent=2).encode())
    say(f"{len(left)} file(s) left alone; sort them out and rerun: python scripts/install.py rollback {stamp}")
    return 1


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--home", type=Path, default=Path.home(), help=argparse.SUPPRESS)  # for tests
    change = argparse.ArgumentParser(add_help=False)
    change.add_argument("--apply", action="store_true", help="write files (default is a dry run)")
    change.add_argument("--remove", action="store_true", help="take the block out instead of installing it")
    change.add_argument("--force", action="store_true", help="go ahead despite blocking findings")
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    user = sub.add_parser("user", parents=[change, common], help="the files in your home directory")
    user.add_argument("--only", help=f"comma-separated subset of: {', '.join(TOOLS)}")
    user.add_argument("--include-omp", action="store_true", help="also install to the unverified OMP location")
    proj = sub.add_parser("project", parents=[change, common], help="AGENTS.md and CLAUDE.md in one repository")
    proj.add_argument("repo", type=Path)
    proj.add_argument("--profile", choices=PROFILES, help="required unless --remove is given")
    undo = sub.add_parser("rollback", parents=[common], help="undo one run")
    undo.add_argument("stamp")
    args = ap.parse_args(argv)

    if args.cmd == "rollback":
        return rollback(args.home, args.stamp)
    blocking: list[str] = []
    warnings: list[str] = []
    if args.cmd == "project":
        if not args.remove and not args.profile:
            ap.error("project needs --profile (or --remove)")
        repo = args.repo.resolve()
        if not repo.is_dir():
            print(f"error: {repo} is not a directory")
            return 1
        targets = project_targets(repo, None if args.remove else args.profile)
        if not args.remove:
            blocking = codex_override(repo)
    else:
        tools = select_tools(args.only, args.include_omp or (args.remove and not args.only))
        targets = user_targets(args.home, tools, args.remove)
        if not args.remove:
            blocking, warnings = user_checks(args.home, tools)
    plan, errors, more_blocking, more_warnings = preflight(targets, args.home, args.remove)
    for item in plan:
        print(f"{item['action']:<12} {item['dest']}{item['note']}")
    for w in warnings + more_warnings:
        print("warning:", w)
    for b in blocking + more_blocking:
        print("BLOCKING:", b)
    for e in errors:
        print("error:", e)
    if errors:
        print("Preflight failed: nothing written.")
        return 1
    if not args.apply:
        print("Dry run: nothing written. " + ("Resolve the blocking findings first; --apply alone will refuse."
              if blocking or more_blocking else "Rerun with --apply to make these changes."))
        return 0
    if (blocking or more_blocking) and not args.force:
        print("Nothing written. Resolve the blocking findings, or rerun with --force.")
        return 2
    return apply(plan, args.home)


if __name__ == "__main__":
    sys.exit(main())
