"""claude-obsidian engine access, note checks and the ingest bundle (stdlib only).

Nothing here writes into the vault. The bundle is handed to the engine's own
`workflow inspect` and `workflow apply`, which own every write under wiki/ and .raw/.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import drj_nnw as nnw

ASSETS = Path(__file__).resolve().parents[1] / "assets"
TESTED_ENGINE = "3.1"  # major.minor of the engine the bundle shape was run against
STATUSES = {
    "seed",
    "active",
    "developing",
    "mature",
    "evergreen",
    "answered",
    "provisional",
    "contested",
    "superseded",
    "deprecated",
    "archived",
}
EVIDENCE = ["metadata", "abstract", "partial", "full"]  # E0..E3, weakest first
SOURCE_LEDGER = "wiki/meta/ledgers/source-ledger.json"
CLAIM_LEDGER = "wiki/meta/ledgers/claim-ledger.json"
INDEX, LOG, HOT = "wiki/index.md", "wiki/log.md", "wiki/hot.md"
HOT_WORDS, HOT_BYTES = 480, 7900  # the engine refuses more than 500 words or 8 KiB


class VaultError(RuntimeError):
    """The vault, the engine or a drafted note is not fit for an ingest."""


class Engine:
    def __init__(self, root: str) -> None:
        self.root = Path(root).expanduser()
        self.script = self.root / "scripts" / "claude-obsidian.py"
        if not root or not self.script.is_file():
            raise VaultError(
                f"claude-obsidian engine not found at {root!r} (expected scripts/claude-obsidian.py): set engine_root"
            )

    def cli(self, *args: str) -> tuple[int, str, str]:
        p = subprocess.run(
            [sys.executable, str(self.script), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        return p.returncode, p.stdout, p.stderr.strip()

    def source_id(self, kind: str, loc: str) -> str:
        """The ledger key, from the engine's own function: a copy here would drift from it."""
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        try:
            fn = importlib.import_module("claude_obsidian.ledgers").stable_source_id
        except (ImportError, AttributeError) as e:
            raise VaultError(
                f"this claude-obsidian engine has no ledgers.stable_source_id: {e}"
            ) from e
        return str(fn(kind, loc, None))

    def doctor(self, vault: Path) -> dict[str, Any]:
        rc, out, err = self.cli("doctor", "--vault", str(vault))
        try:
            report = json.loads(out)
        except ValueError as e:
            raise VaultError(
                f"doctor gave no report (exit {rc}): {err or out[:200]}"
            ) from e
        return dict(report)

    def lint_total(self, vault: Path) -> int | None:
        """Number of lint findings, or None when the report cannot be read."""
        _, out, _ = self.cli(
            "lint",
            "--vault",
            str(vault),
            "--format",
            "json",
            "--frontmatter-policy",
            "generated",
        )
        try:
            counts = json.loads(out)["summary"]["category_counts"]
            return int(sum(counts.values()))
        except (ValueError, KeyError, TypeError):
            return None


def readiness(engine: Engine, vault: Path) -> tuple[list[str], list[str]]:
    """(problems that stop an ingest, warnings). Never adopts or repairs."""
    if not vault.is_dir():
        return [f"vault folder does not exist: {vault}"], []
    report = engine.doctor(vault)
    if report.get(
        "legacy_layout"
    ):  # one cause; the missing files below all follow from it
        return [
            "the vault is not adopted by claude-obsidian (no .claude-obsidian.json): adoption is a setup step"
        ], []
    problems = [
        f"doctor check failed: {name}"
        for name, ok in report.get("checks", {}).items()
        if not ok and name != "mutation_lock_held"
    ]
    if not report.get("ok"):
        problems.append("doctor reports the vault is not ready")
    # doctor passes a vault that only has the folders; ingest also needs both ledgers.
    for rel in (SOURCE_LEDGER, CLAIM_LEDGER, INDEX, LOG, HOT):
        if not (vault / rel).is_file():
            problems.append(f"missing {rel}")
    for rel in (SOURCE_LEDGER, CLAIM_LEDGER):
        if (vault / rel).is_file():
            try:
                json.loads((vault / rel).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                problems.append(f"{rel} is not readable JSON")
    version = str(report.get("version", ""))
    warnings = []
    if not version.startswith(TESTED_ENGINE + "."):
        warnings.append(
            f"engine version {version or 'unknown'} differs from the tested {TESTED_ENGINE}.x: review the first plan with care"
        )
    return problems, warnings


def filed_check(engine: Engine, sources: Any) -> Callable[[str, str], bool]:
    """(key, url) -> is this publication in the source ledger already?

    Another tool may have filed it under its publisher URL, so the DOI or arXiv id inside each
    ledger locator counts as well as the engine's own id.
    """
    aliases = set()
    for rec in sources.values():
        loc = str((rec.get("origin") or {}).get("locator", ""))
        if loc.startswith("http"):
            ids = nnw.identify("", loc)
            aliases |= {f"{k}:{ids[k]}" for k in ("doi", "arxiv") if ids[k]}

    def filed(key: str, url: str) -> bool:
        # by its identity, and by its own URL: an earlier filing may not have known the DOI
        keys = [key, f"url:{nnw.canonical_url(url)}"] if url else [key]
        return key in aliases or any(
            engine.source_id(*nnw.locator(k, url)) in sources for k in keys
        )

    return filed


def ledger_sources(vault: Path) -> dict[str, Any]:
    text = (vault / SOURCE_LEDGER).read_text(encoding="utf-8")
    return dict(json.loads(text).get("sources", {}))


def checked_text(text: str) -> str:
    """The note without HTML comments and without the user's own "Journal reflection" section."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    # a heading or template line quoted in a code block is only text
    text = re.sub(r"^```.*?^```[ \t]*$", "code", text, flags=re.MULTILINE | re.DOTALL)
    return re.sub(
        r"^## Journal reflection[ \t]*$.*?(?=^#{1,2} |\Z)",
        "",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )


def empty_sections(text: str) -> list[str]:
    """Headings with nothing under them before the next heading of the same or a higher level."""
    lines = [line for line in text.split("\n") if line.strip()]
    empty = []
    for line, after in zip(lines, [*lines[1:], ""], strict=True):
        h, n = re.match(r"(#{2,6}) (.*)", line), re.match(r"(#{1,6}) ", after)
        if h and (not after or (n and len(n[1]) <= len(h[1]))):
            empty.append(h[2].strip())
    return empty


def template_lines(page_type: str) -> set[str]:
    """Body lines of the note template that a finished note must have replaced."""
    name = "paper.md" if page_type == "source" else "digest.md"
    body = (ASSETS / name).read_text(encoding="utf-8").split("\n---\n", 1)[1]
    return {
        line.strip()
        for line in body.split("\n")
        if line.strip() and not line.startswith("##")
    }


def page_name(title: str, key: str) -> str:
    """A file name Obsidian and the engine accept, readable where the title allows."""
    name = (
        " ".join(re.sub(r'[\\/:*?"<>|#^\[\]]', " ", title).split())
        .strip(". ")[:100]
        .strip(". ")
    )
    return name or re.sub(r"[^A-Za-z0-9.-]+", "_", key)[:100]


def frontmatter(text: str) -> dict[str, str]:
    """Top-level `key: value` pairs of a note's frontmatter (no YAML library: stdlib only)."""
    m = re.match(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", text, re.DOTALL)
    if not m:
        raise VaultError("frontmatter is missing or not closed with ---")
    fields = {}
    for line in m.group(1).splitlines():
        km = re.match(r"([A-Za-z_][\w-]*):\s*(.*)$", line)
        if km:
            fields[km.group(1)] = km.group(2).strip().strip("\"'")
    return fields


def check_note(
    text: str, page_type: str, evidence: str | None = None, external: bool = False
) -> list[str]:
    """Problems that stop a drafted note from being filed."""
    try:
        fm = frontmatter(text)
    except VaultError as e:
        return [str(e)]
    problems = [
        f"frontmatter lacks {k}"
        for k in ("title", "type", "status", "created", "updated", "tags")
        if k not in fm
    ]
    if fm.get("type") != page_type:
        problems.append(f"type is {fm.get('type')!r}, must be {page_type!r}")
    if "title" in fm and not fm["title"]:
        problems.append("title is empty")
    if fm.get("status") not in STATUSES:
        problems.append(f"status {fm.get('status')!r} is not in the vault's vocabulary")
    for k in ("created", "updated"):
        if k in fm and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", fm[k]):
            problems.append(f"{k} is not a date")
    if "YYYY-MM-DD" in text:
        problems.append("template placeholder YYYY-MM-DD left in the note")
    ours = checked_text(text)
    left = template_lines(page_type) & {line.strip() for line in ours.split("\n")}
    problems += [f"template text left in the note: {line!r}" for line in sorted(left)]
    problems += [
        f"empty section {name!r}: fill it or delete the heading"
        for name in empty_sections(ours)
    ]
    if page_type == "source":
        level = fm.get("evidence_level", "")
        if level not in EVIDENCE:
            problems.append(
                f"evidence_level {level!r} must be one of {', '.join(EVIDENCE)}"
            )
        elif level == "metadata":
            problems.append(
                "metadata-only records get no paper note: list them in the digest's reading queue"
            )
        elif evidence == "E0":
            problems.append(
                "only metadata was retrieved for this article: no paper note without an abstract"
            )
        elif EVIDENCE.index(level) > 1 and not external:
            problems.append(
                f"evidence_level {level!r} claims more than the RSS abstract: name what was read in external_evidence"
            )
    return problems


def _insert_links(text: str, heading: str, links: list[str]) -> str:
    """Add catalog links under a `## heading`, creating the section when it is absent."""
    new = [
        f"- [[{link}]]"
        for link in links
        if f"[[{link}]]" not in text and f"[[{link}|" not in text
    ]
    if not new:
        return text
    lines = text.rstrip("\n").split("\n")
    at = next(
        (
            i
            for i, line in enumerate(lines)
            if line.strip().lower() == f"## {heading}".lower()
        ),
        None,
    )
    if at is None:
        return "\n".join([*lines, "", f"## {heading}", "", *new]) + "\n"
    end = next(
        (i for i in range(at + 1, len(lines)) if lines[i].startswith("## ")), len(lines)
    )
    body = [
        line
        for line in lines[at + 1 : end]
        if line.strip() and not re.fullmatch(r"- No \w+ indexed yet\.", line.strip())
    ]
    return (
        "\n".join([*lines[: at + 1], "", *body, *new, "", *lines[end:]]).rstrip("\n")
        + "\n"
    )


def _log_entry(text: str, entry: str) -> str:
    """Put the batch entry above every existing entry, keeping the old lines in order."""
    m = re.search(r"^## \[", text, re.MULTILINE)
    if not m:
        return text.rstrip("\n") + "\n\n" + entry
    return text[: m.start()] + entry + "\n" + text[m.start() :]


def _hot(text: str, section: str) -> str:
    """Replace this skill's own section of the hot cache and leave the rest alone."""
    block = f"## Research journal\n\n{section.strip()}\n"
    pattern = re.compile(
        r"^## Research journal\n.*?(?=^## |\Z)", re.MULTILINE | re.DOTALL
    )
    out = (
        pattern.sub(block + "\n", text, count=1)
        if pattern.search(text)
        else text.rstrip("\n") + "\n\n" + block
    )
    return out.rstrip("\n") + "\n"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_bundle(
    vault: Path,
    engine: Engine,
    *,
    operation_id: str,
    utc_date: str,
    local_date: str,
    papers: list[dict[str, Any]],
    digest_page: str,
    digest_text: str,
    hot_text: str | None,
) -> dict[str, Any]:
    """One ingest transaction: paper notes, raw captures, digest, catalog, log, hot cache, ledgers.

    Each paper: {key, title, url, page, note, kind, locator, capture}. Raises VaultError on any
    conflict with what is already in the vault.
    """
    writes: list[dict[str, str]] = []
    expected: dict[str, str | None] = {}
    snapshot: dict[str, bytes | None] = {}

    def raw_bytes(rel: str) -> bytes | None:
        """One read per file: new content and expected hash come from the same bytes."""
        if rel not in snapshot:
            target = vault / rel
            snapshot[rel] = target.read_bytes() if target.is_file() else None
        return snapshot[rel]

    def read(rel: str) -> str:
        data = raw_bytes(rel)
        if data is None:
            raise VaultError(f"{rel} is missing")
        return data.decode("utf-8").replace("\r\n", "\n")

    def write(rel: str, content: str, create_only: bool = False) -> None:
        data = raw_bytes(rel)
        current = None if data is None else _sha(data)
        if current and create_only:
            raise VaultError(f"{rel} already exists and would be overwritten")
        expected[rel] = current
        writes.append(
            {
                "path": rel,
                "mode": "replace" if current else "create",
                "content": content,
            }
        )

    ledger = json.loads(read(SOURCE_LEDGER))
    filed = filed_check(engine, ledger["sources"])
    pages: list[str] = []
    urls: set[str] = set()
    for p in papers:
        sid = engine.source_id(p["kind"], p["locator"])
        if sid in ledger["sources"] or filed(p["key"], p.get("url", "")):
            raise VaultError(
                f"{p['key']} is already in the source ledger: drop it from the plan"
            )
        url = nnw.canonical_url(p["url"]) if p.get("url") else ""
        if url in urls:
            raise VaultError(f"{p['key']}: another paper in this plan has the same URL")
        urls |= {url} - {""}
        write(p["page"], p["note"], create_only=True)
        raw = f".raw/research-journal/{local_date}/{re.sub(r'[^A-Za-z0-9.-]+', '_', p['key'])[:120]}.md"
        captured = p["capture"].encode()
        # .raw is create-only: an identical earlier capture stays, a different one gets its own name
        if (vault / raw).is_file() and _sha((vault / raw).read_bytes()) != _sha(
            captured
        ):
            raw = f"{raw[:-3]}-{_sha(captured)[:8]}.md"
        if not (vault / raw).is_file():
            write(raw, p["capture"], create_only=True)
        ledger["sources"][sid] = {
            "origin": {"kind": p["kind"], "locator": p["locator"]},
            "content_kind": "document",
            "title": p["title"],
            "authority": "primary",
            "content_sha256": None,
            "ingested_at": utc_date,
            "retrieved_at": utc_date,
            "refresh_due": None,
            "review_status": "unreviewed",
            "independence_key": None,
            "pages": [p["page"]],
            "supersedes": None,
        }
        pages.append(p["page"])
    for page in pages:
        if f"[[{page[:-3]}" not in digest_text:
            raise VaultError(
                f"the digest does not link [[{page[:-3]}]] (links must carry the wiki/ path)"
            )
    write(digest_page, digest_text)
    index = read(INDEX)
    index = _insert_links(index, "Sources", [p[:-3] for p in pages])
    write(INDEX, _insert_links(index, "Sessions", [digest_page[:-3]]))
    kind = (
        "ingest" if pages else "save"
    )  # a digest with no new source is a save: ingest needs a ledger change
    entry = f"## [{utc_date}] {kind} | Daily research journal {local_date}: {len(pages)} paper note(s)\n\n- Digest: [[{digest_page[:-3]}]]\n"
    write(LOG, _log_entry(read(LOG), entry))
    section = f"{local_date}: {len(pages)} paper note(s) filed; digest [[{digest_page[:-3]}]]."
    hot = hot_text if hot_text is not None else _hot(read(HOT), section)
    body = re.sub(r"\A---\r?\n.*?\r?\n---\r?\n", "", hot, flags=re.DOTALL)
    if len(body.split()) > HOT_WORDS or len(hot.encode()) > HOT_BYTES:
        raise VaultError(
            f"{HOT} would exceed the engine's limit (500 words, 8 KiB): give a trimmed full file as hot_file in the plan"
        )
    write(HOT, hot)
    write(
        SOURCE_LEDGER,
        json.dumps(ledger, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )
    # The engine wants both ledgers written; no claim is added, because none was checked.
    write(CLAIM_LEDGER, read(CLAIM_LEDGER))
    return {
        "schema": "claude-obsidian.transaction.v1",
        "operation_id": operation_id,
        "operation_type": kind,
        "expected_hashes": expected,
        "writes": writes,
    }


def inspect(engine: Engine, vault: Path, bundle_path: Path) -> dict[str, Any]:
    rc, out, err = engine.cli(
        "workflow", "inspect", str(bundle_path), "--vault", str(vault)
    )
    try:
        report = dict(json.loads(out))
    except ValueError as e:
        raise VaultError(
            f"the engine refused the bundle (exit {rc}): {err or out[:300]}"
        ) from e
    if rc != 0 or not report.get("workflow_complete"):
        raise VaultError(
            f"the engine found the bundle incomplete (exit {rc}): {report.get('workflow_findings') or err}"
        )
    return report


def apply(engine: Engine, vault: Path, bundle_path: Path, approved: str) -> None:
    rc, out, err = engine.cli(
        "workflow",
        "apply",
        str(bundle_path),
        "--vault",
        str(vault),
        "--approved-plan-sha256",
        approved,
    )
    if rc == 75:
        raise VaultError(
            f"the vault changed since the plan was made; nothing was written. Run plan again. ({err})"
        )
    if rc != 0:
        raise VaultError(f"apply failed (exit {rc}): {err or out[:300]}")


def verify(vault: Path, bundle: dict[str, Any]) -> list[str]:
    """Read every written file back; paths whose content is not what the bundle holds."""
    return [
        w["path"]
        for w in bundle["writes"]
        if not (vault / w["path"]).is_file()
        or _sha((vault / w["path"]).read_bytes()) != _sha(w["content"].encode())
    ]
