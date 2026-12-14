# Agent Standards Package Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship `scientific-agent-standards` inside MyClaude as a standalone `agent-standards/` package whose installer adds a managed block to existing user-level and project-level instruction files, or creates them, with setup documentation.

**Architecture:** The package is copied in unchanged, then its installer is replaced by one script, `install.py`, built on three pure text functions (find, put, drop a marked block). Block content is whatever `generate_templates.py` already renders, so the rule sources stay single. MyClaude's CI runs only the installer and validator tests.

**Tech Stack:** Python 3.13 standard library, pytest, ruff, Sphinx (reStructuredText).

**Spec:** `docs/superpowers/specs/2026-12-13-agent-standards-design.md`

## Global Constraints

- Source to copy: `/home/wei/Downloads/scientific-agent-standards`. Destination: `agent-standards/` at the repository root. Do not copy `__pycache__`.
- Do not change any text in `agent-standards/policies/`, `profiles/` or `user/`.
- Standard library only in `agent-standards/scripts/`.
- Versions stay as they are: package `1.0.0-rc.3`, plugins `4.1.0`.
- Nothing is added to any `plugin.json` or `marketplace.json`.
- Never run the installer against the real home directory. Every run in this plan passes `--home <tmp>` and runs with `CODEX_HOME` unset (`env -u CODEX_HOME …`), because `destination()` follows `CODEX_HOME` even when `--home` is given.
- `uv run ruff check .` must pass from the repository root.
- The spec and this plan are staged on `main` but not committed. Step 1 of Task 1 commits them on the new branch as their own commit, before the package is added.
- Work on branch `feat/agent-standards`. Stage files by name, never `git add -A`. Commit messages carry no AI attribution. Commit steps run only once the user has authorised commits for this work; do not push.
- Markers, exactly: `<!-- agent-standards:begin <scope> <version> -->` and `<!-- agent-standards:end -->`. `<scope>` is `user` or a profile name.
- Size limits, exactly: 24,000 bytes for an Antigravity file; 32,768 bytes for a Codex file.
- All file reads and writes in `install.py` are bytes (`read_bytes`, binary temp file): decode UTF-8 only to parse, hash and compare bytes, back up and restore by byte copy. Text mode would rewrite CRLF line endings.
- Test snippets below are compact. Every test file starts with `sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))` followed by its imports (`pytest`, `json`, `os`, `shutil`, `blocks`, `generate_templates as gen`, `install as inst`, as used), with no `# noqa: E402` (that rule is off here, so ruff reports the comment as unused). `VERSION = (gen.ROOT / "VERSION").read_text().strip()`.
- Backups go to `<home>/.config/agent-standards/backups/<stamp>/`; install records to `<home>/.config/agent-standards/installs/<stamp>.json`.

## Review Focus

1. An existing file with CRLF line endings or no trailing newline: every byte outside the block is unchanged after install, and remove restores the original bytes (a file that had no trailing newline keeps the one newline that was added). Lines the user later adds above or below the block are untouched by remove. (Task 2)
2. An existing file that is not valid UTF-8: preflight reports an error for that file and nothing is written. (Task 3)
3. `--remove` when no block is present: reported as unchanged, exit code 0, nothing written. (Task 3)
4. `project <repo>` where the path does not exist or is not a directory: error, exit code 1, nothing created. (Task 4)
5. `rollback` after the project folder was deleted: a problem is reported for each of the two files, exit code 1, no traceback, nothing recreated. (Task 4)

## File Structure

| Path | Responsibility |
|---|---|
| `agent-standards/**` | The package, copied in |
| `agent-standards/scripts/blocks.py` | Pure text functions for the managed block |
| `agent-standards/scripts/install.py` | Command line, preflight, apply, remove, rollback (replaces `install_user_level.py`) |
| `agent-standards/tests/test_blocks.py` | Tests for `blocks.py` |
| `agent-standards/tests/test_install.py` | Installer tests, rewritten |
| `.github/workflows/ci.yml`, `Makefile` | Run the package's installer and validator tests |
| `docs/guides/agent-standards.rst` | Installation and setup guide |
| `README.md`, `CHANGELOG.md`, `docs/changelog.rst`, `docs/index.rst`, `agent-standards/README.md` | Pointers and updated usage |

---

### Task 1: Copy the package in and make it pass MyClaude's checks

**Files:**
- Create: `agent-standards/` (copy of the source folder)
- Modify: `agent-standards/scripts/*.py`, `agent-standards/tests/*.py` (lint only)

**Interfaces:**
- Produces: `agent-standards/scripts/generate_templates.py` with `ROOT`, `PROFILES`, `USER_TARGETS`, `render(profile) -> dict[str, str]` (keys `AGENTS.md`, `CLAUDE.md`), `render_user() -> dict[str, str]`, `read(rel) -> str`, unchanged.

- [ ] **Step 1: Create the branch and copy**

```bash
git checkout -b feat/agent-standards
git commit -m "docs: add agent-standards design and plan"   # the two staged documents only
rsync -a --exclude '__pycache__' /home/wei/Downloads/scientific-agent-standards/ agent-standards/
```

- [ ] **Step 2: Run the checks to see the starting state**

Run: `uv run ruff check agent-standards`
Expected: 6 findings (5 `RUF100`, 1 `PLW1510`).

- [ ] **Step 3: Fix the findings**

Remove the five unused `# noqa` comments. Add `check=False` to the one `subprocess.run` call (its return code is already inspected). No behaviour change.

- [ ] **Step 4: Verify**

Run: `uv run ruff check . && uv run python agent-standards/scripts/validate_templates.py && uv run pytest agent-standards/tests/test_install.py agent-standards/tests/test_validator.py -q && uv run pytest -q`
Expected: ruff clean; validator exits 0; 13 installer tests and the validator tests pass; MyClaude's own 899 tests pass.

- [ ] **Step 5: Commit**

```bash
git add agent-standards
git commit -m "feat(agent-standards): add standards package"
```

### Task 2: Managed-block text functions

**Files:**
- Create: `agent-standards/scripts/blocks.py`
- Test: `agent-standards/tests/test_blocks.py`

**Interfaces:**
- Produces:
  - `END = "<!-- agent-standards:end -->"`
  - `class MarkerError(ValueError)`
  - `find_block(text: str) -> tuple[int, int, str, str] | None` returns `(start, end, scope, version)` character offsets of the whole block, or `None`: `start` is the first character of the begin-marker line, `end` is just past the newline that ends the end-marker line (or the end of the text when that line has no newline). Raises `MarkerError` for a begin without an end, an end without a begin, or more than one block.
  - `put_block(text: str | None, scope: str, version: str, content: str) -> str` replaces the existing block in place, or appends a new one; `None` means the file does not exist.
  - `drop_block(text: str) -> str` returns `text[:start] + text[end:]`: the block and nothing else.
  - `outside(text: str) -> str` returns the text with the block (if any) cut out, for scanning the user's own lines.

- [ ] **Step 1: Write the failing tests**

```python
import blocks as b

BODY = "rule one\nrule two\n"

def test_new_file_holds_only_the_block():
    out = b.put_block(None, "user", "1.0.0-rc.3", BODY)
    assert out == "<!-- agent-standards:begin user 1.0.0-rc.3 -->\n" + BODY + b.END + "\n"
    assert b.put_block("", "user", "1.0.0-rc.3", BODY) == out and b.drop_block(out) == ""

def test_append_keeps_existing_content_and_drop_restores_it():
    block = "<!-- agent-standards:begin user 1.0.0-rc.3 -->\n" + BODY + b.END + "\n"
    for mine in ("# Mine\n\nkeep me\n", "x\n", "x\n\n", "crlf line\r\nsecond\r\n"):
        out = b.put_block(mine, "user", "1.0.0-rc.3", BODY)
        assert out == mine + block
        assert b.drop_block(out) == mine

def test_file_without_trailing_newline_gains_one():
    out = b.put_block("x", "user", "1.0.0-rc.3", BODY)
    assert out.startswith("x\n<!-- agent-standards:begin") and b.drop_block(out) == "x\n"

def test_drop_leaves_lines_added_around_the_block():
    block = b.put_block(None, "user", "1", BODY)
    assert b.drop_block("above\r\n" + block + "below\n") == "above\r\nbelow\n"
    assert b.drop_block(block.rstrip("\n")) == ""            # end marker without a final newline

def test_update_replaces_in_place():
    first = b.put_block("top\n", "user", "1.0.0-rc.2", "old\n") + "bottom\n"
    out = b.put_block(first, "python-jax", "1.0.0-rc.3", BODY)
    assert out.startswith("top\n") and out.endswith("bottom\n")
    assert "old" not in out
    assert b.find_block(out)[2:] == ("python-jax", "1.0.0-rc.3")

def test_put_is_idempotent():
    once = b.put_block("top\n", "user", "1.0.0-rc.3", BODY)
    assert b.put_block(once, "user", "1.0.0-rc.3", BODY) == once

def test_no_block():
    assert b.find_block("plain text\n") is None
    assert b.drop_block("plain text\n") == "plain text\n"

def test_outside_cuts_the_block():
    text = b.put_block("top\n", "user", "1", BODY) + "bottom\n"
    assert "rule one" not in b.outside(text) and "top" in b.outside(text) and "bottom" in b.outside(text)

def test_crlf_marker_lines_are_found():
    text = b.put_block("top\n", "user", "1", BODY).replace("\n", "\r\n")
    assert b.find_block(text)[2:] == ("user", "1")

@pytest.mark.parametrize("bad", [
    "<!-- agent-standards:begin user 1 -->\nx\n",
    "x\n<!-- agent-standards:end -->\n",
    "<!-- agent-standards:begin user 1 -->\na\n<!-- agent-standards:end -->\n"
    "<!-- agent-standards:begin user 1 -->\nb\n<!-- agent-standards:end -->\n",
])
def test_malformed_markers_raise(bad):
    with pytest.raises(b.MarkerError):
        b.find_block(bad)
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest agent-standards/tests/test_blocks.py -q`
Expected: FAIL, `No module named 'blocks'`.

- [ ] **Step 3: Implement `blocks.py`**

Markers match only as whole lines; a trailing `\r` on a marker line is accepted. Appending puts the block directly after the text; only when the text is non-empty and does not end with `"\n"` is one `"\n"` added first, so the begin marker starts a line. `drop_block` removes the block and never anything outside it, so it cannot take a character the user wrote. A file that ended with a newline comes back byte-exact; a file that did not keeps the one added newline. The block itself always uses `\n`.

- [ ] **Step 4: Run to verify they pass**

Run: `uv run pytest agent-standards/tests/test_blocks.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add agent-standards/scripts/blocks.py agent-standards/tests/test_blocks.py
git commit -m "feat(agent-standards): add managed-block text functions"
```

### Task 3: User-level install with blocks

**Files:**
- Create: `agent-standards/scripts/install.py`
- Delete: `agent-standards/scripts/install_user_level.py`
- Rewrite: `agent-standards/tests/test_install.py`

**Interfaces:**
- Consumes: `blocks.find_block`, `put_block`, `drop_block`, `MarkerError`; `generate_templates.ROOT`, `USER_TARGETS`, `render_user`, `read`.
- Produces:
  - `@dataclass Target`: `dest: Path`, `scope: str`, `src: Path` (the file under `generated/`), `rendered: str` (what `render_user()` or `render(profile)` gives for it now; this is the block body and also the whole-file text the old installer wrote), `whole: bool` (installer owns the file), `limit: int | None`.
  - `user_targets(home: Path, tools: list[str], remove: bool = False) -> list[Target]`. With `remove` it does not render. Otherwise it calls `render_user` through the module-level name in `install.py`, so a test can monkeypatch `inst.render_user`.
  - `preflight(targets: list[Target], home: Path, remove: bool) -> tuple[list[dict], list[str], list[str], list[str]]` returning `(plan, errors, blocking, warnings)`; each plan item has `dest`, `text` (new file text, or `None` to delete the file), `action` (one of `create`, `add block`, `update block`, `convert`, `remove`, `unchanged`). It holds only the checks that apply to any target.
  - `user_checks(home: Path, tools: list[str]) -> tuple[list[str], list[str]]` returning `(blocking, warnings)`: the Codex-override finding and the cumulative-file warnings, moved here unchanged. `main` calls it for the `user` subcommand only (not with `--remove`).
  - `apply(plan: list[dict], home: Path) -> int`, `rollback(home: Path, stamp: str) -> int`
  - `main(argv: list[str] | None = None) -> int` with subcommands `user`, `rollback` (Task 4 adds `project`). Flags on `user`: `--apply`, `--remove`, `--force`, `--only`, `--include-omp`. Every subcommand accepts the hidden `--home` after its own arguments. Exit codes as before: 0 ok, 1 preflight error, 2 blocking finding, 3 rolled back.

- [ ] **Step 1: Write the failing tests**

Keep the `home` fixture and `snapshot` helper. `run(home, *args)` becomes `inst.main([*args, "--home", str(home)])`. Tests, each with the assertions shown:

```python
CLAUDE, CODEX, GEMINI = ".claude/CLAUDE.md", ".codex/AGENTS.md", ".gemini/AGENTS.md"
CANON = ".config/agent-standards/AGENTS.md"

def test_dry_run_writes_nothing(home):
    assert run(home, "user") == 0 and not any(home.rglob("*"))

def test_create_when_missing_and_idempotent(home, capsys):
    assert run(home, "user", "--apply") == 0
    for rel in (CLAUDE, CODEX, GEMINI):
        text = (home / rel).read_text()
        assert text.startswith("<!-- agent-standards:begin user ") and text.endswith(blocks.END + "\n")
    assert "agent-standards:begin" not in (home / CANON).read_text()   # owned file, no markers
    before = snapshot(home); capsys.readouterr()
    assert run(home, "user", "--apply") == 0 and snapshot(home) == before
    assert "nothing to change" in capsys.readouterr().out

def test_existing_content_is_kept(home):
    mine = "# My rules\n\nAlways use tabs.\n"
    (home / ".claude").mkdir(); (home / CLAUDE).write_text(mine)
    assert run(home, "user", "--apply") == 0
    assert (home / CLAUDE).read_text().startswith(mine)

def test_update_reports_old_and_new_version(home, capsys):
    run(home, "user", "--apply")
    p = home / CODEX; p.write_text(p.read_text().replace(VERSION, "0.9.0", 1))
    capsys.readouterr(); run(home, "user")
    assert "0.9.0" in capsys.readouterr().out
    assert run(home, "user", "--apply") == 0 and "0.9.0" not in p.read_text()

def test_remove_restores_existing_and_deletes_created(home):
    mine = "# Mine\n"; (home / ".codex").mkdir(); (home / CODEX).write_text(mine)
    run(home, "user", "--apply")
    assert run(home, "user", "--remove", "--apply") == 0
    assert (home / CODEX).read_text() == mine      # existed before: content restored
    assert not (home / CLAUDE).exists()            # created by the installer: deleted
    assert not (home / CANON).exists()

def test_empty_file_that_existed_before_survives_removal(home):
    run(home, "user", "--apply", "--only", "codex")          # creates the file
    (home / CODEX).write_text("")                             # the user replaces it with their own empty file
    run(home, "user", "--apply", "--only", "codex")          # add block to an existing file
    assert run(home, "user", "--remove", "--apply", "--only", "codex") == 0
    assert (home / CODEX).read_bytes() == b""

def test_canonical_file_stays_while_something_imports_it(home, capsys):
    run(home, "user", "--apply")
    assert run(home, "user", "--remove", "--apply", "--only", "codex") == 0
    assert (home / CANON).exists() and (home / CLAUDE).exists()     # not selected: untouched
    p = home / CLAUDE; p.write_text("@~/.config/agent-standards/AGENTS.md\n" + p.read_text())
    capsys.readouterr()
    assert run(home, "user", "--remove", "--apply") == 0
    assert (home / CANON).exists() and "still imports" in capsys.readouterr().out

def test_crlf_file_survives_install_remove_and_rollback(home):
    mine = b"# Mine\r\nline two\r\n"
    (home / ".codex").mkdir(); (home / CODEX).write_bytes(mine)
    assert run(home, "user", "--apply", "--only", "codex") == 0
    assert (home / CODEX).read_bytes().startswith(mine)
    assert run(home, "user", "--remove", "--apply", "--only", "codex") == 0
    assert (home / CODEX).read_bytes() == mine
    run(home, "user", "--apply", "--only", "codex")
    stamp = sorted((home / ".config/agent-standards/installs").glob("*.json"))[-1].stem
    assert run(home, "rollback", stamp) == 0 and (home / CODEX).read_bytes() == mine

def test_rollback_leaves_a_file_the_user_deleted_and_can_be_retried(home, capsys):
    (home / ".codex").mkdir(); (home / CODEX).write_text("# Mine\n")
    run(home, "user", "--apply")
    record = next((home / ".config/agent-standards/installs").glob("*.json"))
    installed = (home / CODEX).read_bytes()
    (home / CODEX).unlink(); capsys.readouterr()
    assert run(home, "rollback", record.stem) == 1 and not (home / CODEX).exists()
    assert "ROLLBACK PROBLEM" in capsys.readouterr().out and not (home / CLAUDE).exists()
    assert [Path(e["dest"]).parent.name for e in json.loads(record.read_text())["entries"]] == [".codex"]
    (home / CODEX).write_bytes(installed)                      # the user puts the installed file back
    assert run(home, "rollback", record.stem) == 0 and (home / CODEX).read_text() == "# Mine\n"
    assert not record.exists()                                 # renamed to .rolled-back.json

def test_failed_record_write_rolls_back(home, monkeypatch):
    (home / ".codex").mkdir(); (home / CODEX).write_text("# Mine\n")
    real = inst.atomic_write
    def flaky(dest, data):
        if dest.suffix == ".json":
            raise OSError("disk full (simulated)")
        real(dest, data)
    monkeypatch.setattr(inst, "atomic_write", flaky)
    assert run(home, "user", "--apply") == 3
    assert (home / CODEX).read_text() == "# Mine\n" and not (home / CLAUDE).exists()

def test_older_copy_beside_a_block_still_warns(home, capsys):
    run(home, "user", "--apply", "--only", "codex")
    p = home / CODEX; p.write_text("Policy: agent-standards-user 0.1\n" + p.read_text())
    capsys.readouterr(); run(home, "user", "--only", "codex")
    assert "older copy" in capsys.readouterr().out

def test_rollback_of_a_removal_recreates_the_file_unless_the_path_is_taken(home, capsys):
    run(home, "user", "--apply", "--only", "codex")
    installed = (home / CODEX).read_bytes()
    for taken in (False, True):
        assert run(home, "user", "--remove", "--apply", "--only", "codex") == 0 and not (home / CODEX).exists()
        stamp = sorted((home / ".config/agent-standards/installs").glob("2*[0-9].json"))[-1].stem
        if taken:
            (home / CODEX).write_text("mine now\n")
        assert run(home, "rollback", stamp) == (1 if taken else 0)
        assert (home / CODEX).read_bytes() == (b"mine now\n" if taken else installed)

def test_remove_covers_omp_and_ignores_stale_sources(home, monkeypatch):
    run(home, "user", "--apply", "--include-omp")
    monkeypatch.setattr(inst, "render_user", lambda: 1 / 0)       # removal must not need the rule sources
    assert run(home, "user", "--remove", "--apply") == 0
    assert not (home / ".omp/agent/AGENTS.md").exists() and not (home / CODEX).exists()

def test_file_changed_between_preflight_and_apply_is_not_overwritten(home):
    (home / ".codex").mkdir(); (home / CODEX).write_text("# Mine\n")
    plan = inst.preflight(inst.user_targets(home, ["codex"]), home, False)[0]
    (home / CODEX).write_text("# Mine, edited\n")
    assert inst.apply(plan, home) == 3 and (home / CODEX).read_text() == "# Mine, edited\n"

def test_remove_without_block_is_unchanged(home):
    (home / ".codex").mkdir(); (home / CODEX).write_text("# Mine\n")
    before = snapshot(home)
    assert run(home, "user", "--remove", "--apply") == 0 and snapshot(home) == before

def test_malformed_markers_fail_preflight(home, capsys):
    (home / ".codex").mkdir(); (home / CODEX).write_text("<!-- agent-standards:begin user 1 -->\nx\n")
    before = snapshot(home)
    assert run(home, "user", "--apply") == 1 and snapshot(home) == before

def test_non_utf8_file_fails_preflight(home):
    (home / ".codex").mkdir(); (home / CODEX).write_bytes(b"\xff\xfe bad")
    before = snapshot(home)
    assert run(home, "user", "--apply") == 1 and snapshot(home) == before

def test_identical_old_install_is_converted(home):
    old = gen.render_user()["codex/AGENTS.md"]
    (home / ".codex").mkdir(); (home / CODEX).write_text(old)
    assert run(home, "user", "--apply") == 0
    text = (home / CODEX).read_text()
    assert text.count("Policy: agent-standards-user") == 1 and text.startswith("<!-- agent-standards:begin")

def test_differing_old_install_is_appended_with_warning(home, capsys):
    old = gen.render_user()["codex/AGENTS.md"] + "\nmy own line\n"
    (home / ".codex").mkdir(); (home / CODEX).write_text(old)
    assert run(home, "user", "--apply") == 0
    assert (home / CODEX).read_text().startswith(old)
    assert "older copy" in capsys.readouterr().out

def test_backups_live_outside_the_target_folder(home):
    for d, rel in ((".codex", CODEX), (".gemini", GEMINI)):
        (home / d).mkdir(); (home / rel).write_text(f"# Mine {d}\n")
    run(home, "user", "--apply")
    assert [p.name for p in (home / ".codex").iterdir()] == ["AGENTS.md"]
    saved = sorted(p.read_text() for p in (home / ".config/agent-standards/backups").rglob("*-AGENTS.md"))
    assert saved == ["# Mine .codex\n", "# Mine .gemini\n"]      # same file name, two backups

def test_oversize_file_warns(home, capsys):
    (home / ".gemini").mkdir(); (home / GEMINI).write_text("x" * 24_000)
    assert run(home, "user") == 0
    assert "24,000" in capsys.readouterr().out
```

Port these existing tests to the new call form with their assertions unchanged: Codex override blocks unless forced; `CODEX_HOME` respected; cumulative rule files reported; stale generated source fails preflight; symlinked destination blocks; rollback restores a completed install; rollback leaves files edited after install; `--only` selects tools and `claude` pulls in the canonical file. Port `test_failure_midway_rolls_back_every_change` with one change: the comparison ignores files under `.config/agent-standards/backups/` instead of names containing `.bak-` (a failed run keeps its backups). Drop `test_existing_file_is_backed_up_and_flagged_as_personal` (replaced by `test_existing_content_is_kept`) and `test_backup_names_are_unique_within_one_stamp` (replaced by `test_backups_live_outside_the_target_folder`).

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest agent-standards/tests/test_install.py -q`
Expected: FAIL, `No module named 'install'`.

- [ ] **Step 3: Implement `install.py` for the user scope**

Start from `install_user_level.py` and keep `select_tools`, `destination`, `writable`, the stamp format, the Codex-override and symlink blocking findings, and the cumulative-file warnings. `unique_backup` is dropped. `sha`, `atomic_write` and `restore` take bytes. Changes:

- `rendered` per tool is `render_user()[<rel>]` for the same `rel` keys as now. The canonical file has `whole=True` and is written whole as now.
- Preflight keeps the stale-source check for every target, before anything else: a missing `src`, or one whose text differs from `rendered`, is an error with the existing messages. With `remove` the check is skipped and targets are built without calling the renderer (`rendered` is empty): removing a block needs no rule text.
- `--remove` without `--only` covers every tool, OMP included: `main` passes `include_omp=True` to `select_tools`.
- A destination that exists but is not a regular file (a directory, say), cannot be read, or is not valid UTF-8 is a preflight error naming the file.
- Preflight per non-owned file, in order: `MarkerError` is an error; no file gives `create`; text equal to `rendered` gives `convert`; a block present gives `update block` (output shows old scope and version, then new) or `unchanged`; otherwise `add block`. In every case except `convert`, the warning `"<dest> contains an older copy of the standards outside a block; remove those lines by hand"` is added when `blocks.outside(text)` has a line starting `Policy: agent-standards-user` or `Policy: scientific-agent-standards`, or the line `@~/.config/agent-standards/AGENTS.md`.
- Size warning when `limit` is set and the new text's UTF-8 length exceeds it: `"<dest> would be <n> bytes, over the <limit with thousands separator>-byte limit; rules at the end of the file may be cut off"`. Limits: Antigravity 24,000; Codex 32,768; none for Claude and OMP.
- `--remove`: block present gives `remove` with `drop_block`; no block gives `unchanged`. If the result is empty, the file is deleted only when the installer created it: read the install records newest first, skipping `*.rolled-back.json`, take the first entry for this `dest` whose `action` is not `update block`, and delete only if that action is `create` (so an earlier removal, or a file the user supplied, ends the installer's ownership). Otherwise the file is left empty.
- The canonical file on `--remove` (it is a target only when `claude` is selected) is decided by `preflight` after the other targets: unchanged if it does not exist; deleted if the resulting `~/.claude/CLAUDE.md` text (planned text, or the file as it is) has no `@~/.config/agent-standards/AGENTS.md` line; otherwise kept, with the warning `"<claude file> still imports <canonical file>; it was kept"`.
- Backups: `<home>/.config/agent-standards/backups/<stamp>/<n>-<dest.name>`, where `<n>` counts the files backed up in this run from 1; verified byte-for-byte as now. A failed run keeps its backups.
- Each plan item also carries `before`: the bytes preflight read, or `None` for no file. `apply` re-reads each file just before backing it up and raises if it no longer equals `before`, which rolls the run back.
- Record entries: `dest`, `backup`, `action`, and `installed_sha256` of the bytes written, or `null` for a deleted file. The read-back check compares bytes, and for a deleted file checks that it is gone.
- The install record is written inside the same `try` as the file changes, so a failed record write rolls the run back (exit 3).
- `restore(entries, unchecked=())`, per entry (`unchecked` is a collection of `dest` strings to restore without the state check): the file must be in the state the run left it (absent for a `null` hash and not a dangling symlink; otherwise a regular file, not a symlink, with the same byte hash). If not, it is reported as `"<dest> changed after installation; left as is"` and not touched. If so, the backup is copied back, or the file is deleted when there was no backup. A missing parent folder is never recreated. `apply` undoes its own failed run with the same check, except that a file whose own read-back just failed is restored regardless (its `dest` is passed in `unchecked`).
- `rollback` with problems rewrites the record to hold only the entries that were left alone, so a retry after the user sorts them out handles just those; with none, the record is renamed to `.rolled-back.json` as now.
- Messages that name the script say `install.py`; the undo hint is `python scripts/install.py rollback <stamp>`.

- [ ] **Step 4: Run to verify they pass**

Run: `uv run pytest agent-standards/tests -q --ignore=agent-standards/tests/jax && uv run ruff check agent-standards`
Expected: PASS, ruff clean.

- [ ] **Step 5: Commit**

```bash
git rm -q agent-standards/scripts/install_user_level.py
git add agent-standards/scripts/install.py agent-standards/tests/test_install.py
git commit -m "feat(agent-standards): install user-level rules as a managed block"
```

### Task 4: Project-level install

**Files:**
- Modify: `agent-standards/scripts/install.py`
- Test: `agent-standards/tests/test_install.py`

**Interfaces:**
- Consumes: Task 3's `Target`, `preflight`, `apply`; `generate_templates.render`, `PROFILES`.
- Produces: `project_targets(repo: Path, profile: str | None) -> list[Target]` (`None` only with `--remove`: `scope`, `src` and `rendered` are then unused, and preflight skips the stale-source check); subcommand `project <repo> --profile {julia-sciml,python-jax,mixed-julia-jax} [--apply] [--remove] [--force]`. `--profile` is required unless `--remove` is given.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("profile", ["julia-sciml", "python-jax", "mixed-julia-jax"])
def test_project_install_creates_both_files(home, tmp_path_factory, profile):
    repo = tmp_path_factory.mktemp("repo")
    assert run(home, "project", str(repo), "--profile", profile, "--apply") == 0
    agents, claude = (repo / "AGENTS.md").read_text(), (repo / "CLAUDE.md").read_text()
    assert agents.startswith(f"<!-- agent-standards:begin {profile} ")
    assert f"Policy: scientific-agent-standards {VERSION} ({profile})" in agents
    assert "@AGENTS.md" in claude and blocks.find_block(claude)[2] == profile
    assert sorted(p.name for p in repo.iterdir()) == ["AGENTS.md", "CLAUDE.md"]   # no backups here
    record = json.loads(next((home / ".config/agent-standards/installs").glob("*.json")).read_text())
    assert sorted(e["dest"] for e in record["entries"]) == [str(repo.resolve() / n) for n in ("AGENTS.md", "CLAUDE.md")]

def test_project_identical_old_copy_is_converted(home, tmp_path_factory):
    repo = tmp_path_factory.mktemp("repo")
    (repo / "AGENTS.md").write_text(gen.render("python-jax")["AGENTS.md"])
    assert run(home, "project", str(repo), "--profile", "python-jax", "--apply") == 0
    text = (repo / "AGENTS.md").read_text()
    assert text.count("Policy: scientific-agent-standards") == 1 and text.startswith("<!-- agent-standards:begin python-jax ")

def test_project_stale_generated_source_fails_preflight(home, tmp_path_factory, monkeypatch):
    repo = tmp_path_factory.mktemp("repo")
    real = inst.render
    monkeypatch.setattr(inst, "render", lambda p: {**real(p), "AGENTS.md": "different\n"})
    assert run(home, "project", str(repo), "--profile", "python-jax", "--apply") == 1
    assert not any(repo.iterdir())

def test_project_install_keeps_existing_and_switches_profile(home, tmp_path_factory, capsys):
    repo = tmp_path_factory.mktemp("repo"); (repo / "CLAUDE.md").write_text("# Project notes\n")
    run(home, "project", str(repo), "--profile", "python-jax", "--apply")
    capsys.readouterr()
    assert run(home, "project", str(repo), "--profile", "julia-sciml", "--apply") == 0
    assert "python-jax" in capsys.readouterr().out             # says what it replaced
    claude = (repo / "CLAUDE.md").read_text()
    assert claude.startswith("# Project notes\n") and claude.count("agent-standards:begin") == 1

def test_project_remove(home, tmp_path_factory):
    repo = tmp_path_factory.mktemp("repo"); (repo / "CLAUDE.md").write_text("# Project notes\n")
    run(home, "project", str(repo), "--profile", "python-jax", "--apply")
    assert run(home, "project", str(repo), "--remove", "--apply") == 0
    assert (repo / "CLAUDE.md").read_text() == "# Project notes\n" and not (repo / "AGENTS.md").exists()

def test_project_missing_repo_is_an_error(home, tmp_path):
    assert run(home, "project", str(tmp_path / "nope"), "--profile", "python-jax", "--apply") == 1
    assert not (tmp_path / "nope").exists()

def test_project_requires_profile(home, tmp_path_factory):
    with pytest.raises(SystemExit):
        run(home, "project", str(tmp_path_factory.mktemp("repo")), "--apply")

def test_rollback_after_repo_deleted_reports_and_does_not_crash(home, tmp_path_factory, capsys):
    repo = tmp_path_factory.mktemp("repo"); (repo / "CLAUDE.md").write_text("# Notes\n")
    run(home, "project", str(repo), "--profile", "python-jax", "--apply")
    stamp = next((home / ".config/agent-standards/installs").glob("*.json")).stem
    shutil.rmtree(repo); capsys.readouterr()
    assert run(home, "rollback", stamp) == 1
    assert capsys.readouterr().out.count("ROLLBACK PROBLEM") == 2 and not repo.exists()
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest agent-standards/tests/test_install.py -q -k "project or repo_deleted"`
Expected: FAIL, argparse rejects `project`.

- [ ] **Step 3: Implement the project scope**

`project_targets` returns two targets with `scope=profile`: `<repo>/AGENTS.md` with `src` `generated/<profile>/AGENTS.md` and `rendered` `render(profile)["AGENTS.md"]`, and `<repo>/CLAUDE.md` likewise; `render` is called through the module-level name in `install.py`. No `limit` on `CLAUDE.md`; 24,000 on `AGENTS.md`, the lower of the two limits, because both Codex and Antigravity read that file. A repo path that is not an existing directory is an error printed by `main` (exit 1) before preflight. The repo path is resolved to absolute before targets are built, so records hold absolute paths. `user_checks` is not called for a project.

- [ ] **Step 4: Run to verify they pass**

Run: `uv run pytest agent-standards/tests -q --ignore=agent-standards/tests/jax && uv run ruff check agent-standards`
Expected: PASS, ruff clean.

- [ ] **Step 5: Commit**

```bash
git add agent-standards/scripts/install.py agent-standards/tests/test_install.py
git commit -m "feat(agent-standards): install project-level rules as a managed block"
```

### Task 5: CI and `make verify`

**Files:**
- Modify: `.github/workflows/ci.yml` (the `test` job, after "Run tests")
- Modify: `Makefile` (the `test` target)

- [ ] **Step 1: Add the CI step**

```yaml
      - name: Agent standards (installer, validator)
        run: |
          uv run python agent-standards/scripts/validate_templates.py
          uv run pytest agent-standards/tests --ignore=agent-standards/tests/jax -q
```

- [ ] **Step 2: Add the same two commands to the `uv` branch of the Makefile `test` target**, chained so that any failure fails the target. The branch becomes:

```make
		uv run pytest tools/tests/ -v && \
		uv run python agent-standards/scripts/validate_templates.py && \
		uv run pytest agent-standards/tests --ignore=agent-standards/tests/jax -q; \
```

The `elif` branch (plain `pytest`, no `uv`) is left as it is.

- [ ] **Step 3: Verify**

Run: `make verify`
Expected: lint, validate and tests pass, and the output includes the agent-standards test summary line.

- [ ] **Step 4: Commit**

```bash
git add .github/workflows/ci.yml Makefile
git commit -m "ci: run agent-standards installer and validator tests"
```

### Task 6: Documentation

**Files:**
- Create: `docs/guides/agent-standards.rst`
- Modify: `docs/index.rst` (add `guides/agent-standards` after `guides/skill-routing`), `README.md`, `CHANGELOG.md`, `docs/changelog.rst`, `agent-standards/README.md`, `agent-standards/CHANGELOG.md`, `agent-standards/tests/agent-loading/README.md`, the comment above `USER_TARGETS` in `agent-standards/scripts/generate_templates.py` (line 48)

- [ ] **Step 1: Write `docs/guides/agent-standards.rst`** with these sections, in this order, every command copied from a run made with `--home` pointing at a temporary folder:

1. What it is: a standalone package in `agent-standards/`, not a plugin; what the user level and the project level each cover.
2. Prerequisites: a clone of the repository; Python 3.12 or newer; no other dependency for installing.
3. Before you start: the dry run is the default; what a managed block is, with the two marker lines shown; content outside the block is never changed.
4. User-level install: dry run, `--apply`, `--only`, `--include-omp`; a table of the files written per tool (from the spec's table); the file as it looks afterwards for an existing `~/.claude/CLAUDE.md`.
5. Project-level install: choosing between `julia-sciml`, `python-jax` and `mixed-julia-jax`; dry run and `--apply`; what `AGENTS.md` and `CLAUDE.md` look like afterwards; committing the two files.
6. Claude Code permission rules: merging `agent-standards/adapters/claude-settings.json` into `.claude/settings.json` by hand, what the deny and ask rules do, and that they are a starter, not a security boundary.
7. Verifying: the `Policy:` line each tool should report, and a pointer to `agent-standards/tests/agent-loading/README.md`.
8. Updating: pull the repository, rerun the same command; the dry run shows old and new version.
9. Removing and rolling back: `--remove`, `rollback <stamp>`, where records and backups live, and that a file edited since the install is left alone. Say that the shared `~/.config/agent-standards/AGENTS.md` is kept only while `~/.claude/CLAUDE.md` still imports it; an import from any other file is not checked.
10. How the two levels combine, and the size limits (24,000 bytes Antigravity, 32,768 bytes Codex).
11. Troubleshooting, one entry each: Codex `AGENTS.override.md`; symlinked destination; malformed markers; "older copy" warning and how to clean it up by hand; size warning; a tool not showing the `Policy:` line.

No `.. contents::` directive.

- [ ] **Step 2: Update the other files**

- `agent-standards/README.md`: replace every `install_user_level.py` command with the `install.py` form, describe the block behaviour in the "User level" section, add a "Project level" install paragraph in place of "Deploy: copy …", update the layout table rows for `scripts/` and `tests/` (lines 17 and 21) and the installer test count in the status table (line 145, from the real pytest count), and point to the guide.
- `agent-standards/CHANGELOG.md`: an "Unreleased" entry: managed-block installer, project-level install, backups moved, script renamed.
- `agent-standards/tests/agent-loading/README.md` line 19: the command becomes `python scripts/install.py user --apply --home /tmp/agent-test/home`. The `generate_templates.py` comment: script name only.
- Root `README.md`: a short "Agent standards" section with one sentence and a link to the guide.
- `CHANGELOG.md` and `docs/changelog.rst`: there is no unreleased heading and no version bump. Add one new section under the existing top `v4.1.0` heading, the way the `jev-skill-router` entries were added (`### Agent standards package` in the Markdown file, a bold lead-in paragraph in the RST file).

- [ ] **Step 3: Verify**

Run: `uv run sphinx-build -W -q docs docs/_build/html && make verify && ! grep -rn 'install_user_level' agent-standards docs README.md --include='*.md' --include='*.rst' --include='*.py' --exclude-dir=superpowers --exclude=CHANGELOG.md`
Expected: exit code 0: Sphinx builds with no warnings, `make verify` passes, and the grep finds nothing (`agent-standards/CHANGELOG.md` may name the old script; `docs/superpowers` holds this plan).

- [ ] **Step 4: Commit**

```bash
git add docs/guides/agent-standards.rst docs/index.rst README.md CHANGELOG.md docs/changelog.rst agent-standards/README.md agent-standards/CHANGELOG.md agent-standards/tests/agent-loading/README.md agent-standards/scripts/generate_templates.py
git commit -m "docs: add agent-standards installation and setup guide"
```

- [ ] **Step 5: Refresh the graph** (`docs/` is indexed; `agent-standards/` is not)

```bash
graphify update .
git add graphify-out
git commit -m "chore(graphify): refresh graph for agent-standards guide"
```
