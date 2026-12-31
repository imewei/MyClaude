"""Installer behavior against a throwaway home directory. Run: uv run pytest tests/test_install.py"""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import blocks
import generate_templates as gen
import install as inst

VERSION = (gen.ROOT / "VERSION").read_text().strip()


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.delenv("CODEX_HOME", raising=False)
    return tmp_path


def run(home, *args):
    return inst.main([*args, "--home", str(home)])


def snapshot(home):
    return {p: p.read_bytes() for p in home.rglob("*") if p.is_file()}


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
    stamp = max((home / ".config/agent-standards/installs").glob("*.json")).stem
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
    def flaky(dest, data, *mode):
        if dest.suffix == ".json":
            raise OSError("disk full (simulated)")
        real(dest, data, *mode)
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
        stamp = max((home / ".config/agent-standards/installs").glob("2*[0-9].json")).stem
        if taken:
            (home / CODEX).write_text("mine now\n")
        assert run(home, "rollback", stamp) == (1 if taken else 0)
        assert (home / CODEX).read_bytes() == (b"mine now\n" if taken else installed)


def test_stamp_takes_seconds_and_nanoseconds_from_one_clock_reading(home, monkeypatch):
    now = 1_700_000_000_999_999_999                               # two readings can straddle a second and sort backwards
    monkeypatch.setattr(inst.time, "time_ns", lambda: now)
    assert run(home, "user", "--apply", "--only", "codex") == 0
    expected = inst.time.strftime("%Y%m%d-%H%M%S", inst.time.gmtime(now // 1_000_000_000)) + "-999999999"
    assert (home / ".config/agent-standards/installs" / f"{expected}.json").exists()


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


def test_codex_override_blocks_unless_forced(home, capsys):
    (home / ".codex").mkdir()
    (home / ".codex/AGENTS.override.md").write_text("temporary override\n")
    assert run(home, "user", "--apply") == 2
    out = capsys.readouterr().out
    assert "BLOCKING" in out and out.index("BLOCKING") < out.index("Nothing written"), "reported before any write"
    assert not (home / ".codex/AGENTS.md").exists(), "nothing written when blocked"
    assert run(home, "user", "--apply", "--force") == 0
    assert (home / ".codex/AGENTS.md").exists()


def test_codex_home_is_respected(home, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(home / "alt-codex"))
    assert run(home, "user", "--apply") == 0
    assert (home / "alt-codex/AGENTS.md").exists()
    assert not (home / ".codex/AGENTS.md").exists()


def test_cumulative_files_are_reported_including_nested_claude_rules(home, capsys):
    (home / ".gemini").mkdir()
    (home / ".gemini/GEMINI.md").write_text("old global rules\n")
    (home / ".claude/rules/team").mkdir(parents=True)
    (home / ".claude/rules/team/style.md").write_text("nested rule\n")
    run(home, "user")
    out = capsys.readouterr().out
    assert "GEMINI.md also loads" in out and "team/style.md also loads" in out


def test_stale_generated_source_fails_preflight_and_writes_nothing(home, monkeypatch):
    real = inst.render_user
    monkeypatch.setattr(inst, "render_user", lambda: {**real(), "codex/AGENTS.md": "different\n"})
    assert run(home, "user", "--apply") == 1
    assert not any(home.rglob("*"))


def test_symlinked_destination_blocks(home, tmp_path_factory):
    target = tmp_path_factory.mktemp("dotfiles") / "CLAUDE.md"
    target.write_text("managed elsewhere\n")
    (home / ".claude").mkdir()
    os.symlink(target, home / ".claude/CLAUDE.md")
    assert run(home, "user", "--apply") == 2
    assert target.read_text() == "managed elsewhere\n" and (home / ".claude/CLAUDE.md").is_symlink()


def test_failure_midway_rolls_back_every_change(home, monkeypatch):
    (home / ".claude").mkdir()
    (home / ".claude/CLAUDE.md").write_text("original claude\n")
    before = snapshot(home)
    real, calls = inst.atomic_write, []

    def flaky(dest, data, *mode):
        calls.append(dest)
        if len(calls) == 3:
            raise OSError("disk full (simulated)")
        real(dest, data, *mode)

    monkeypatch.setattr(inst, "atomic_write", flaky)
    assert run(home, "user", "--apply") == 3
    monkeypatch.setattr(inst, "atomic_write", real)
    after = {p: b for p, b in snapshot(home).items() if "backups" not in p.parts}   # a failed run keeps its backups
    assert after == before, "originals restored and created files removed"


def test_interrupt_right_after_a_write_still_rolls_back(home, monkeypatch):
    (home / ".codex").mkdir(); (home / CODEX).write_text("# Mine\n")
    real, calls = inst.atomic_write, []
    def interrupted(dest, data, *mode):
        real(dest, data, *mode)
        calls.append(dest)
        if len(calls) == 1:   # only the install's write; the rollback's own write must go through
            raise KeyboardInterrupt
    monkeypatch.setattr(inst, "atomic_write", interrupted)
    assert run(home, "user", "--apply", "--only", "codex") == 3
    assert (home / CODEX).read_text() == "# Mine\n"


def test_rollback_refuses_a_backup_that_changed(home, capsys):
    (home / ".codex").mkdir(); (home / CODEX).write_text("# Mine\n")
    run(home, "user", "--apply", "--only", "codex")
    record = next((home / ".config/agent-standards/installs").glob("*.json"))
    installed = (home / CODEX).read_bytes()
    Path(json.loads(record.read_text())["entries"][0]["backup"]).write_text("damaged\n")
    assert run(home, "rollback", record.stem) == 1 and (home / CODEX).read_bytes() == installed
    assert "changed since the install" in capsys.readouterr().out


def test_rollback_passes_over_a_file_that_is_already_the_original(home):
    (home / ".codex").mkdir(); (home / CODEX).write_text("# Mine\n")
    run(home, "user", "--apply", "--only", "codex")
    record = next((home / ".config/agent-standards/installs").glob("*.json"))
    (home / CODEX).write_text("# Mine\n")          # as an interrupted rollback would leave it
    assert run(home, "rollback", record.stem) == 0 and (home / CODEX).read_text() == "# Mine\n"


def test_interrupt_right_after_the_record_leaves_no_record(home, monkeypatch):
    real = inst.atomic_write
    def interrupted(dest, data, *mode):
        real(dest, data, *mode)
        if dest.suffix == ".json":
            raise KeyboardInterrupt
    monkeypatch.setattr(inst, "atomic_write", interrupted)
    assert run(home, "user", "--apply", "--only", "codex") == 3
    assert not (home / CODEX).exists() and not list((home / ".config/agent-standards/installs").glob("*.json"))


def test_install_keeps_the_file_mode(home):
    (home / ".codex").mkdir(); (home / CODEX).write_text("# Mine\n"); (home / CODEX).chmod(0o640)
    run(home, "user", "--apply", "--only", "codex")
    assert (home / CODEX).stat().st_mode & 0o777 == 0o640


def test_rollback_restores_a_completed_install(home):
    (home / ".gemini").mkdir()
    (home / ".gemini/AGENTS.md").write_text("old gemini\n")
    assert run(home, "user", "--apply") == 0
    record = next((home / ".config/agent-standards/installs").glob("*.json"))
    stamp = json.loads(record.read_text())["stamp"]
    assert run(home, "rollback", stamp) == 0
    assert (home / ".gemini/AGENTS.md").read_text() == "old gemini\n"
    assert not (home / ".codex/AGENTS.md").exists()


def test_rollback_leaves_files_edited_after_install(home):
    assert run(home, "user", "--apply") == 0
    stamp = json.loads(next((home / ".config/agent-standards/installs").glob("*.json")).read_text())["stamp"]
    (home / ".codex/AGENTS.md").write_text("edited by hand later\n")
    assert run(home, "rollback", stamp) == 1
    assert (home / ".codex/AGENTS.md").read_text() == "edited by hand later\n"


def test_only_selects_tools_and_claude_pulls_in_canonical(home):
    assert run(home, "user", "--apply", "--only", "claude") == 0
    assert (home / ".claude/CLAUDE.md").exists() and (home / ".config/agent-standards/AGENTS.md").exists()
    assert not (home / ".codex/AGENTS.md").exists()
    with pytest.raises(SystemExit):
        run(home, "user", "--only", "cursor")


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


def test_project_codex_override_blocks_install_but_not_removal(home, tmp_path_factory, capsys):
    repo = tmp_path_factory.mktemp("repo")
    (repo / "AGENTS.override.md").write_text("temporary override\n")
    assert run(home, "project", str(repo), "--profile", "python-jax", "--apply") == 2
    assert "AGENTS.override.md exists" in capsys.readouterr().out
    assert not (repo / "AGENTS.md").exists(), "nothing written when blocked"
    assert run(home, "project", str(repo), "--profile", "python-jax", "--apply", "--force") == 0
    assert run(home, "project", str(repo), "--remove", "--apply") == 0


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


def test_relative_codex_home_is_recorded_as_an_absolute_path(home, monkeypatch):
    monkeypatch.chdir(home)
    monkeypatch.setenv("CODEX_HOME", "codex-rel")
    assert run(home, "user", "--apply", "--only", "codex") == 0
    record = json.loads(next((home / ".config/agent-standards/installs").glob("*.json")).read_text())
    dest = Path(record["entries"][0]["dest"])
    assert dest.is_absolute() and dest.parts[-2:] == ("codex-rel", "AGENTS.md")


def test_edit_made_during_a_failing_run_is_not_overwritten(home, monkeypatch):
    (home / ".codex").mkdir(); (home / CODEX).write_text("# Mine\n")
    real, calls = inst.atomic_write, []

    def write_then_user_edits(dest, data, *mode):
        real(dest, data, *mode)
        calls.append(dest)
        if calls.count(home / CODEX) == 1 and dest == home / CODEX:  # the user saves the file right after the installer's own write
            dest.write_text("edited while the installer ran\n")

    monkeypatch.setattr(inst, "atomic_write", write_then_user_edits)
    assert run(home, "user", "--apply", "--only", "codex") == 3
    assert (home / CODEX).read_text() == "edited while the installer ran\n"


def test_directory_at_the_destination_fails_preflight(home):
    (home / CODEX).mkdir(parents=True)
    assert run(home, "user", "--apply", "--only", "codex") == 1 and (home / CODEX).is_dir()


def test_any_spelling_of_the_import_keeps_the_canonical_file():
    assert inst.imports_canonical("notes\n@../.config/agent-standards/AGENTS.md\n")
    assert not inst.imports_canonical("see .config/agent-standards/AGENTS.md\n")


def test_project_claude_file_with_an_older_adapter_warns(home, tmp_path_factory, capsys):
    repo = tmp_path_factory.mktemp("repo")
    (repo / "CLAUDE.md").write_text(gen.render("python-jax")["CLAUDE.md"] + "\nmy notes\n")
    run(home, "project", str(repo), "--profile", "python-jax")
    assert "older copy" in capsys.readouterr().out


def test_ctrl_c_midway_rolls_back_every_change(home, monkeypatch):
    (home / ".claude").mkdir(); (home / CLAUDE).write_text("original claude\n")
    before = snapshot(home)
    real, calls = inst.atomic_write, []

    def interrupted(dest, data, *mode):
        calls.append(dest)
        if len(calls) == 3:
            raise KeyboardInterrupt
        real(dest, data, *mode)

    monkeypatch.setattr(inst, "atomic_write", interrupted)
    assert run(home, "user", "--apply") == 3
    assert {p: b for p, b in snapshot(home).items() if "backups" not in p.parts} == before


def test_inline_or_relative_import_counts_everywhere(home, capsys):
    assert inst.imports_canonical("See @~/.config/agent-standards/AGENTS.md for my policy.\n")
    (home / ".claude").mkdir(); (home / CLAUDE).write_text("@../.config/agent-standards/AGENTS.md\n")
    run(home, "user", "--only", "claude")
    assert "older copy" in capsys.readouterr().out


def latest_stamp(home):
    return max((home / ".config/agent-standards/installs").glob("2*[0-9].json")).stem


def test_edit_saved_while_the_backup_is_made_is_not_overwritten(home, monkeypatch):
    (home / ".codex").mkdir(); (home / CODEX).write_text("# Mine\n")
    real = inst.shutil.copy2
    def copy_then_user_edits(src, dst, **kw):
        real(src, dst, **kw)
        Path(src).write_text("# Mine, edited\n")
    monkeypatch.setattr(inst.shutil, "copy2", copy_then_user_edits)
    assert run(home, "user", "--apply", "--only", "codex") == 3
    assert (home / CODEX).read_text() == "# Mine, edited\n"


def test_closed_output_pipe_does_not_stop_the_rollback(home, monkeypatch):
    real = inst.atomic_write
    def flaky(dest, data, *mode):
        if dest == home / GEMINI:
            raise OSError("disk full (simulated)")
        real(dest, data, *mode)
    def closed(*args):
        raise BrokenPipeError
    plan = inst.preflight(inst.user_targets(home, ["codex", "antigravity"]), home, False)[0]
    monkeypatch.setattr(inst, "atomic_write", flaky)
    monkeypatch.setattr(inst, "print", closed, raising=False)
    assert inst.apply(plan, home) == 3 and not (home / CODEX).exists()


def test_rollback_keeps_the_canonical_file_while_an_edited_claude_file_imports_it(home, capsys):
    run(home, "user", "--apply", "--only", "claude")
    (home / CLAUDE).write_text((home / CLAUDE).read_text() + "my own line\n")
    stamp = latest_stamp(home)
    assert run(home, "rollback", stamp) == 1 and (home / CANON).exists()
    assert "still imports" in capsys.readouterr().out
    (home / CLAUDE).write_text((home / CLAUDE).read_text().removesuffix("my own line\n"))   # sorted out: the retry finishes
    assert run(home, "rollback", stamp) == 0
    assert not (home / CANON).exists() and not (home / CLAUDE).exists()


def test_rollback_of_a_removal_restores_the_file_mode(home):
    run(home, "user", "--apply", "--only", "codex")
    (home / CODEX).chmod(0o600)
    run(home, "user", "--remove", "--apply", "--only", "codex")
    assert run(home, "rollback", latest_stamp(home)) == 0
    assert (home / CODEX).stat().st_mode & 0o777 == 0o600


def test_files_a_failed_run_could_not_undo_can_be_rolled_back_later(home, monkeypatch, capsys):
    (home / ".codex").mkdir(); (home / CODEX).write_text("# Mine\n")
    real = inst.atomic_write
    def flaky(dest, data, *mode):
        if dest == home / GEMINI or data == b"# Mine\n":        # the second install write and the undo both fail
            raise OSError("disk full (simulated)")
        real(dest, data, *mode)
    monkeypatch.setattr(inst, "atomic_write", flaky)
    assert run(home, "user", "--apply", "--only", "codex,antigravity") == 3
    monkeypatch.setattr(inst, "atomic_write", real)
    stamp = latest_stamp(home)
    assert f"rollback {stamp}" in capsys.readouterr().out
    assert run(home, "rollback", stamp) == 0 and (home / CODEX).read_text() == "# Mine\n"


@pytest.mark.parametrize("profile", ["julia-sciml", "python-jax", "mixed-julia-jax"])
def test_a_fresh_install_fits_the_size_limits(home, tmp_path_factory, profile, capsys):
    run(home, "project", str(tmp_path_factory.mktemp("repo")), "--profile", profile)
    run(home, "user")
    assert "-byte limit" not in capsys.readouterr().out


def test_unreadable_claude_file_fails_removal_preflight(home, monkeypatch, capsys):
    run(home, "user", "--apply", "--only", "claude")
    real = Path.read_bytes
    def denied(self):
        if self == home / CLAUDE:
            raise PermissionError("denied (simulated)")
        return real(self)
    monkeypatch.setattr(Path, "read_bytes", denied)
    for only in ("claude", "canonical"):
        assert run(home, "user", "--remove", "--apply", "--only", only) == 1
    assert "denied" in capsys.readouterr().out and (home / CANON).exists()


def test_two_targets_that_are_one_file_fail_preflight_and_can_be_removed(home, tmp_path_factory, monkeypatch, capsys):
    repo = tmp_path_factory.mktemp("repo")
    (repo / "AGENTS.md").write_text("mine\n"); (repo / "CLAUDE.md").symlink_to("AGENTS.md")
    assert run(home, "project", str(repo), "--profile", "python-jax", "--apply", "--force") == 1
    assert "are the same file" in capsys.readouterr().out and (repo / "AGENTS.md").read_text() == "mine\n"
    (repo / "AGENTS.md").write_text(blocks.put_block("mine\n", "python-jax", VERSION, "rules\n"))
    assert run(home, "project", str(repo), "--remove", "--apply") == 0
    assert (repo / "AGENTS.md").read_text() == "mine\n" and (repo / "CLAUDE.md").is_symlink()
    monkeypatch.setenv("CODEX_HOME", str(home / ".gemini"))
    assert run(home, "user") == 1


def test_removal_through_a_link_takes_the_block_out_of_the_real_file(home, tmp_path_factory):
    repo = tmp_path_factory.mktemp("repo")
    (repo / "CLAUDE.md").write_text(blocks.put_block("mine\n", "python-jax", VERSION, "rules\n"))
    (repo / "AGENTS.md").symlink_to("CLAUDE.md")
    assert run(home, "project", str(repo), "--remove", "--apply") == 0
    assert (repo / "CLAUDE.md").read_text() == "mine\n" and (repo / "AGENTS.md").is_symlink()


def test_a_link_that_would_not_be_written_does_not_block(home):
    (home / ".codex").mkdir(); (home / "real.md").write_text("mine\n"); (home / CODEX).symlink_to("../real.md")
    run(home, "user", "--apply", "--only", "antigravity")
    assert run(home, "user", "--remove", "--apply") == 0
    assert (home / CODEX).is_symlink() and not (home / GEMINI).exists()


def test_a_failed_undo_of_two_files_is_finished_by_one_retry(home, monkeypatch):
    real, unlink = inst.atomic_write, Path.unlink
    def flaky(dest, data, *mode):
        if dest == home / CODEX:
            raise OSError("disk full (simulated)")
        real(dest, data, *mode)
    def stuck(self, *args, **kw):
        if self in (home / CLAUDE, home / CANON):
            raise OSError("busy (simulated)")
        unlink(self, *args, **kw)
    with monkeypatch.context() as m:
        m.setattr(inst, "atomic_write", flaky); m.setattr(Path, "unlink", stuck)
        assert run(home, "user", "--apply") == 3
    assert run(home, "rollback", latest_stamp(home)) == 0
    assert not (home / CLAUDE).exists() and not (home / CANON).exists()


def test_empty_only_is_an_error_not_every_tool(home):
    run(home, "user", "--apply")
    before = snapshot(home)
    for only in ("", " , "):                                     # e.g. --only "$UNSET"
        with pytest.raises(SystemExit):
            run(home, "user", "--remove", "--apply", "--only", only)
    assert snapshot(home) == before


def test_project_rollback_keeps_agents_md_while_an_edited_claude_md_imports_it(home, tmp_path_factory):
    repo = tmp_path_factory.mktemp("repo")
    run(home, "project", str(repo), "--profile", "python-jax", "--apply")
    (repo / "CLAUDE.md").write_text((repo / "CLAUDE.md").read_text() + "my notes\n")
    assert run(home, "rollback", latest_stamp(home)) == 1 and (repo / "AGENTS.md").exists()


def test_project_rollback_ignores_an_import_the_user_already_had(home, tmp_path_factory):
    repo = tmp_path_factory.mktemp("repo")
    (repo / "CLAUDE.md").write_text("@AGENTS.md\n")
    run(home, "project", str(repo), "--profile", "python-jax", "--apply")
    assert run(home, "rollback", latest_stamp(home)) == 0
    assert (repo / "CLAUDE.md").read_text() == "@AGENTS.md\n" and not (repo / "AGENTS.md").exists()


def test_removal_refuses_two_links_to_one_outside_file(home, tmp_path_factory):
    repo = tmp_path_factory.mktemp("repo")
    (home / "shared.md").write_text(blocks.put_block("mine\n", "python-jax", VERSION, "rules\n"))
    for name in ("AGENTS.md", "CLAUDE.md"):
        (repo / name).symlink_to(home / "shared.md")
    assert run(home, "project", str(repo), "--remove", "--apply", "--force") == 1
    assert (repo / "AGENTS.md").is_symlink()


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write read-only files")
def test_read_only_file_fails_preflight_only_when_it_would_change(home):
    (home / ".codex").mkdir(); (home / CODEX).write_text("# Mine\n"); (home / CODEX).chmod(0o444)
    assert run(home, "user", "--apply", "--only", "codex") == 1 and (home / CODEX).read_text() == "# Mine\n"
    assert run(home, "user", "--remove", "--apply", "--only", "codex") == 0


def test_a_file_in_place_of_the_records_folder_still_rolls_back(home):
    (home / ".config/agent-standards").mkdir(parents=True)
    (home / ".config/agent-standards/installs").write_text("in the way\n")
    assert run(home, "user", "--apply", "--only", "codex") == 3 and not (home / CODEX).exists()


def test_a_parent_that_is_not_a_folder_fails_preflight(home):
    (home / ".codex").write_text("a file\n")
    (home / ".gemini").symlink_to("/nonexistent")
    for tool in ("codex", "antigravity"):
        assert run(home, "user", "--only", tool) == 1


@pytest.mark.parametrize("before_write", [True, False])
def test_a_killed_install_can_be_rolled_back(home, monkeypatch, before_write):
    (home / ".claude").mkdir(); (home / CLAUDE).write_text("# Mine\n")
    real = inst.atomic_write

    class Killed(BaseException):  # not caught by apply(), like SIGKILL
        pass

    def die_at_codex(dest, data, *mode):
        if dest == home / CODEX and before_write:
            raise Killed
        real(dest, data, *mode)
        if dest == home / CODEX:
            raise Killed

    monkeypatch.setattr(inst, "atomic_write", die_at_codex)
    with pytest.raises(Killed):
        run(home, "user", "--apply", "--only", "claude,codex")
    monkeypatch.setattr(inst, "atomic_write", real)
    assert (home / CLAUDE).read_text() != "# Mine\n"
    assert run(home, "rollback", latest_stamp(home)) == 0
    assert (home / CLAUDE).read_text() == "# Mine\n" and not (home / CODEX).exists() and not (home / CANON).exists()


def test_rollback_takes_a_stamp_not_a_path(home):
    victim, record = home / "victim", home / "evil.json"
    victim.write_text("keep")
    record.write_text(json.dumps({"entries": [{"dest": str(victim), "backup": None, "installed_sha256": inst.sha(b"keep")}]}))
    assert run(home, "rollback", str(record.with_suffix(""))) == 1 and victim.exists()


def test_edit_made_while_the_record_is_written_is_kept(home, monkeypatch):
    (home / ".codex").mkdir(); (home / CODEX).write_text("# Mine\n")
    real = inst.write_record

    def record_then_user_edits(path, stamp, entries, **kw):
        real(path, stamp, entries, **kw)
        if entries and entries[-1]["dest"] == str(home / CODEX):
            (home / CODEX).write_text("edited meanwhile\n")

    monkeypatch.setattr(inst, "write_record", record_then_user_edits)
    assert run(home, "user", "--apply", "--only", "codex") == 3
    assert (home / CODEX).read_text() == "edited meanwhile\n" and not (home / CANON).exists()
