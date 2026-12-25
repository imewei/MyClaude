"""validation_inputs.py is eng-feature-dev's deploy gate: it must catch every kind of stale input and fail closed."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).parent.parent.parent
    / "plugins/dev-suite/skills/eng-feature-dev/scripts/validation_inputs.py"
)
spec = importlib.util.spec_from_file_location("validation_inputs", SCRIPT)
vi = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
spec.loader.exec_module(vi)  # type: ignore[union-attr]

SHA = "0" * 64


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "src.py").write_text("x = 1\n")
    (tmp_path / "plan.md").write_text("plan\n")
    (tmp_path / "data" / "sub").mkdir(parents=True)
    (tmp_path / "data" / "a.csv").write_text("1\n")
    (tmp_path / "data" / "sub" / "n.csv").write_text("n\n")
    return tmp_path


def validation(repo, status="pass", block=None):
    block = block or vi.render(["src.py", "plan.md"], ["data"], repo)
    path = repo / "validation.md"
    path.write_text(f"status: {status}\ncommit: abc\n\n{block}\n")
    return path


def wrap(*lines):
    return "\n".join([vi.START, *lines, vi.END])


def test_a_fresh_block_is_current(repo):
    assert vi.check(validation(repo), repo) == []


def test_main_check_is_zero_when_current_and_one_with_the_problem_when_stale(repo, capsys):
    path = validation(repo)
    assert vi.main(["check", "--root", str(repo), str(path)]) == 0
    assert "ok" in capsys.readouterr().out
    (repo / "src.py").write_text("x = 2\n")
    assert vi.main(["check", "--root", str(repo), str(path)]) == 1
    assert "changed: src.py" in capsys.readouterr().out


def test_write_then_check_through_the_cli_and_the_default_root(repo, capsys, monkeypatch):
    monkeypatch.chdir(repo)
    assert vi.main(["write", "--data-dir", "data", "src.py", "plan.md"]) == 0
    block = capsys.readouterr().out
    (repo / "validation.md").write_text(f"status: pass\n\n{block}")
    assert vi.main(["check", "validation.md"]) == 0
    (repo / "data" / "sub" / "n.csv").write_text("changed\n")
    assert vi.main(["check", "validation.md"]) == 1


def test_a_changed_file_is_stale(repo):
    path = validation(repo)
    (repo / "src.py").write_text("x = 2\n")
    assert vi.check(path, repo) == ["changed: src.py"]


def test_a_missing_file_is_stale(repo):
    path = validation(repo)
    (repo / "plan.md").unlink()
    assert vi.check(path, repo) == ["missing: plan.md"]


def test_a_data_directory_file_added_or_removed_is_stale(repo):
    path = validation(repo)
    (repo / "data" / "b.csv").write_text("2\n")
    (problem,) = vi.check(path, repo)
    assert problem == "data-dir changed: data (b.csv)"
    (repo / "data" / "b.csv").unlink()
    (repo / "data" / "sub" / "n.csv").unlink()
    (problem,) = vi.check(path, repo)
    assert problem == "data-dir changed: data (sub/n.csv)"


def test_a_regenerated_data_file_with_the_same_name_is_stale(repo):
    path = validation(repo)
    (repo / "data" / "a.csv").write_text("2\n")
    assert vi.check(path, repo) == ["data-dir changed: data (a.csv)"]


def test_a_nested_data_file_is_hashed(repo):
    path = validation(repo)
    (repo / "data" / "sub" / "n.csv").write_text("changed\n")
    assert vi.check(path, repo) == ["data-dir changed: data (sub/n.csv)"]


def test_bytecode_in_a_recorded_directory_is_not_an_input(repo):
    (repo / "tests").mkdir()
    (repo / "tests/test_a.py").write_text("pass\n")
    before = vi.listing(repo / "tests")
    (repo / "tests/__pycache__").mkdir()
    (repo / "tests/__pycache__/test_a.pyc").write_bytes(b"x")
    assert vi.listing(repo / "tests") == before
    (repo / "tests/conftest.py").write_text("pass\n")
    assert vi.listing(repo / "tests") != before


def test_a_deleted_data_directory_is_stale(repo):
    path = validation(repo)
    for f in sorted((repo / "data").rglob("*"), reverse=True):
        f.rmdir() if f.is_dir() else f.unlink()
    (repo / "data").rmdir()
    assert vi.check(path, repo) == ["missing data-dir: data"]


def test_the_last_inputs_block_wins_after_a_rerun(repo):
    path = validation(repo)
    (repo / "src.py").write_text("x = 2\n")
    assert vi.check(path, repo) == ["changed: src.py"]
    with path.open("a") as f:
        f.write(vi.render(["src.py", "plan.md"], ["data"], repo) + "\n")
    assert vi.check(path, repo) == []


def test_status_must_be_exactly_one_pass_line(repo):
    assert vi.check(validation(repo, "pending"), repo) == ["status is pending, not pass"]
    assert vi.check(validation(repo, "fail"), repo) == ["status is fail, not pass"]
    assert vi.check(validation(repo, "passed"), repo) == ["status is passed, not pass"]
    path = validation(repo)
    path.write_text("status: pass\nstatus: fail\n" + path.read_text().split("\n", 1)[1])
    assert vi.check(path, repo) == ["expected one status line, found 2"]
    path.write_text(vi.render(["src.py"], [], repo))
    assert vi.check(path, repo) == ["expected one status line, found 0"]


@pytest.mark.parametrize(
    ("block", "message"),
    [
        (wrap(f"{SHA} src.py"), "malformed inputs line"),  # one space between hash and name
        (wrap(f" {SHA}  src.py"), "malformed inputs line"),  # leading space
        (wrap("deadbeef  src.py"), "malformed inputs line"),  # not a 64-hex hash
        (wrap(f"{SHA}  src.py", f"  {SHA}  orphan.csv"), "malformed inputs line"),  # entry outside a data-dir
        (wrap(), "inputs block lists no files"),
        (wrap("", "  "), "inputs block lists no files"),
        (wrap(f"{SHA}  src.py", "# data-dir d", "# data-dir d"), "duplicate data-dir section"),
        ("<!-- inputs -->\nno end marker", "no inputs block"),
    ],
)
def test_a_malformed_block_fails_closed(repo, block, message):
    problems = vi.check(validation(repo, block=block), repo)
    assert len(problems) == 1 and message in problems[0]


def test_unbalanced_markers_fail_closed(repo):
    path = validation(repo)
    with path.open("a") as f:
        f.write(f"\n{vi.START}\nunterminated rerun\n")
    assert vi.check(path, repo) == ["unbalanced inputs markers"]


def test_no_inputs_block_is_reported(repo):
    path = repo / "validation.md"
    path.write_text("status: pass\n")
    assert [p for p in vi.check(path, repo) if "no inputs block" in p]


def test_a_missing_validation_file_is_a_problem_not_a_traceback(repo, capsys):
    assert vi.main(["check", "--root", str(repo), str(repo / "nope.md")]) == 1
    assert "cannot read" in capsys.readouterr().out


def test_a_path_outside_root_is_unverifiable(repo, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "sec.txt"
    outside.write_text("s\n")
    for rel in (str(outside), "../" + outside.parent.name + "/sec.txt"):
        problems = vi.check(validation(repo, block=wrap(f"{SHA}  {rel}")), repo)
        assert len(problems) == 1 and problems[0].startswith("unverifiable:")


def test_a_symlinked_directory_in_a_data_dir_is_refused(repo, tmp_path_factory):
    real = tmp_path_factory.mktemp("real")
    (real / "f").write_text("1\n")
    (repo / "data" / "link").symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinked directory"):
        vi.render(["src.py"], ["data"], repo)


def test_file_names_with_spaces_round_trip(repo):
    (repo / "my file  v2.py").write_text("y\n")
    path = validation(repo, block=vi.render(["my file  v2.py"], [], repo))
    assert vi.check(path, repo) == []
    (repo / "my file  v2.py").write_text("z\n")
    assert vi.check(path, repo) == ["changed: my file  v2.py"]


def test_crlf_in_validation_md_still_checks(repo):
    path = validation(repo)
    path.write_bytes(path.read_text().replace("\n", "\r\n").encode())
    assert vi.check(path, repo) == []


def test_write_refuses_a_path_that_is_not_a_file(repo, capsys):
    assert vi.main(["write", "--root", str(repo), "nope.py"]) == 2
    assert "not a file" in capsys.readouterr().err


def test_write_refuses_a_data_directory_that_does_not_exist(repo, capsys):
    assert vi.main(["write", "--root", str(repo), "--data-dir", "data/typo", "src.py"]) == 2
    assert "not a directory" in capsys.readouterr().err


def test_write_refuses_an_empty_data_directory(repo, capsys):
    (repo / "empty").mkdir()
    assert vi.main(["write", "--root", str(repo), "--data-dir", "empty", "src.py"]) == 2
    assert "has no files" in capsys.readouterr().err


def test_write_refuses_a_path_outside_root(repo):
    assert vi.main(["write", "--root", str(repo), "../x.py"]) == 2


def test_a_repeated_data_dir_is_written_once_and_checks_clean(repo):
    block = vi.render(["src.py"], ["data", "data"], repo)
    assert block.count(vi.DIR_MARK) == 1
    assert vi.check(validation(repo, block=block), repo) == []
