"""validation_inputs.py is eng-feature-dev's deploy gate: it must catch every kind of stale input."""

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


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "src.py").write_text("x = 1\n")
    (tmp_path / "plan.md").write_text("plan\n")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.csv").write_text("1\n")
    return tmp_path


def validation(repo, status="pass"):
    block = vi.render(["src.py", "plan.md"], ["data"], repo)
    path = repo / "validation.md"
    path.write_text(f"status: {status}\ncommit: abc\n\n{block}\n")
    return path


def test_a_fresh_block_is_current(repo):
    assert vi.check(validation(repo), repo) == []
    assert vi.main(["check", "--root", str(repo), str(repo / "validation.md")]) == 0


def test_a_changed_file_is_stale(repo):
    path = validation(repo)
    (repo / "src.py").write_text("x = 2\n")
    assert vi.check(path, repo) == ["changed: src.py"]


def test_a_missing_file_is_stale(repo):
    path = validation(repo)
    (repo / "plan.md").unlink()
    assert vi.check(path, repo) == ["missing: plan.md"]


def test_a_data_directory_file_list_change_is_stale(repo):
    path = validation(repo)
    (repo / "data" / "b.csv").write_text("2\n")
    (problem,) = vi.check(path, repo)
    assert problem.startswith("data-dir changed: data") and "b.csv" in problem


def test_a_regenerated_data_file_with_the_same_name_is_stale(repo):
    path = validation(repo)
    (repo / "data" / "a.csv").write_text("2\n")
    (problem,) = vi.check(path, repo)
    assert problem.startswith("data-dir changed: data") and "a.csv" in problem


def test_the_last_inputs_block_wins_after_a_rerun(repo):
    path = validation(repo)
    (repo / "src.py").write_text("x = 2\n")
    assert vi.check(path, repo) == ["changed: src.py"]
    with path.open("a") as f:
        f.write(vi.render(["src.py", "plan.md"], ["data"], repo) + "\n")
    assert vi.check(path, repo) == []


def test_pending_or_missing_status_blocks_deploy(repo):
    assert any("status is pending" in p for p in vi.check(validation(repo, "pending"), repo))
    path = repo / "validation.md"
    path.write_text(vi.render(["src.py"], [], repo))
    assert any("status is missing" in p for p in vi.check(path, repo))


def test_no_inputs_block_is_reported(repo):
    path = repo / "validation.md"
    path.write_text("status: pass\n")
    assert any("no inputs block" in p for p in vi.check(path, repo))


def test_write_refuses_a_path_that_is_not_a_file(repo, capsys):
    assert vi.main(["write", "--root", str(repo), "nope.py"]) == 2
    assert "not a file" in capsys.readouterr().err


def test_write_refuses_a_data_directory_that_does_not_exist(repo, capsys):
    assert vi.main(["write", "--root", str(repo), "--data-dir", "data/typo", "src.py"]) == 2
    assert "not a directory" in capsys.readouterr().err
