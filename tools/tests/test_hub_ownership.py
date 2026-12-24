from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REMOVED = ("deep-learning-hub", "statistical-physics-hub")


def shipped_files():
    for path in sorted((ROOT / "plugins").rglob("*")):
        rel = path.relative_to(ROOT).as_posix()
        # eval graders and recorded calibration runs name what existed then
        recorded = "/evals/" in rel or "/references/experiments/" in rel or "calibration-raw" in rel
        if path.suffix in {".md", ".py", ".json"} and not recorded:
            yield rel, path.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", REMOVED)
def test_nothing_shipped_names_a_removed_hub(name):
    assert [rel for rel, text in shipped_files() if name in text] == []
