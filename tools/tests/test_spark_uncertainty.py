"""Tests for the shared weakest-assumption validator (_research-commons/scripts/uncertainty.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "plugins/research-suite/skills/_research-commons/scripts/uncertainty.py"
_spec = importlib.util.spec_from_file_location("spark_uncertainty", _PATH)
assert _spec and _spec.loader
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
check_block = _mod.check_block

_BLOCK = (
    "## Weakest assumption\n"
    "- Assumption: the slow mode exists\n"
    "- Collapses the idea if wrong: {collapses}\n"
    "- Cheapest test: one rheometer sweep\n"
    "- Changes direction if resolved: {changes}\n"
)


def test_valid_block_passes() -> None:
    assert check_block(_BLOCK.format(collapses="yes", changes="no")) == []


@pytest.mark.parametrize("bad", ["yes | no", "no idea", "maybe", "", "yes, maybe", "Yes, because the design rests on it"])
def test_enum_must_be_exactly_yes_or_no(bad: str) -> None:
    assert check_block(_BLOCK.format(collapses=bad, changes="no"))


def test_trailing_period_and_case_are_allowed() -> None:
    assert check_block(_BLOCK.format(collapses="Yes", changes="no.")) == []


def test_duplicate_field_flagged() -> None:
    text = _BLOCK.format(collapses="yes", changes="no") + "- Assumption: a second one\n"
    assert any("more than once" in p for p in check_block(text))


def test_empty_field_does_not_borrow_next_bullet() -> None:
    text = (
        "## Weakest assumption\n- Assumption:\n- Collapses the idea if wrong: yes\n"
        "- Cheapest test: t\n- Changes direction if resolved: no\n"
    )
    assert any("Assumption" in p for p in check_block(text))


def test_missing_block_flagged() -> None:
    assert check_block("## Other\ntext\n") == ["missing '## Weakest assumption' block"]


def test_duplicate_block_heading_flagged() -> None:
    good = _BLOCK.format(collapses="yes", changes="no")
    assert any("more than one" in p for p in check_block(good + "\n" + good))


def test_block_only_in_comment_or_fence_does_not_count() -> None:
    good = _BLOCK.format(collapses="yes", changes="no")
    assert check_block("<!--\n" + good + "-->\n")
    assert check_block("```\n" + good + "```\n")


def test_unterminated_delimiter_after_the_block_is_reported() -> None:
    good = _BLOCK.format(collapses="yes", changes="no")
    assert any("never closed" in p for p in check_block(good + "\n<!-- oops\n"))
    assert any("never closed" in p for p in check_block(good + "\n~~~\ncode\n"))
