"""live_text: comments and fenced examples must not count as artifact content."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_path = ROOT / "plugins/research-suite/skills/_research-commons/scripts/live_text.py"
_spec = importlib.util.spec_from_file_location("live_text", _path)
assert _spec and _spec.loader
lt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lt)


def test_comment_and_fence_are_blanked_and_lines_kept() -> None:
    src = "## Decision\n<!-- - Decision: Abandon -->\n```\n- Decision: Refine\n```\n~~~md\n## Decision\n~~~\nlive `x`\n"
    out = lt.live_text(src)
    assert out.count("\n") == src.count("\n")
    assert "Abandon" not in out and "Refine" not in out
    assert out.count("## Decision") == 1
    assert "live `x`" in out


def test_longer_closing_fence_and_mismatched_marker() -> None:
    out = lt.live_text("````\n```\ninner\n```\n````\nafter\n")
    assert "inner" not in out and "after" in out
    out = lt.live_text("```\nx\n~~~\ny\n```\nz\n")
    assert "x" not in out and "y" not in out and "z" in out


def test_multiline_comment() -> None:
    out = lt.live_text("a\n<!--\nhidden\n-->\nb\n")
    assert "hidden" not in out and "a" in out and "b" in out


def test_unterminated_reported() -> None:
    assert lt.unterminated("ok\n") == []
    assert any("comment" in p for p in lt.unterminated("a\n<!-- never closed\nb\n"))
    assert any("fenced" in p for p in lt.unterminated("a\n```\nb\n"))


def test_indented_fence_markers_follow_the_zero_to_three_space_rule() -> None:
    # a four-space-indented marker is code inside the fence, not a closer
    src = "```\n    ```\n- Decision: Refine\n    ```\n```\nafter\n"
    out = lt.live_text(src)
    assert "Refine" not in out and "after" in out
    assert lt.unterminated(src) == []


def test_literal_comment_delimiter_inside_a_fence_is_not_a_comment() -> None:
    src = "```html\n<!-- example\n```\n- Decision: Refine\n"
    out = lt.live_text(src)
    assert "Decision: Refine" in out
    assert lt.unterminated(src) == []


def test_fence_marker_inside_a_comment_is_not_a_fence() -> None:
    src = "<!--\n```\n-->\n- Decision: Refine\n"
    out = lt.live_text(src)
    assert "Decision: Refine" in out
    assert lt.unterminated(src) == []


def test_inline_comment_keeps_surrounding_text() -> None:
    assert lt.live_text("a <!-- x --> b\n").split() == ["a", "b"]
