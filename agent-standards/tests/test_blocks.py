"""Managed-block text functions. Run: uv run pytest tests/test_blocks.py"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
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
    "<!-- agent-standards:begin user -->\nx\n<!-- agent-standards:end -->\n",   # no version
    ("<!-- agent-standards:begin user 1 -->\na\n<!-- agent-standards:end -->\n"
    "<!-- agent-standards:begin user 1 -->\nb\n<!-- agent-standards:end -->\n"),
])

def test_malformed_markers_raise(bad):
    with pytest.raises(b.MarkerError):
        b.find_block(bad)


def test_markers_with_trailing_spaces_are_found():
    text = b.put_block("top\n", "user", "1", BODY).replace(" -->\n", " -->  \n")
    assert b.find_block(text)[2:] == ("user", "1")


def test_indented_markers_are_found():
    text = b.put_block("top\n", "user", "1", BODY).replace("<!-- agent", "  <!-- agent")
    assert b.find_block(text)[2:] == ("user", "1") and b.drop_block(text) == "top\n"
