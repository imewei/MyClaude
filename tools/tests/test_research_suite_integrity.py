"""Research-suite script and hook behavior tests.

These cover the failure modes where the tooling produced a wrong answer while
reporting success: silent bibliography truncation, fabricated symbol
mismatches, and confidently-wrong stage claims injected at session start.

Scripts and hooks live under directories with hyphens, so they are exercised
through subprocess rather than imported.
"""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SUITE = Path(__file__).parent.parent.parent / "plugins" / "research-suite"
HOOKS = SUITE / "hooks"
COMMONS = SUITE / "skills" / "_research-commons" / "scripts"
DEDUPE = SUITE / "skills" / "landscape-scanner" / "scripts" / "dedupe_refs.py"


def run_script(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def hook_context(out: dict) -> str:
    """Model-visible text from a hook's output, whichever supported field carries it."""
    if out.get("decision") == "block":  # SubagentStop: the reason goes to the agent
        return out["reason"]
    return out.get("hookSpecificOutput", {}).get("additionalContext") or out.get("systemMessage", "")


def run_hook(name: str, payload: dict) -> dict:
    """Run a hook with a JSON payload on stdin; return parsed stdout ({} if empty)."""
    result = subprocess.run(
        [sys.executable, str(HOOKS / name)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
        cwd=str(HOOKS),
    )
    assert result.returncode == 0, f"{name} exited {result.returncode}: {result.stderr}"
    return json.loads(result.stdout) if result.stdout.strip() else {}


# --- #1 dedupe_refs.py: silent data destruction ---------------------------

AT_IN_FIELD = """@article{Alpha2020,
  author = {Doe, Jane},
  title = {First Paper},
  year = {2020},
  note = {Contact jane@example.com for data}
}

@article{Beta2021,
  author = {Roe, Rick},
  title = {Second Paper},
  year = {2021}
}
"""

BRACE_ON_SAME_LINE = """@article{Alpha2020,
  author = {Doe, Jane},
  title = {First Paper},
  doi = {10.1/a}}

@article{Beta2021,
  author = {Roe, Rick},
  title = {Second Paper},
  doi = {10.1/b}}
"""


@pytest.mark.parametrize("bib_text", [AT_IN_FIELD, BRACE_ON_SAME_LINE])
def test_dedupe_keeps_both_entries(tmp_path, bib_text):
    """Neither an `@` inside a field nor `}}` on the last line may drop entries."""
    src = tmp_path / "refs.bib"
    src.write_text(bib_text, encoding="utf-8")
    out = tmp_path / "out.bib"

    result = run_script(DEDUPE, str(src), str(out))

    assert result.returncode == 0, result.stderr
    assert "Read 2/2 entries" in result.stderr
    written = out.read_text(encoding="utf-8")
    assert "Alpha2020" in written
    assert "Beta2021" in written


def test_dedupe_still_drops_real_duplicates(tmp_path):
    src = tmp_path / "refs.bib"
    src.write_text(
        "@article{A,\n  doi = {10.1/x}\n}\n\n@article{B,\n  doi = {10.1/X}\n}\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.bib"

    result = run_script(DEDUPE, str(src), str(out))

    assert result.returncode == 0
    assert "dropped 1 duplicate(s)" in result.stderr


def test_dedupe_aborts_without_writing_on_unparseable_input(tmp_path):
    """An unaccountable parse must fail loudly and leave the output untouched."""
    src = tmp_path / "refs.bib"
    src.write_text("@article{Broken,\n  title = {Never closed}\n", encoding="utf-8")
    out = tmp_path / "out.bib"
    out.write_text("PRE-EXISTING\n", encoding="utf-8")

    result = run_script(DEDUPE, str(src), str(out))

    assert result.returncode != 0
    assert "not verified" in result.stderr
    assert out.read_text(encoding="utf-8") == "PRE-EXISTING\n"


def test_dedupe_aborts_on_mid_line_entry_start(tmp_path):
    """An entry opened mid-line must abort, not vanish from both counters."""
    src = tmp_path / "refs.bib"
    src.write_text(
        "@article{A,\n  title = {One}\n} @article{B,\n  title = {Two}\n}\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.bib"

    result = run_script(DEDUPE, str(src), str(out))

    assert result.returncode != 0
    assert "not at line start" in result.stderr
    assert not out.exists()


# --- #3 formalism_code_reconcile.py: false mismatches ---------------------


def test_subscripted_symbol_reconciles(tmp_path):
    """D_{eff} in LaTeX must match D_eff in code, not appear on both sides."""
    tex = tmp_path / "05_formalism.tex"
    tex.write_text(r"The effective diffusivity is $D_{eff} = \frac{k}{6}$.", encoding="utf-8")
    code = tmp_path / "src"
    code.mkdir()
    (code / "model.py").write_text("D_eff = 1.0\n", encoding="utf-8")

    result = run_script(
        COMMONS / "formalism_code_reconcile.py", str(tex), str(code)
    )

    assert result.returncode == 0, result.stderr
    assert "All symbols reconcile." in result.stdout
    assert "D_" not in result.stdout.replace("D_eff", "")


def test_latex_stdlib_filtered_from_identifier_pass(tmp_path):
    """\\frac and \\sqrt are syntax, not unimplemented physics symbols."""
    tex = tmp_path / "f.tex"
    tex.write_text(r"$\frac{\sqrt{x}}{2}$", encoding="utf-8")
    code = tmp_path / "src"
    code.mkdir()
    (code / "m.py").write_text("x = 1\n", encoding="utf-8")

    result = run_script(COMMONS / "formalism_code_reconcile.py", str(tex), str(code))

    assert "frac" not in result.stdout
    assert "sqrt" not in result.stdout


def test_genuine_missing_symbol_still_reported(tmp_path):
    """The fix must not silence real mismatches — that would rubber-stamp the gate."""
    tex = tmp_path / "f.tex"
    tex.write_text(r"$D_{eff} + Pe_{crit}$", encoding="utf-8")
    code = tmp_path / "src"
    code.mkdir()
    (code / "m.py").write_text("D_eff = 1.0\n", encoding="utf-8")

    result = run_script(COMMONS / "formalism_code_reconcile.py", str(tex), str(code))

    assert "In LaTeX but not found in code" in result.stdout
    assert "Pe_crit" in result.stdout


# --- #6B style_lint.py: honest denominator --------------------------------


def test_ignored_file_excluded_from_denominator(tmp_path):
    (tmp_path / "a.md").write_text("This is innovative work.\n", encoding="utf-8")
    (tmp_path / "b.md").write_text(
        "<!-- style_lint:ignore-file -->\nAlso innovative.\n", encoding="utf-8"
    )

    result = run_script(COMMONS / "style_lint.py", str(tmp_path))

    assert "1 issue(s) across 1 linted file(s)" in result.stderr
    assert "skipped via" in result.stdout


# --- #7 latex_sanity.py: not-checked is not a failure ---------------------


def test_missing_bib_path_is_an_error(tmp_path):
    tex = tmp_path / "p.tex"
    tex.write_text("\\documentclass{article}\\begin{document}x\\end{document}\n", encoding="utf-8")

    result = run_script(
        COMMONS / "latex_sanity.py", str(tex), "--bib", str(tmp_path / "nope.bib")
    )

    assert result.returncode == 2
    assert "not found" in result.stderr


def test_absent_pdflatex_reports_skipped_not_fail(tmp_path, monkeypatch):
    tex = tmp_path / "p.tex"
    tex.write_text("\\documentclass{article}\\begin{document}x\\end{document}\n", encoding="utf-8")

    env_result = subprocess.run(
        [sys.executable, str(COMMONS / "latex_sanity.py"), str(tex), "--compile", "--strict"],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/nonexistent", "HOME": str(tmp_path)},
    )

    assert "[compile:skipped]" in env_result.stdout
    assert env_result.returncode == 0, "a missing TeX install must not fail --strict"


def load_latex_sanity():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "latex_sanity", COMMONS / "latex_sanity.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("compile_result", "expected_total"),
    [(("ok", "x", 2), 2), (("skipped", "x", 0), 0), (("fail", "x", 0), 1)],
)
def test_compile_state_scoring(compile_result, expected_total):
    """Undefined refs must reach `total`; a skipped compile must not."""
    mod = load_latex_sanity()
    empty_refs = {"undefined": [], "unused": [], "duplicates": [], "n_labels": 0, "n_refs": 0}
    empty_cites = {"orphan": [], "unused_entries": [], "n_cited": 0, "n_bib": 0, "bib_checked": False}
    _, total = mod.format_report(
        Path("p.tex"),
        empty_refs,
        empty_cites,
        {"mismatched": []},
        {"unbalanced_double_dollar": False, "unbalanced_single_dollar": False},
        [],
        compile_result,
    )
    assert total == expected_total


# --- #2 / #8 / #9 hooks ---------------------------------------------------

STATE_FILE = "project: demo\ncurrent_stage: 7\n"


def test_session_start_reads_state_file(tmp_path):
    (tmp_path / "_state.yaml").write_text(STATE_FILE, encoding="utf-8")
    (tmp_path / "artifacts").mkdir()

    out = run_hook("session_start.py", {"cwd": str(tmp_path)})

    assert "current_stage: 7" in hook_context(out)
    assert "no research-spark artifacts" not in hook_context(out)


def test_session_start_finds_nested_workspace(tmp_path):
    proj = tmp_path / "my-idea"
    proj.mkdir()
    (proj / "_state.yaml").write_text(STATE_FILE, encoding="utf-8")

    out = run_hook("session_start.py", {"cwd": str(tmp_path)})

    assert "current_stage: 7" in hook_context(out)


def test_session_start_silent_on_unrelated_repo(tmp_path):
    """Incidental docs/plan.md must not produce a stage claim."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "plan.md").write_text("roadmap\n", encoding="utf-8")
    (docs / "discussion.md").write_text("notes\n", encoding="utf-8")

    out = run_hook("session_start.py", {"cwd": str(tmp_path)})

    assert "additionalContext" not in out


def test_session_start_declines_to_guess_with_multiple_states(tmp_path):
    (tmp_path / "_state.yaml").write_text(STATE_FILE, encoding="utf-8")
    nested = tmp_path / "other-idea"
    nested.mkdir()
    (nested / "_state.yaml").write_text("current_stage: 2\n", encoding="utf-8")

    out = run_hook("session_start.py", {"cwd": str(tmp_path)})

    assert "current_stage: 7" not in hook_context(out)
    assert "2 _state.yaml files found" in hook_context(out)


def test_session_start_flags_unparseable_state(tmp_path):
    (tmp_path / "_state.yaml").write_text("project: demo\n", encoding="utf-8")

    out = run_hook("session_start.py", {"cwd": str(tmp_path)})

    assert "could not read" in hook_context(out)


def test_task_completed_reads_task_from_stdin(tmp_path):
    (tmp_path / "_state.yaml").write_text(STATE_FILE, encoding="utf-8")

    out = run_hook("task_completed.py", {"cwd": str(tmp_path), "task": "Stage 7 plan"})

    assert "Stage 7 plan" in hook_context(out)
    logged = (tmp_path / ".research-log.jsonl").read_text(encoding="utf-8")
    assert json.loads(logged)["task"] == "Stage 7 plan"


def test_task_completed_does_not_guess_between_projects(tmp_path):
    for project in ("a_old", "p"):
        (tmp_path / project).mkdir()
        (tmp_path / project / "_state.yaml").write_text(STATE_FILE, encoding="utf-8")

    out = run_hook("task_completed.py", {"cwd": str(tmp_path), "task": "finish p stage 3"})

    assert "nothing was logged" in hook_context(out)
    assert not list(tmp_path.rglob(".research-log.jsonl"))


def test_task_completed_does_not_pollute_non_research_repo(tmp_path):
    out = run_hook("task_completed.py", {"cwd": str(tmp_path), "task": "unrelated"})

    assert not (tmp_path / ".research-log.jsonl").exists()
    assert "No research-spark workspace" in hook_context(out)


# --- #4 subagent_stop registration ---------------------------------------


def test_subagent_stop_is_registered():
    hooks = json.loads((HOOKS / "hooks.json").read_text(encoding="utf-8"))
    events = hooks["hooks"]
    assert "SubagentStop" in events
    cmd = events["SubagentStop"][0]["hooks"][0]["command"]
    assert cmd.rstrip('"').endswith("subagent_stop.py")


def test_subagent_stop_flags_missing_artifact_on_disk(tmp_path):
    """Real filesystem check, not self-attestation: the stage artifact
    stages_completed claims exists must actually be present on disk.
    current_stage is deliberately left at the in-progress value (4) with no
    stage-4 artifact anywhere — that must NOT be flagged (see the sibling
    in-progress test below); only the completed stage's missing artifact
    should be."""
    proj = tmp_path / "my-idea"
    proj.mkdir()
    (proj / "_state.yaml").write_text(
        "schema: 2\ncurrent_stage: 4\nstages_completed: [3]\n", encoding="utf-8"
    )
    (proj / "artifacts").mkdir()

    out = run_hook(
        "subagent_stop.py",
        {"subagent_type": "research-spark-orchestrator", "cwd": str(tmp_path)},
    )

    assert out["decision"] == "block", "the agent only sees a block, never a systemMessage"
    assert "03_candidates.md" in hook_context(out)
    assert "not found" in hook_context(out)

    again = run_hook(
        "subagent_stop.py",
        {"subagent_type": "research-spark-orchestrator", "cwd": str(tmp_path), "stop_hook_active": True},
    )
    assert "decision" not in again, "a second stop must go through"


def test_subagent_stop_confirms_artifact_present_on_disk(tmp_path):
    proj = tmp_path / "my-idea"
    (proj / "artifacts").mkdir(parents=True)
    (proj / "_state.yaml").write_text(
        "schema: 2\ncurrent_stage: 4\nstages_completed: [1, 2, 3]\n", encoding="utf-8"
    )
    (proj / "artifacts" / "03_candidates.md").write_text("candidates\n", encoding="utf-8")

    out = run_hook(
        "subagent_stop.py",
        {"subagent_type": "research-spark-orchestrator", "cwd": str(tmp_path)},
    )

    assert "verified present" in hook_context(out)
    assert "decision" not in out


def test_subagent_stop_does_not_flag_in_progress_stage(tmp_path):
    """current_stage is the stage IN PROGRESS — its artifact legitimately
    doesn't exist yet. Only stages_completed's artifacts are checked."""
    proj = tmp_path / "my-idea"
    proj.mkdir()
    (proj / "_state.yaml").write_text(
        "schema: 2\ncurrent_stage: 4\nstages_completed: [1, 2, 3]\n", encoding="utf-8"
    )
    (proj / "artifacts").mkdir()
    for name in ("01_primitives.md", "02_map.md", "03_candidates.md"):
        (proj / "artifacts" / name).write_text("x\n", encoding="utf-8")

    out = run_hook(
        "subagent_stop.py",
        {"subagent_type": "research-spark-orchestrator", "cwd": str(tmp_path)},
    )

    assert "04_landscape.md" not in hook_context(out)
    assert "verified present" in hook_context(out)


def test_subagent_stop_checks_only_the_highest_completed_stage(tmp_path):
    """A skipped or reordered stage must not trip the check: only the
    artifact of max(stages_completed) is verified."""
    proj = tmp_path / "my-idea"
    (proj / "artifacts").mkdir(parents=True)
    (proj / "_state.yaml").write_text(
        "schema: 2\ncurrent_stage: 9\nstages_completed: [1, 2, 3, 8]\n", encoding="utf-8"
    )
    (proj / "artifacts" / "08_evidence.md").write_text("e\n", encoding="utf-8")

    out = run_hook(
        "subagent_stop.py",
        {"subagent_type": "research-spark-orchestrator", "cwd": str(tmp_path)},
    )

    assert "verified present" in hook_context(out)


def test_subagent_stop_verifies_legacy_workspace_against_old_names(tmp_path):
    """A workspace created before schema 2 (eight stages, old filenames) is
    verified against the old artifact map, not false-flagged."""
    proj = tmp_path / "old-idea"
    (proj / "artifacts").mkdir(parents=True)
    (proj / "_state.yaml").write_text(
        "current_stage: 4\nstages_completed: [1, 2, 3]\n", encoding="utf-8"
    )
    (proj / "artifacts" / "03_claim.md").write_text("claim\n", encoding="utf-8")

    out = run_hook(
        "subagent_stop.py",
        {"subagent_type": "research-spark-orchestrator", "cwd": str(tmp_path)},
    )

    assert "verified present" in hook_context(out)


def test_subagent_stop_silent_with_no_stages_completed_yet(tmp_path):
    """Fresh project, stage 1 in progress, nothing completed yet — nothing
    to verify, must stay silent rather than false-flag stage 1's artifact."""
    proj = tmp_path / "my-idea"
    proj.mkdir()
    (proj / "_state.yaml").write_text(
        "current_stage: 1\nstages_completed: []\n", encoding="utf-8"
    )

    out = run_hook(
        "subagent_stop.py",
        {"subagent_type": "research-spark-orchestrator", "cwd": str(tmp_path)},
    )

    assert out == {}


def test_subagent_stop_finds_default_workspace_layout(tmp_path):
    """research-spark-orchestrator's own documented default workspace is
    ./research-spark/<idea-slug>/ relative to cwd — that layout must be
    checked too, not just cwd/<idea-slug>/."""
    proj = tmp_path / "research-spark" / "my-idea"
    proj.mkdir(parents=True)
    (proj / "_state.yaml").write_text(
        "schema: 2\ncurrent_stage: 4\nstages_completed: [3]\n", encoding="utf-8"
    )
    (proj / "artifacts").mkdir()

    out = run_hook(
        "subagent_stop.py",
        {"subagent_type": "research-spark-orchestrator", "cwd": str(tmp_path)},
    )

    assert "03_candidates.md" in hook_context(out)
    assert "not found" in hook_context(out)


def _stop_fixture(tmp_path, state: str):
    proj = tmp_path / "my-idea"
    (proj / "artifacts").mkdir(parents=True, exist_ok=True)
    (proj / "_state.yaml").write_text(state, encoding="utf-8")
    return proj


def test_subagent_stop_accepts_plugin_scoped_agent_type(tmp_path):
    """Claude Code reports `<plugin>:<agent>`; the documented SubagentStop payload."""
    _stop_fixture(tmp_path, "schema: 2\ncurrent_stage: 9\nstages_completed: [9]\n")
    for name in ("research-suite:research-spark-orchestrator", "other-plugin:research-spark-orchestrator"):
        out = run_hook(
            "subagent_stop.py",
            {"hook_event_name": "SubagentStop", "agent_type": name, "cwd": str(tmp_path)},
        )
        assert "09_review.md" in hook_context(out)
    out = run_hook(
        "subagent_stop.py",
        {"hook_event_name": "SubagentStop", "agent_type": "research-suite:research-expert", "cwd": str(tmp_path)},
    )
    assert out == {}
    out = run_hook(
        "subagent_stop.py",
        {"agent_type": "not-research-spark-orchestrator", "cwd": str(tmp_path)},
    )
    assert out == {}


def test_subagent_stop_reads_block_sequence(tmp_path):
    _stop_fixture(tmp_path, "schema: 2\ncurrent_stage: 9\nstages_completed:\n  - 3\n  - 9\n  - 4\n")
    out = run_hook(
        "subagent_stop.py", {"agent_type": "research-spark-orchestrator", "cwd": str(tmp_path)}
    )
    assert "09_review.md" in hook_context(out)
    assert "not found" in hook_context(out)


def test_subagent_stop_flags_invalid_stages_completed(tmp_path):
    for bad in ("[3, nine]", "[0]", "[10]", "3", "[3, 9", "\n  - 2\n  - x"):
        _stop_fixture(tmp_path, f"schema: 2\ncurrent_stage: 4\nstages_completed: {bad}\n")
        out = run_hook(
            "subagent_stop.py", {"agent_type": "research-spark-orchestrator", "cwd": str(tmp_path)}
        )
        assert "stages_completed is invalid" in hook_context(out), bad


def test_subagent_stop_rejects_quoted_and_malformed_flow_lists(tmp_path):
    for bad in ('["9"]', "[3,,9]", "[,]", "[3] extra", "['9', 3]"):
        _stop_fixture(tmp_path, f"schema: 2\ncurrent_stage: 4\nstages_completed: {bad}\n")
        out = run_hook(
            "subagent_stop.py", {"agent_type": "research-spark-orchestrator", "cwd": str(tmp_path)}
        )
        assert "stages_completed is invalid" in hook_context(out), bad
    _stop_fixture(tmp_path, 'schema: 2\ncurrent_stage: 4\nstages_completed:\n  - "9"\n')
    out = run_hook("subagent_stop.py", {"agent_type": "research-spark-orchestrator", "cwd": str(tmp_path)})
    assert "stages_completed is invalid" in hook_context(out)


def test_subagent_stop_accepts_multiline_flow_with_comments_and_trailing_comma(tmp_path):
    _stop_fixture(
        tmp_path,
        "schema: 2\ncurrent_stage: 9\nstages_completed: [\n  3,  # done\n\n  # the review\n  9,\n]\n",
    )
    out = run_hook("subagent_stop.py", {"agent_type": "research-spark-orchestrator", "cwd": str(tmp_path)})
    assert "09_review.md" in hook_context(out) and "not found" in hook_context(out)


def test_subagent_stop_legacy_schema_rejects_stage_nine(tmp_path):
    _stop_fixture(tmp_path, "current_stage: 4\nstages_completed: [9]\n")
    out = run_hook(
        "subagent_stop.py", {"agent_type": "research-spark-orchestrator", "cwd": str(tmp_path)}
    )
    assert "stages_completed is invalid" in hook_context(out)


def test_subagent_stop_silent_for_other_agents():
    assert run_hook("subagent_stop.py", {"subagent_type": "code-reviewer"}) == {}


def test_subagent_stop_silent_for_scientific_review():
    """scientific-review is a skill, not an agent — it never spawns a Task
    subagent, so SubagentStop must never claim to gate it (that branch used
    to be dead code; removed rather than left unreachable)."""
    assert run_hook("subagent_stop.py", {"subagent_type": "scientific-review"}) == {}


# --- post_tool_use: scientific-review deliverable completeness ------------


def test_post_tool_use_is_registered():
    hooks = json.loads((HOOKS / "hooks.json").read_text(encoding="utf-8"))
    events = hooks["hooks"]
    assert "PostToolUse" in events
    cmd = events["PostToolUse"][0]["hooks"][0]["command"]
    assert cmd.rstrip('"').endswith("post_tool_use.py")


def test_post_tool_use_flags_incomplete_review(tmp_path):
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    review = reviews / "paper.md"
    review.write_text("# Notes\nLooks fine.\n", encoding="utf-8")

    out = run_hook("post_tool_use.py", {"cwd": str(tmp_path), "tool_input": {"file_path": str(review)}})

    assert "missing required section" in hook_context(out)
    assert "summary" in hook_context(out)
    assert "recommendation" in hook_context(out)


def test_post_tool_use_silent_for_complete_review(tmp_path):
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    review = reviews / "paper.md"
    review.write_text("# Summary\nGood.\n# Recommendation\nAccept.\n", encoding="utf-8")

    assert run_hook("post_tool_use.py", {"cwd": str(tmp_path), "tool_input": {"file_path": str(review)}}) == {}


def test_post_tool_use_silent_for_non_review_writes(tmp_path):
    other = tmp_path / "notes.md"
    other.write_text("# Summary\n# Recommendation\n", encoding="utf-8")

    assert run_hook("post_tool_use.py", {"cwd": str(tmp_path), "tool_input": {"file_path": str(other)}}) == {}


def test_post_tool_use_heading_anchored_not_incidental_prose(tmp_path):
    """'in summary, ...' as prose must NOT satisfy the Summary requirement —
    the check is anchored to markdown headings, not a bare substring scan."""
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    review = reviews / "paper.md"
    review.write_text(
        "# Notes\nIn summary, this paper has issues. My recommendation is unclear.\n",
        encoding="utf-8",
    )

    out = run_hook("post_tool_use.py", {"cwd": str(tmp_path), "tool_input": {"file_path": str(review)}})

    assert "missing required section" in hook_context(out)


def test_post_tool_use_accepts_journal_adapted_recommendation_synonym(tmp_path):
    """SKILL.md Phase 2 explicitly allows journal-specific field names for a
    named-journal review — 'Decision'/'Verdict' must count as equivalent to
    'Recommendation', not be flagged as missing."""
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    review = reviews / "paper.md"
    review.write_text("# Summary\nGood paper.\n# Decision\nAccept.\n", encoding="utf-8")

    assert run_hook("post_tool_use.py", {"cwd": str(tmp_path), "tool_input": {"file_path": str(review)}}) == {}


def test_post_tool_use_ignores_project_inside_a_reviews_folder(tmp_path):
    project = tmp_path / "reviews" / "proj"
    project.mkdir(parents=True)
    readme = project / "README.md"
    readme.write_text("# Install\n", encoding="utf-8")

    assert run_hook("post_tool_use.py", {"cwd": str(project), "tool_input": {"file_path": str(readme)}}) == {}


def test_post_tool_use_checks_a_review_when_the_workspace_is_the_reviews_folder(tmp_path):
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    (reviews / "paper.md").write_text("# Intro\n", encoding="utf-8")

    out = run_hook("post_tool_use.py", {"cwd": str(reviews), "tool_input": {"file_path": "paper.md"}})
    assert "recommendation" in hook_context(out)


@pytest.mark.parametrize(
    ("headings", "complete"), [(["Summary", "Recommendation"], True), (["Major Issues"], False)]
)
def test_post_tool_use_reads_docx_headings(tmp_path, headings, complete):
    """Word headings carry no `#`, so a complete .docx used to be reported as incomplete."""
    docx = pytest.importorskip("docx")
    (tmp_path / "reviews").mkdir()
    review = tmp_path / "reviews" / "paper.docx"
    document = docx.Document()
    for heading in headings:
        document.add_heading(heading, 1)
        document.add_paragraph("In summary, my recommendation follows.")
    document.save(str(review))

    out = run_hook("post_tool_use.py", {"cwd": str(tmp_path), "tool_input": {"file_path": str(review)}})

    assert (out == {}) is complete


def test_post_tool_use_malformed_docx_reports_parse_failure(tmp_path):
    """A corrupt/unparsable .docx must surface a warning, not silently no-op
    as if the review were complete — the exact failure mode this PR exists
    to close. Skips if python-docx isn't installed (nothing to parse with)."""
    pytest.importorskip("docx")
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    bad = reviews / "paper.docx"
    bad.write_bytes(b"not a real docx file")

    out = run_hook("post_tool_use.py", {"cwd": str(tmp_path), "tool_input": {"file_path": str(bad)}})

    assert "could not be parsed" in hook_context(out)


def test_post_tool_use_bash_fallback_finds_recent_docx(tmp_path):
    """python-docx/pandoc writes a .docx via Bash, not the Write tool — the
    hook must still catch it via the reviews/ mtime-based fallback scan."""
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    (reviews / "paper.docx").write_bytes(b"not a real docx file")

    out = run_hook(
        "post_tool_use.py",
        {"tool_name": "Bash", "tool_input": {"command": "echo done"}, "cwd": str(tmp_path)},
    )

    assert hook_context(out)


def test_post_tool_use_bash_fallback_ignores_old_docx(tmp_path):
    """A .docx untouched for a while must not be re-flagged on every
    unrelated Bash call — only recently-modified files count."""
    import os
    import time

    reviews = tmp_path / "reviews"
    reviews.mkdir()
    old = reviews / "paper.docx"
    old.write_bytes(b"not a real docx file")
    old_time = time.time() - 999
    os.utime(old, (old_time, old_time))

    out = run_hook(
        "post_tool_use.py",
        {"tool_name": "Bash", "tool_input": {"command": "echo done"}, "cwd": str(tmp_path)},
    )

    assert out == {}


def test_subagent_stop_writes_no_debug_log():
    source = (HOOKS / "subagent_stop.py").read_text(encoding="utf-8")
    assert "jsonl" not in source
    assert "expanduser" not in source


def test_python_prototype_skeleton_self_test_runs():
    pytest.importorskip("jax")
    skeleton = SUITE / "skills" / "numerical-prototype" / "templates" / "prototype_skeleton.py"
    result = subprocess.run([sys.executable, str(skeleton)], capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr


def test_julia_prototype_skeleton_self_test_runs():
    """skill_validator.py never executes template files (it only scores skill
    *triggering* against the corpus), so nothing else in the repo would catch
    a future edit that breaks this scaffold at runtime. This asserts on the
    parsed observable value rather than just stdout substrings: a wrong-but-
    finite result (e.g. a sign error turning mean-square displacement
    negative) would print successfully and exit 0, so a substring-only check
    would miss it even though the physics is wrong."""
    julia = shutil.which("julia")
    if julia is None:
        pytest.skip("julia not installed")

    skeleton = (
        SUITE / "skills" / "numerical-prototype" / "templates" / "prototype_skeleton.jl"
    )
    result = subprocess.run(
        [julia, str(skeleton)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr

    match = re.search(r"final value: (-?[\d.]+)", result.stdout)
    assert match, f"could not find the observable's final value in stdout:\n{result.stdout}"
    final_value = float(match.group(1))
    assert final_value >= 0, (
        f"mean-square displacement must be non-negative, got {final_value}"
    )


# --- research-spark is the only registered entry for the pipeline ---

SPARK_STAGE_SKILLS = [
    "spark-articulator",
    "landscape-scanner",
    "falsifiable-claim",
    "experiment-designer",
    "premortem-critique",
    "theory-scaffold",
    "numerical-prototype",
]


def _frontmatter(path: Path) -> str:
    return path.read_text(encoding="utf-8").split("---")[1]


def test_only_six_research_skills_are_registered():
    skills = json.loads((SUITE / ".claude-plugin" / "plugin.json").read_text())["skills"]
    assert skills == [
        "./skills/research-hub",
        "./skills/research-spark",
        "./skills/scientific-review",
        "./skills/daily-research-journal",
        "./skills/lit-review",
        "./skills/research-proposal",
    ]


@pytest.mark.parametrize("name", SPARK_STAGE_SKILLS)
def test_spark_stage_skill_is_a_hidden_sub_skill(name: str):
    skill = SUITE / "skills" / name / "SKILL.md"
    assert re.search(r"(?m)^disable-model-invocation: true$", _frontmatter(skill))
    hub = (SUITE / "skills" / "research-spark" / "SKILL.md").read_text(encoding="utf-8")
    assert f"../{name}/SKILL.md" in hub, f"research-spark must link {name} so it stays reachable"


def test_spark_hub_routes_every_stage_and_track_from_a_request():
    hub = (SUITE / "skills" / "research-spark" / "SKILL.md").read_text(encoding="utf-8")
    section = hub.split("## Jumping in from a request", 1)[1].split("\n## ", 1)[0]
    for stage in range(1, 10):
        assert re.search(rf"\| Stage {stage}\b", section), f"no request row routes to Stage {stage}"
    for target in ("assemble", "theory track", "prototype track", "resume"):
        assert target in section, f"no request row routes to {target}"


def test_spark_jump_rules_cover_the_cases_real_prompts_exposed():
    hub = (SUITE / "skills" / "research-spark" / "SKILL.md").read_text(encoding="utf-8")
    rules = hub.split("**Jump rules.**", 1)[1].split("\n## ", 1)[0]
    for needle in (
        "run its checker",  # a finished stage whose artifact fails counts as missing
        "Needed: yes",  # theory track entry condition
        "T2_formalism.tex",  # prototype track entry condition
        "`overrides`",  # skipped stages are logged, not completed
        "scientific-review",  # someone else's manuscript is not a pipeline request
        "reopens that stage",  # one-line notice before re-entry
    ):
        assert needle in rules, f"jump rules lost: {needle}"


def test_a_write_to_another_file_does_not_repeat_the_review_warning(tmp_path):
    (tmp_path / "reviews").mkdir()
    (tmp_path / "reviews" / "r.docx").write_bytes(b"not a real docx")
    bash = run_hook("post_tool_use.py", {"tool_input": {"command": "python make_review.py"}, "cwd": str(tmp_path)})
    write = run_hook("post_tool_use.py", {"tool_input": {"file_path": "notes.md"}, "cwd": str(tmp_path)})
    assert hook_context(bash) and not hook_context(write)
