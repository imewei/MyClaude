"""Execute dev-suite hooks against representative payloads.

dev-suite is the largest suite (49 sub-skills) but had no hook-payload test
file — unlike agent-core and science-suite — which is plausibly why
session_end.py's raw `json.load(sys.stdin)` (bypassing the shared
`_hook_io.read_payload()` stdin-first pattern every other hook here uses)
survived the original architecture-audit fix pass. These tests pipe
realistic JSON into each hook and assert it resolves real payload fields,
survives malformed/absent stdin, and — for context-injecting hooks — emits
the nested `hookSpecificOutput.additionalContext` shape Claude Code actually
reads, not just the hook's own top-level convention.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import ClassVar

import pytest

HOOKS_DIR = Path(__file__).parent.parent.parent / "plugins" / "dev-suite" / "hooks"

ALL_HOOKS = [
    "session_start.py",
    "user_prompt_submit.py",
    "post_tool_use.py",
    "task_completed.py",
    "session_end.py",
    "stop.py",
]

# (script, stdin payload, substring the output must contain)
PAYLOAD_CASES = [
    (
        "post_tool_use.py",
        {
            "hook_event_name": "PostToolUse",
            "tool_name": "Edit",
            "tool_input": {"file_path": "/repo/module.py"},
        },
        "/repo/module.py",
    ),
]


def run_hook(script, payload=None, cwd=None, stdin_devnull=False):
    """Run a hook and return its parsed JSON stdout."""
    env = {k: v for k, v in os.environ.items() if k not in ("TOOL_INPUT", "AGENT_NAME")}
    if cwd is not None:
        env["PWD"] = str(cwd)
    result = subprocess.run(
        [sys.executable, str(HOOKS_DIR / script)],
        input=None if stdin_devnull else json.dumps(payload or {}),
        stdin=subprocess.DEVNULL if stdin_devnull else None,
        capture_output=True,
        text=True,
        timeout=15,
        cwd=cwd or HOOKS_DIR,
        env=env,
        check=False,
    )
    assert result.returncode == 0, f"{script} exited {result.returncode}: {result.stderr}"
    return json.loads(result.stdout)


def hook_context(out: dict) -> str:
    """Pull additionalContext from the shape Claude Code actually consumes."""
    return out.get("hookSpecificOutput", {}).get("additionalContext") or out.get("systemMessage", "")


@pytest.mark.parametrize("script,payload,expected", PAYLOAD_CASES, ids=[c[0] for c in PAYLOAD_CASES])
def test_hook_resolves_payload_fields(script, payload, expected):
    """A hook given a real payload must reflect it, not fall back to a placeholder."""
    output = run_hook(script, payload)
    text = json.dumps(output)
    assert "status" not in output, output
    assert expected in text, f"{script} did not resolve payload field: {text}"
    # A top-level "additionalContext" key is silently ignored by Claude Code —
    # only hookSpecificOutput.additionalContext actually reaches the model.
    if "additionalContext" in output:
        nested = output.get("hookSpecificOutput", {})
        assert nested.get("additionalContext") == output["additionalContext"], (
            f"{script} emits additionalContext but not the nested shape Claude "
            f"Code actually reads: {text}"
        )
        assert nested.get("hookEventName"), f"{script} nested output missing hookEventName: {text}"


@pytest.mark.parametrize("script", ALL_HOOKS)
def test_hook_survives_absent_stdin(script, tmp_path):
    """No stdin must not hang or crash — the timeout in run_hook is the assertion."""
    output = run_hook(script, stdin_devnull=True, cwd=tmp_path)
    if script == "user_prompt_submit.py":
        assert output == {}
    else:
        assert "status" not in output, output


@pytest.mark.parametrize("script", ALL_HOOKS)
def test_hook_survives_malformed_stdin(script, tmp_path):
    """Malformed JSON on stdin must degrade to defaults, not crash."""
    env = dict(os.environ)
    env["PWD"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, str(HOOKS_DIR / script)],
        input="{not valid json",
        capture_output=True,
        text=True,
        timeout=15,
        cwd=tmp_path,
        env=env,
        check=False,
    )
    assert result.returncode == 0, f"{script} crashed on malformed stdin: {result.stderr}"
    output = json.loads(result.stdout)
    if script == "user_prompt_submit.py":
        assert output == {}
    else:
        assert "status" not in output, output


def test_user_prompt_submit_emits_routing_hint_for_matching_prompt(tmp_path, monkeypatch):
    """A skill-comply run (an external plugin, not in this repo) found models skip hub routing.
    The hook now hints only when the prompt matches a hub's domain (it used to inject a ~120-token
    standing reminder on every prompt)."""
    monkeypatch.setenv("MYCLAUDE_HINT_DIR", str(tmp_path))
    output = run_hook(
        "user_prompt_submit.py",
        {"hook_event_name": "UserPromptSubmit", "session_id": "t1", "prompt": "set up github actions with prometheus alerts"},
    )
    assert set(output) == {"hookSpecificOutput"}
    assert output["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit", (
        f"wrong hookEventName, a typo here would silently disable delivery: {output}"
    )
    context = hook_context(output)
    assert "dev-suite:ci-cd-pipelines" in context
    assert "dev-suite:observability-and-sre" in context
    assert "dev-hub" in context


class TestUserPromptSubmitIsConditional:
    """The hint costs tokens, so it must stay silent on unrelated prompts and not repeat."""

    PAYLOAD: ClassVar[dict[str, str]] = {"hook_event_name": "UserPromptSubmit", "session_id": "t2"}

    @pytest.fixture(autouse=True)
    def _isolated_state(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MYCLAUDE_HINT_DIR", str(tmp_path))

    @pytest.mark.parametrize("prompt", ["what's 2+2", "thanks", "/commit", ""])
    def test_silent_on_unrelated_or_command_prompts(self, prompt):
        output = run_hook("user_prompt_submit.py", {**self.PAYLOAD, "prompt": prompt})
        assert output == {}

    def test_silent_without_a_prompt_field(self):
        assert run_hook("user_prompt_submit.py", self.PAYLOAD) == {}

    def test_same_hub_is_not_repeated_until_the_interval_passes(self):
        prompt = "add a redis caching layer to the database"
        first = run_hook("user_prompt_submit.py", {**self.PAYLOAD, "prompt": prompt})
        assert "dev-suite:data-and-security" in hook_context(first)
        assert hook_context(run_hook("user_prompt_submit.py", {**self.PAYLOAD, "prompt": prompt})) == ""
        for _ in range(11):  # 12 prompts after the first hint, the hub is due again
            run_hook("user_prompt_submit.py", {**self.PAYLOAD, "prompt": "thanks"})
        assert "dev-suite:data-and-security" in hook_context(
            run_hook("user_prompt_submit.py", {**self.PAYLOAD, "prompt": prompt})
        )

    def test_hint_is_short(self):
        out = run_hook("user_prompt_submit.py", {**self.PAYLOAD, "prompt": "write pytest tests for the api"})
        assert 0 < len(hook_context(out)) < 300


def test_session_end_resolves_real_reason_not_matcher_input_only(tmp_path):
    """Regression guard: session_end.py used to bypass _hook_io and read only
    the matcher_input fallback key, so every progress file recorded Reason:
    unknown regardless of what the SessionEnd payload actually said."""
    output = run_hook("session_end.py", {"reason": "clear"}, cwd=tmp_path)
    assert "status" not in output
    assert "clear" in output.get("systemMessage", ""), f"reason not resolved: {output}"

    progress = tmp_path / ".claude" / "progress" / "dev-suite.md"
    assert progress.exists(), "progress file not written"
    text = progress.read_text()
    assert "Reason: clear" in text, f"reason not persisted correctly: {text}"
    assert "Reason: unknown" not in text


def test_session_roundtrip_is_namespaced(tmp_path):
    """session_end writes a namespaced file that session_start reads back."""
    subprocess.run(["git", "init", "-q", "."], cwd=tmp_path, check=True)

    end = run_hook("session_end.py", {"reason": "clear"}, cwd=tmp_path)
    assert "status" not in end

    progress = tmp_path / ".claude" / "progress" / "dev-suite.md"
    assert progress.exists(), "progress file not written to the namespaced path"
    status = subprocess.run(["git", "status", "--porcelain"], cwd=tmp_path, check=True, capture_output=True, text=True)
    assert status.stdout == "", "the progress file must not make a clean repository look dirty"

    start = run_hook("session_start.py", cwd=tmp_path)
    context = hook_context(start)
    assert "## Session ended: " in context, "timestamp did not survive round trip"


def test_session_end_keeps_an_existing_gitignore(tmp_path):
    ignore = tmp_path / ".claude" / "progress" / ".gitignore"
    ignore.parent.mkdir(parents=True)
    ignore.write_text("local.md\n")
    run_hook("session_end.py", {"reason": "clear"}, cwd=tmp_path)
    assert (ignore.parent / "dev-suite.md").exists()
    assert ignore.read_text() == "local.md\n"


def test_session_start_reads_payload_cwd_not_just_pwd(tmp_path):
    """Regression guard: session_start.py used to read only the PWD env var,
    ignoring the payload's own cwd field — breaking for an agent
    dispatched with isolation: worktree."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\n")

    # PWD points somewhere else entirely; only the payload cwd is correct.
    env = dict(os.environ)
    env["PWD"] = "/nonexistent/wrong/directory"
    result = subprocess.run(
        [sys.executable, str(HOOKS_DIR / "session_start.py")],
        input=json.dumps({"hook_event_name": "SessionStart", "cwd": str(tmp_path)}),
        capture_output=True,
        text=True,
        timeout=15,
        cwd=str(tmp_path),
        env=env,
        check=False,
    )
    assert result.returncode == 0
    output = json.loads(result.stdout)
    context = hook_context(output)
    assert "python" in context.lower(), f"did not detect stack from payload cwd: {context}"


# --- HEAD staleness (session_end.py -> session_start.py) ------------------


def git_init_repo(cwd) -> None:
    """git init with a repo-local (not --global) identity — CI runners have
    no git user.name/user.email configured, which real commits require."""
    subprocess.run(["git", "init", "-q", "."], cwd=cwd, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=cwd, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=cwd, check=True)


def test_stale_head_marker_appears_after_new_commit(tmp_path):
    git_init_repo(tmp_path)
    subprocess.run(
        ["git", "commit", "--allow-empty", "-q", "-m", "a"], cwd=tmp_path, check=True
    )

    end = run_hook("session_end.py", {"reason": "clear"}, cwd=tmp_path)
    assert "status" not in end

    subprocess.run(
        ["git", "commit", "--allow-empty", "-q", "-m", "b"], cwd=tmp_path, check=True
    )

    start = run_hook("session_start.py", cwd=tmp_path)
    assert "STALE" in hook_context(start)


def test_head_unchanged_no_stale_marker(tmp_path):
    git_init_repo(tmp_path)
    subprocess.run(
        ["git", "commit", "--allow-empty", "-q", "-m", "a"], cwd=tmp_path, check=True
    )

    end = run_hook("session_end.py", {"reason": "clear"}, cwd=tmp_path)
    assert "status" not in end

    start = run_hook("session_start.py", cwd=tmp_path)
    assert "STALE" not in hook_context(start)


def test_head_check_fails_open_when_not_a_git_repo(tmp_path):
    """Deliberate design choice, pinned down: if HEAD can't be verified (no
    git repo here), show the recorded progress unmodified rather than
    guessing staleness — see the comment in session_start.py."""
    from datetime import UTC, datetime

    progress_dir = tmp_path / ".claude" / "progress"
    progress_dir.mkdir(parents=True)
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    (progress_dir / "dev-suite.md").write_text(
        f"## Session ended: {ts} UTC\nReason: clear\nHEAD: abc1234\n\n### Recent commits\nx\n"
    )
    # tmp_path is NOT a git repository at this point.

    start = run_hook("session_start.py", cwd=tmp_path)
    assert "STALE" not in hook_context(start)
    assert "HEAD: abc1234" in hook_context(start)


def test_progress_file_without_head_line_degrades_gracefully(tmp_path):
    """Backward compatibility: progress files written before this HEAD-check
    feature existed have no HEAD: line — must not crash or false-flag."""
    from datetime import UTC, datetime

    progress_dir = tmp_path / ".claude" / "progress"
    progress_dir.mkdir(parents=True)
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    (progress_dir / "dev-suite.md").write_text(
        f"## Session ended: {ts} UTC\nReason: clear\n\n### Recent commits\nx\n"
    )

    start = run_hook("session_start.py", cwd=tmp_path)
    assert "status" not in start
    assert "STALE" not in hook_context(start)
    assert "Reason: clear" in hook_context(start)


def _flow_state(root, slug, **state):
    d = root / slug
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps(state), encoding="utf-8")
    return d / "state.json"


def _run_stop(tmp_path, payload, monkeypatch, flow_root=True):
    """Run stop.py from a temp cwd (not this checkout) and with no herdr config file of the developer's."""
    monkeypatch.delenv("HERDR_FLOW_ROOT", raising=False)
    monkeypatch.setenv("HERDR_FLOW_CONFIG", str(tmp_path / "no-such-config"))
    if flow_root:
        monkeypatch.setenv("HERDR_FLOW_ROOT", str(tmp_path))
    return run_hook("stop.py", {"cwd": str(tmp_path), **payload})


def _act(**state):
    return {"scope": "plan", "rounds": {"plan": 1}, "next": {"kind": "ACT"}, **state}


def test_stop_blocks_once_while_the_stored_next_move_is_act(tmp_path, monkeypatch):
    """The lead owes a move: the first stop is blocked and points at `herdr-flow.sh next`."""
    _flow_state(tmp_path, "feat", **_act(open=True))
    out = _run_stop(tmp_path, {"hook_event_name": "Stop"}, monkeypatch)
    assert out["decision"] == "block" and "feat" in out["reason"]
    assert "herdr-flow.sh next" in out["reason"]


def test_stop_allows_the_second_stop_and_the_terminal_states(tmp_path, monkeypatch):
    _flow_state(tmp_path, "a", **_act())
    assert _run_stop(tmp_path, {"stop_hook_active": True}, monkeypatch) == {}
    other = tmp_path / "sub"
    other.mkdir()
    _flow_state(other, "clean", **_act(next={"kind": "STOP-USER"}))
    _flow_state(other, "cap", **_act(next={"kind": "STOP-USER"}, rounds={"plan": 20}))
    assert _run_stop(other, {}, monkeypatch) == {}


def test_stop_ignores_an_abandoned_run(tmp_path, monkeypatch):
    path = _flow_state(tmp_path, "old", **_act())
    old = time.time() - 7 * 3600
    os.utime(path, (old, old))
    assert _run_stop(tmp_path, {}, monkeypatch) == {}


def test_stop_follows_the_stored_next_move(tmp_path, monkeypatch):
    """ACT blocks; WAIT (a background wait in flight) and STOP-USER do not; an unknown kind does not."""
    for kind, expected in (("ACT", True), ("WAIT", False), ("STOP-USER", False), ("ACTION", False)):
        root = tmp_path / kind
        root.mkdir()
        _flow_state(root, "s", **_act(open=True, next={"kind": kind}))
        out = _run_stop(root, {}, monkeypatch)
        assert (out.get("decision") == "block") is expected, (kind, out)


def test_stop_blocks_a_wait_only_once_its_background_wait_has_ended(tmp_path, monkeypatch):
    """A fresh WAIT is the lead yielding to a running wait. After 20 minutes the wait (15 at most) has ended
    and nobody collected, so the stored WAIT is a stall: it blocks like an ACT. `collect` rewrites the file."""
    path = _flow_state(tmp_path, "s", **_act(next={"kind": "WAIT"}))
    assert _run_stop(tmp_path, {}, monkeypatch) == {}
    for minutes, expected in ((19, False), (21, True)):
        old = time.time() - minutes * 60
        os.utime(path, (old, old))
        out = _run_stop(tmp_path, {}, monkeypatch)
        assert (out.get("decision") == "block") is expected, (minutes, out)
    assert "WAIT whose background wait has ended" in out["reason"]
    os.utime(path, (time.time() - 7 * 3600,) * 2)  # abandoned, not stalled
    assert _run_stop(tmp_path, {}, monkeypatch) == {}


def test_stop_treats_a_stale_review_wait_like_a_stale_flow_wait(tmp_path, monkeypatch):
    review = tmp_path / "review-state.md"
    review.write_text("next: WAIT for codex\n", encoding="utf-8")
    assert _run_stop(tmp_path, {}, monkeypatch) == {}
    old = time.time() - 25 * 60
    os.utime(review, (old, old))
    assert _run_stop(tmp_path, {}, monkeypatch)["decision"] == "block"
    review.write_text("next: STOP-USER report\n", encoding="utf-8")
    os.utime(review, (old, old))
    assert _run_stop(tmp_path, {}, monkeypatch) == {}


def test_stop_never_blocks_a_run_with_no_stored_next_move(tmp_path, monkeypatch):
    """State from before herdr-flow.sh stored `next` has nothing for the hook to act on."""
    _flow_state(tmp_path, "legacy", open=True, scope="plan", rounds={"plan": 1}, rulings=[])
    assert _run_stop(tmp_path, {}, monkeypatch) == {}


def test_stop_blocks_a_review_run_that_owes_a_move(tmp_path, monkeypatch):
    review = tmp_path / "review-state.md"
    review.write_text("round: 2\nnext: ACT rule on the findings\n", encoding="utf-8")
    assert _run_stop(tmp_path, {}, monkeypatch)["decision"] == "block"
    for text in ("next: WAIT for codex", "next: STOP-USER report", "next: ACTION is not a kind"):
        review.write_text(f"round: 2\n{text}\n", encoding="utf-8")
        assert _run_stop(tmp_path, {}, monkeypatch) == {}, text
    review.write_bytes(b"next: ACT \xff\xfe\n")  # not UTF-8: no block, no crash
    assert _run_stop(tmp_path, {}, monkeypatch) == {}


def test_stop_reads_the_flow_root_from_the_config_file(tmp_path, monkeypatch):
    """herdr-flow.sh takes HERDR_FLOW_ROOT from its config file; the hook must look in the same place."""
    flow = tmp_path / "elsewhere"
    flow.mkdir()
    _flow_state(flow, "s", **_act())
    cfg = tmp_path / "env"
    cfg.write_text(f"# comment\nexport HERDR_FLOW_ROOT='{flow}'\n", encoding="utf-8")
    monkeypatch.delenv("HERDR_FLOW_ROOT", raising=False)
    monkeypatch.setenv("HERDR_FLOW_CONFIG", str(cfg))
    assert run_hook("stop.py", {"cwd": str(tmp_path)})["decision"] == "block"
    # the environment wins over the config file, as in the script
    other = tmp_path / "empty"
    other.mkdir()
    monkeypatch.setenv("HERDR_FLOW_ROOT", str(other))
    assert run_hook("stop.py", {"cwd": str(tmp_path)}) == {}


def _git_repo(path):
    path.mkdir()
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    return path


def test_stop_finds_the_repo_flow_root_and_the_review_state_inside_dot_git(tmp_path, monkeypatch):
    """The production locations: <repo>/.claude/flow/<slug>/state.json and <repo>/.git/herdr-review-state.md,
    also from a subdirectory of the repo."""
    repo = _git_repo(tmp_path / "repo")
    sub = repo / "pkg"
    sub.mkdir()
    assert _run_stop(tmp_path, {"cwd": str(sub)}, monkeypatch, flow_root=False) == {}
    _flow_state(repo / ".claude" / "flow", "feat", **_act())
    out = _run_stop(tmp_path, {"cwd": str(sub)}, monkeypatch, flow_root=False)
    assert out["decision"] == "block" and "feat" in out["reason"]
    (repo / ".claude" / "flow" / "feat" / "state.json").unlink()
    (repo / ".git" / "herdr-review-state.md").write_text("next: ACT rule\n", encoding="utf-8")
    out = _run_stop(tmp_path, {"cwd": str(sub)}, monkeypatch, flow_root=False)
    assert out["decision"] == "block" and "review" in out["reason"]


def test_stop_ignores_a_run_led_by_another_session(tmp_path, monkeypatch):
    """Sessions in one repository share the state files; only the lead's own stop may be blocked."""
    monkeypatch.delenv("HERDR_PANE_ID", raising=False)
    monkeypatch.setenv("HC_TERMINAL_ID", "t1")
    review = tmp_path / "review-state.md"
    for owner, blocks in (("t1", True), ("t2", False)):
        review.write_text(f"owner: {owner}\nnext: ACT rule\n", encoding="utf-8")
        assert ("decision" in _run_stop(tmp_path, {}, monkeypatch)) is blocks
    review.write_text("next: ACT rule\n", encoding="utf-8")  # written before owners were stored
    assert "decision" in _run_stop(tmp_path, {}, monkeypatch)
    review.unlink()
    for state, blocks in (({"owner": "t1"}, True), ({"owner": "t2"}, False), ({"owner": ""}, True), ({}, True)):
        path = _flow_state(tmp_path, "run", **_act(**state))
        assert ("decision" in _run_stop(tmp_path, {}, monkeypatch)) is blocks, state
        path.unlink()
        path.parent.rmdir()


@pytest.mark.parametrize(
    "prompt",
    [
        "Fit the rest of the relaxation data",
        "The aging results are overwhelming, summarize them",
        "How does stress redistribute after a bond breaks?",
        "Set the incident beam energy to 12 keV",
        "Express the modulus in terms of bond lifetime",
        "Which neural network architecture suits this?",
        "Follow the unstable branch past the fold",
        "Run a t-test on these samples",
        "edit this tree node",
        "Report validation metrics for the regression model",
        "My data reduction pipeline drops frames",
        "Is the JAX backend using the GPU?",
        "coverage of the 95% credible interval",
        "the tracer diffusion coefficient",
        "exp99 run shows drift",
    ],
)
def test_the_routing_hint_stays_quiet_on_science_prompts(prompt, tmp_path, monkeypatch):
    monkeypatch.setenv("MYCLAUDE_HINT_DIR", str(tmp_path))
    assert run_hook("user_prompt_submit.py", {"prompt": prompt, "session_id": "s"}) == {}


@pytest.mark.parametrize(
    ("prompt", "hub"),
    [
        ("my gradients become NaN under jax.jit", "dev-workflows"),
        ("ConcretizationTypeError when I jit this function", "dev-workflows"),
        ("Review this pull request", "testing-and-quality"),
        ("Write unit tests for this function", "testing-and-quality"),
        ("Our CI run fails with ERESOLVE", "ci-cd-pipelines"),
        ("Write a Dockerfile for this service", "architecture-and-infra"),
        ("Design a REST API for orders", "backend-patterns"),
        ("Add a Redis cache", "data-and-security"),
        ("Define an SLO and alerts", "observability-and-sre"),
        ("Our CI pipeline is broken", "ci-cd-pipelines"),
        ("Add integration tests", "testing-and-quality"),
        ("Run all tests", "testing-and-quality"),
        ("The tests are failing", "testing-and-quality"),
        ("Design the schema for the orders table", "data-and-security"),
        ("Set up an alert for high error rate", "observability-and-sre"),
        ("Merge this branch into main", "dev-workflows"),
        ("Why does my container exit with code 137", "architecture-and-infra"),
    ],
)
def test_the_routing_hint_names_the_owning_hub(prompt, hub, tmp_path, monkeypatch):
    monkeypatch.setenv("MYCLAUDE_HINT_DIR", str(tmp_path))
    assert f"dev-suite:{hub}" in hook_context(run_hook("user_prompt_submit.py", {"prompt": prompt, "session_id": "s"}))


@pytest.mark.parametrize("planted", ["progress/dev-suite.md", "progress/.gitignore", "progress", ""])
def test_session_end_does_not_write_through_a_symlink(tmp_path, planted):
    """A cloned repository can ship .claude/progress as links to the user's own files."""
    outside, repo = tmp_path / "outside", tmp_path / "repo"
    (outside / "progress").mkdir(parents=True)
    victims = [outside / "progress" / "dev-suite.md", outside / "progress" / ".gitignore"]
    for victim in victims:
        victim.write_text("mine")
    link = repo / ".claude" / planted
    link.parent.mkdir(parents=True)
    link.symlink_to(outside / planted)
    output = run_hook("session_end.py", {"reason": "clear"}, cwd=repo)
    assert [v.read_text() for v in victims] == ["mine", "mine"]
    assert "NOT saved" in output["systemMessage"]
