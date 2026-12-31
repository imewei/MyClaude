"""Safety-gate tests for the dev-suite iterative error resolution engine.

Focused on the negative space: the mutations that must NOT happen.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ENGINE_PATH = (
    Path(__file__).resolve().parents[2]
    / "plugins"
    / "dev-suite"
    / "skills"
    / "fix-commit-errors"
    / "engine.py"
)


def _load_engine() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ier_engine", ENGINE_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["ier_engine"] = module
    spec.loader.exec_module(module)
    return module


engine = _load_engine()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty repo-shaped cwd so the engine's relative paths stay sandboxed."""
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def no_subprocess(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Record every subprocess invocation instead of running it."""
    calls: list[list[str]] = []

    def record(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        calls.append(cmd)
        raise AssertionError(f"unexpected subprocess call: {cmd}")

    monkeypatch.setattr(engine.subprocess, "run", record)
    return calls


def make_engine(**kwargs: Any) -> Any:
    return engine.IterativeFixEngine(repo="o/r", workflow="ci.yml", **kwargs)


def analysis(error_type: str, **kwargs: Any) -> Any:
    defaults: dict[str, Any] = {
        "category": "test",
        "error_type": error_type,
        "pattern": "x",
        "confidence": 0.9,
        "suggested_fix": "fix",
        "priority": 1,
        "context": "",
    }
    defaults.update(kwargs)
    return engine.ErrorAnalysis(**defaults)


class TestSuppressionGate:
    """C1: snapshot regeneration must never auto-report success."""

    def test_snapshot_fix_refuses_without_optin(
        self, repo: Path, no_subprocess: list[list[str]]
    ) -> None:
        eng = make_engine()
        result = eng.fix_snapshot_errors()
        assert result is engine.FixResult.NO_FIX_AVAILABLE
        assert no_subprocess == [], "must not shell out when suppression is disabled"
        assert eng.suppression_applied is False

    def test_snapshot_fix_never_returns_success_even_with_optin(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine.subprocess, "run", lambda *a, **k: None)
        eng = make_engine(allow_suppression=True)
        result = eng.fix_snapshot_errors()
        assert result is not engine.FixResult.SUCCESS
        assert eng.suppression_applied is True

    def test_suppression_type_is_planned_as_manual(self, repo: Path) -> None:
        actionable, skipped = make_engine().plan_fixes([analysis("test_failure")])
        assert actionable == []
        assert "--allow-suppression" in skipped[0][1]


class TestConfidenceGate:
    """H1: the documented threshold is actually enforced for non-low-risk types.

    npm_eresolve was reclassified into LOW_RISK_TYPES (see TestRiskTierBypass)
    because a fresh knowledge base's confidence formula could never earn it
    AUTO_APPLY_CONFIDENCE — this class now covers a type NOT in that set, so
    it still exercises the confidence gate itself.
    """

    def test_low_confidence_is_not_dispatched(self, repo: Path) -> None:
        low = analysis("ts_error", confidence=0.3)
        actionable, skipped = make_engine().plan_fixes([low])
        assert actionable == []
        assert "below the" in skipped[0][1]

    def test_high_confidence_passes(self, repo: Path) -> None:
        high = analysis("ts_error", confidence=0.95)
        actionable, skipped = make_engine().plan_fixes([high])
        assert actionable == [high]
        assert skipped == []


class TestRiskTierBypass:
    """H1b: LOW_RISK_TYPES auto-apply on their own safety net, not confidence.

    Regression guard for the original confidence-gate deadlock: a fresh
    knowledge base's calculate_confidence formula caps at ~0.6 for most
    types, permanently below AUTO_APPLY_CONFIDENCE (0.7), which made
    fix_eslint_errors/fix_oom_error/fix_timeout_error unreachable regardless
    of how safe their actual implementation is. Confidence still orders
    within the actionable set (prioritize_fixes); it no longer gates
    eligibility for these five types.
    """

    @pytest.mark.parametrize(
        "error_type", ["npm_eresolve", "python_import", "eslint_error", "oom", "timeout"]
    )
    def test_low_risk_type_dispatches_regardless_of_low_confidence(
        self, repo: Path, error_type: str
    ) -> None:
        low = analysis(error_type, confidence=0.0)
        actionable, skipped = make_engine().plan_fixes([low])
        assert actionable == [low], f"{error_type} should bypass the confidence gate"
        assert skipped == []

    def test_allow_suppression_is_reachable_regardless_of_confidence(
        self, repo: Path
    ) -> None:
        """Regression guard: --allow-suppression used to be dead code — a
        test_failure error still needed confidence >= 0.7 to reach
        actionable, which it structurally could never earn (test_failure
        gets no clarity_bonus). The explicit opt-in must itself be the gate."""
        err = analysis("test_failure", confidence=0.0)
        actionable, skipped = make_engine(allow_suppression=True).plan_fixes([err])
        assert actionable == [err]
        assert skipped == []


class TestDependencySafety:
    """H3: no automated dependency removal, no unmapped installs."""

    def test_npm_404_never_uninstalls(
        self, repo: Path, no_subprocess: list[list[str]]
    ) -> None:
        err = analysis("npm_404", context="npm ERR! 404 'left-pad'")
        result = make_engine().fix_npm_404(err)
        assert result is engine.FixResult.NO_FIX_AVAILABLE
        assert no_subprocess == []

    def test_npm_404_is_planned_as_manual(self, repo: Path) -> None:
        actionable, skipped = make_engine().plan_fixes([analysis("npm_404")])
        assert actionable == []
        assert "manual confirmation" in skipped[0][1]

    def test_unmapped_module_is_not_installed(
        self, repo: Path, no_subprocess: list[list[str]]
    ) -> None:
        err = analysis(
            "python_import", context="ModuleNotFoundError: No module named 'reqeusts'"
        )
        result = make_engine().fix_python_import(err)
        assert result is engine.FixResult.NO_FIX_AVAILABLE
        assert no_subprocess == []
        assert not (repo / "requirements.txt").exists()

    def test_mapped_module_installs_the_mapped_name(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[list[str]] = []
        monkeypatch.setattr(
            engine.subprocess, "run", lambda cmd, **k: calls.append(cmd)
        )
        err = analysis(
            "python_import", context="ModuleNotFoundError: No module named 'cv2'"
        )
        assert make_engine().fix_python_import(err) is engine.FixResult.SUCCESS
        assert calls == [["pip", "install", "opencv-python"]]


class TestTimeoutOnlyIncreases:
    """H2: a deliberate high timeout must survive; no-op must not count as a fix."""

    def test_higher_existing_timeout_is_preserved(self, repo: Path) -> None:
        wf = repo / ".github" / "workflows" / "ci.yml"
        wf.write_text("jobs:\n  a:\n    timeout-minutes: 180\n    runs-on: ubuntu\n")
        result = make_engine().fix_timeout_error()
        assert "timeout-minutes: 180" in wf.read_text()
        assert result is engine.FixResult.NO_FIX_AVAILABLE

    def test_lower_existing_timeout_is_raised(self, repo: Path) -> None:
        wf = repo / ".github" / "workflows" / "ci.yml"
        wf.write_text("jobs:\n  a:\n    timeout-minutes: 5\n    runs-on: ubuntu\n")
        assert make_engine().fix_timeout_error() is engine.FixResult.SUCCESS
        assert "timeout-minutes: 60" in wf.read_text()

    def test_unchanged_file_is_not_rewritten(self, repo: Path) -> None:
        wf = repo / ".github" / "workflows" / "ci.yml"
        wf.write_text("jobs:\n  a:\n    timeout-minutes: 90\n    runs-on: ubuntu\n")
        before = wf.stat().st_mtime_ns
        make_engine().fix_timeout_error()
        assert wf.stat().st_mtime_ns == before


class TestOomYamlStaysValid:
    """M2: the OOM fix must not emit YAML that fails to parse."""

    def test_step_level_env_does_not_corrupt_yaml(self, repo: Path) -> None:
        wf = repo / ".github" / "workflows" / "ci.yml"
        wf.write_text(
            "name: CI\n"
            "on: push\n"
            "jobs:\n"
            "  build:\n"
            "    runs-on: ubuntu\n"
            "    steps:\n"
            "      - run: make\n"
            "        env:\n"
            "          FOO: bar\n"
        )
        assert make_engine().fix_oom_error() is engine.FixResult.SUCCESS
        parsed = engine.yaml.safe_load(wf.read_text())
        assert parsed["env"]["NODE_OPTIONS"] == "--max-old-space-size=4096"
        assert parsed["jobs"]["build"]["steps"][0]["env"] == {"FOO": "bar"}

    def test_existing_top_level_env_keeps_its_keys(self, repo: Path) -> None:
        wf = repo / ".github" / "workflows" / "ci.yml"
        wf.write_text(
            "name: CI\n"
            "on: push\n"
            "env:\n"
            "  EXISTING: keepme\n"
            "jobs:\n"
            "  build:\n"
            "    runs-on: ubuntu\n"
        )
        assert make_engine().fix_oom_error() is engine.FixResult.SUCCESS
        parsed = engine.yaml.safe_load(wf.read_text())
        assert parsed["env"]["NODE_OPTIONS"] == "--max-old-space-size=4096"
        assert parsed["env"]["EXISTING"] == "keepme"
        assert parsed["jobs"]["build"]["runs-on"] == "ubuntu"

    def test_already_invalid_workflow_is_left_alone(self, repo: Path) -> None:
        wf = repo / ".github" / "workflows" / "ci.yml"
        broken = "jobs:\n  a:\n   - [unclosed\n"
        wf.write_text(broken)
        assert make_engine().fix_oom_error() is engine.FixResult.NO_FIX_AVAILABLE
        assert wf.read_text() == broken


class TestDryRunGate:
    """C2: without --auto-commit nothing is mutated at all."""

    def test_plan_gate_exits_before_any_fix_runs(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eng = make_engine()
        monkeypatch.setattr(
            eng,
            "analyze_run",
            lambda _rid: [
                {
                    "type": "npm_eresolve",
                    "pattern": "p",
                    "match": "npm ERR! code ERESOLVE",
                    "context": "",
                }
            ],
        )

        def boom(_err: Any) -> Any:
            raise AssertionError("apply_fix ran before the dry-run gate")

        monkeypatch.setattr(eng, "apply_fix", boom)
        monkeypatch.setattr(engine.subprocess, "run", lambda *a, **k: None)

        with pytest.raises(SystemExit) as exc:
            eng.run("1")
        assert exc.value.code == 0


class TestErroredIsDistinct:
    """L1: a crashing strategy is not the same as no strategy existing."""

    def test_exception_maps_to_errored(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eng = make_engine()

        def blow_up() -> None:
            raise RuntimeError("boom")

        monkeypatch.setattr(eng, "fix_npm_eresolve", blow_up)
        result = eng.apply_fix(analysis("npm_eresolve", category="dependency"))
        assert result is engine.FixResult.ERRORED


class TestKnowledgeBaseSampleFloor:
    """M3: one lucky result must not pin a strategy at 100%."""

    def test_single_success_is_not_trusted(self, repo: Path) -> None:
        kb = engine.KnowledgeBase()
        kb.record_fix("npm_eresolve", True)
        assert kb.get_success_rate("npm_eresolve") == engine.NEUTRAL_CONFIDENCE
        assert kb.get_confidence("npm_eresolve") == engine.NEUTRAL_CONFIDENCE

    def test_rate_is_trusted_once_sampled(self, repo: Path) -> None:
        kb = engine.KnowledgeBase()
        for _ in range(engine.MIN_SAMPLES):
            kb.record_fix("npm_eresolve", True)
        assert kb.get_success_rate("npm_eresolve") == 1.0


class TestKnowledgeBaseKeyedByRealErrorType:
    """M4: record_fix must key by the actual error type, not a re-derived guess.

    Regression guard: record_fix used to call extract_error_type(fix) — a
    keyword search over the fix's prose description — to guess the error
    type, independently of the error_type the parser and calculate_confidence
    already agree on. "Add --legacy-peer-deps flag" matched no keyword and
    landed under "unknown", so npm_eresolve's learned confidence could never
    accumulate even after real, successful fixes.
    """

    def test_record_fix_takes_error_type_directly(self, repo: Path) -> None:
        kb = engine.KnowledgeBase()
        kb.record_fix("npm_eresolve", True)
        assert "npm_eresolve" in kb.fixes
        assert "unknown" not in kb.fixes

    def test_confidence_accumulates_for_the_recorded_type(self, repo: Path) -> None:
        kb = engine.KnowledgeBase()
        for _ in range(engine.MIN_SAMPLES):
            kb.record_fix("oom", True)
        assert kb.get_confidence("oom") == 1.0
        # A different type must not have been touched by the above.
        assert kb.get_success_rate("timeout") == engine.NEUTRAL_CONFIDENCE


class TestParseLogsDedup:
    """M5: one entry per distinct error type, not one per regex match.

    Regression guard: a log with 300 identical ESLint violations used to
    produce 300 ErrorAnalysis entries, applying the same fix 300 times and
    inflating errors_fixed / the printed "success rate" without changing
    what actually got fixed.
    """

    def test_dedups_repeated_matches_by_type(self, repo: Path) -> None:
        logs = "\n".join(f"12:{i}  error  no-unused-vars" for i in range(300))
        errors = make_engine().parse_logs(logs)
        assert len(errors) == 1
        assert errors[0]["type"] == "eslint_error"

    def test_distinct_types_each_produce_one_entry(self, repo: Path) -> None:
        logs = "npm ERR! code ERESOLVE\nModuleNotFoundError: no module named 'x'"
        errors = make_engine().parse_logs(logs)
        assert {e["type"] for e in errors} == {"npm_eresolve", "python_import"}


class TestEslintExitCode:
    """H4: only exit 0 is a real success — 1 leaves errors, >=2 means eslint itself failed."""

    def test_exit_0_is_success(self, repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            engine.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 0})()
        )
        assert make_engine().fix_eslint_errors() is engine.FixResult.SUCCESS

    def test_exit_1_unfixable_is_partial_not_success(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            engine.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 1})()
        )
        assert make_engine().fix_eslint_errors() is engine.FixResult.PARTIAL

    def test_exit_2_config_error_is_failed_not_success(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            engine.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 2})()
        )
        assert make_engine().fix_eslint_errors() is engine.FixResult.FAILED


class TestTerminalStatusSet:
    """M6: any non-in-progress status stops the wait, not just success/failure/cancelled."""

    @pytest.mark.parametrize(
        "status",
        ["timed_out", "neutral", "skipped", "action_required", "startup_failure"],
    )
    def test_non_legacy_terminal_statuses_stop_the_wait(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch, status: str
    ) -> None:
        eng = make_engine()
        monkeypatch.setattr(eng, "get_run_status", lambda run_id: status)
        assert eng.wait_for_completion("123", timeout=5) is True

    def test_in_progress_keeps_waiting_until_timeout(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eng = make_engine()
        monkeypatch.setattr(eng, "get_run_status", lambda run_id: "in_progress")
        monkeypatch.setattr(engine.time, "sleep", lambda _: None)
        assert eng.wait_for_completion("123", timeout=0.01) is False


class TestMaskedFailureIsNotSuccess:
    """C3: a log-fetch failure must abort, not read as 'zero errors detected'."""

    def test_fetch_failure_returns_none_not_empty_list(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def raise_called_process_error(*a: Any, **k: Any) -> Any:
            raise engine.subprocess.CalledProcessError(1, ["gh"])

        monkeypatch.setattr(engine.subprocess, "run", raise_called_process_error)
        assert make_engine().analyze_run("123") is None

    def test_run_aborts_rather_than_claiming_success_on_fetch_failure(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eng = make_engine()
        monkeypatch.setattr(eng, "analyze_run", lambda run_id: None)
        assert eng.run("123") is False

    def test_empty_errors_only_succeed_if_run_status_agrees(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eng = make_engine()
        monkeypatch.setattr(eng, "analyze_run", lambda run_id: [])
        monkeypatch.setattr(eng, "get_run_status", lambda run_id: "failure")
        assert eng.run("123") is False


class TestCommitPushFailurePropagates:
    """C4: a failed push must not trigger CI against unpushed code."""

    def test_commit_fixes_returns_false_on_git_failure(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def raise_called_process_error(cmd: list[str], **k: Any) -> Any:
            raise engine.subprocess.CalledProcessError(1, cmd)

        monkeypatch.setattr(engine.subprocess, "run", raise_called_process_error)
        assert make_engine().commit_fixes(["fix"], 1) is False

    def test_run_does_not_trigger_workflow_after_commit_failure(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eng = make_engine(auto_commit=True)
        monkeypatch.setattr(
            eng,
            "analyze_run",
            lambda run_id: [
                {"type": "npm_eresolve", "pattern": "p", "match": "m", "context": ""}
            ],
        )
        monkeypatch.setattr(eng, "apply_fix", lambda err: engine.FixResult.SUCCESS)
        monkeypatch.setattr(eng, "_tracked_changes", lambda **_: "")
        monkeypatch.setattr(eng, "_detached_head", lambda: False)
        monkeypatch.setattr(eng, "commit_fixes", lambda fixes, it: False)

        def boom() -> None:
            raise AssertionError("trigger_workflow ran after commit_fixes failed")

        monkeypatch.setattr(eng, "trigger_workflow", boom)
        assert eng.run("123") is False


class TestStatusLookupFailureIsNotCompletion:
    """A failed `gh run view` yields "unknown"; that is not a terminal status."""

    def test_unknown_keeps_waiting_until_timeout(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eng = make_engine()
        monkeypatch.setattr(eng, "get_run_status", lambda run_id: "unknown")
        monkeypatch.setattr(engine.time, "sleep", lambda _: None)
        assert eng.wait_for_completion("123", timeout=0.01) is False

    def test_wait_recovers_after_a_transient_lookup_failure(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eng = make_engine()
        statuses = iter(["unknown", "failure"])
        monkeypatch.setattr(eng, "get_run_status", lambda run_id: next(statuses))
        monkeypatch.setattr(engine.time, "sleep", lambda _: None)
        assert eng.wait_for_completion("123", timeout=5) is True


def _drive_one_iteration(
    monkeypatch: pytest.MonkeyPatch, eng: Any, final_status: str, suppress: bool
) -> list[tuple[list[str], bool]]:
    """Run one loop iteration with every external step stubbed; return KB updates."""
    updates: list[tuple[list[str], bool]] = []

    def apply(err: Any) -> Any:
        eng.suppression_applied = suppress
        return engine.FixResult.PARTIAL if suppress else engine.FixResult.SUCCESS

    monkeypatch.setattr(
        eng,
        "analyze_run",
        lambda run_id: [
            {"type": "npm_eresolve", "pattern": "p", "match": "m", "context": ""}
        ],
    )
    monkeypatch.setattr(eng, "apply_fix", apply)
    monkeypatch.setattr(eng, "_tracked_changes", lambda **_: "")
    monkeypatch.setattr(eng, "_detached_head", lambda: False)
    monkeypatch.setattr(eng, "_push_problem", lambda: None)
    monkeypatch.setattr(eng, "commit_fixes", lambda fixes, it: True)
    monkeypatch.setattr(eng, "trigger_workflow", lambda: "999")
    monkeypatch.setattr(eng, "wait_for_completion", lambda run_id, timeout=600: True)
    monkeypatch.setattr(eng, "get_run_status", lambda run_id: final_status)
    monkeypatch.setattr(
        eng, "update_knowledge_base", lambda types, ok: updates.append((types, ok))
    )
    return updates


class TestSuppressedGreenIsNotSuccess:
    """A green rerun after a suppression fix must not be claimed or learned as success."""

    def test_green_after_suppression_returns_false_and_teaches_nothing(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eng = make_engine(auto_commit=True, max_iterations=1)
        updates = _drive_one_iteration(monkeypatch, eng, "success", suppress=True)
        assert eng.run("123") is False
        assert updates == []

    def test_green_without_suppression_is_still_success(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eng = make_engine(auto_commit=True, max_iterations=1)
        updates = _drive_one_iteration(monkeypatch, eng, "success", suppress=False)
        assert eng.run("123") is True
        assert updates == [(["npm_eresolve"], True)]

    def test_unreadable_final_status_is_not_recorded_as_a_failed_fix(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eng = make_engine(auto_commit=True, max_iterations=1)
        updates = _drive_one_iteration(monkeypatch, eng, "unknown", suppress=False)
        assert eng.run("123") is False
        assert updates == []


class TestTriggerMatchesTheDispatchedRun:
    """The new run is the workflow_dispatch run that did not exist before dispatch."""

    SHA = "a" * 40

    def _fake_gh(self, monkeypatch: pytest.MonkeyPatch, after: list[dict]) -> None:
        before = [{"databaseId": 1, "headSha": self.SHA, "event": "push"}]
        lists = iter([before, after])

        class Result:
            def __init__(self, stdout: str) -> None:
                self.stdout = stdout

        def run(cmd: list[str], **kwargs: Any) -> Any:
            if cmd == ["git", "rev-parse", "--abbrev-ref", "HEAD"]:
                return Result("feature/x\n")
            if cmd[:2] == ["git", "rev-parse"]:
                return Result(self.SHA + "\n")
            if cmd[:3] == ["gh", "run", "list"]:
                assert "databaseId,headSha,event" in cmd
                return Result(engine.json.dumps(next(lists)))
            if cmd[:3] == ["gh", "workflow", "run"]:
                assert cmd[-2:] == ["--ref", "feature/x"]
                return Result("")
            raise AssertionError(f"unexpected subprocess call: {cmd}")

        monkeypatch.setattr(engine.subprocess, "run", run)
        monkeypatch.setattr(engine.time, "sleep", lambda _: None)

    def test_push_triggered_run_for_the_same_commit_is_not_taken(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._fake_gh(
            monkeypatch,
            [
                {"databaseId": 1, "headSha": self.SHA, "event": "push"},
                {"databaseId": 3, "headSha": self.SHA, "event": "push"},
                {"databaseId": 2, "headSha": self.SHA, "event": "workflow_dispatch"},
            ],
        )
        assert make_engine().trigger_workflow() == "2"

    def test_detached_head_is_refused_before_any_dispatch(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class Result:
            stdout = "HEAD\n"

        def run(cmd: list[str], **kwargs: Any) -> Any:
            assert cmd[0] == "git", f"dispatched from a detached HEAD: {cmd}"
            return Result()

        monkeypatch.setattr(engine.subprocess, "run", run)
        assert make_engine().trigger_workflow() is None


class TestDirtyTreeIsNotCommitted:
    """The engine stages every tracked change, so it must refuse a dirty tree."""

    def test_uncommitted_tracked_changes_abort_before_any_fix(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eng = make_engine(auto_commit=True, max_iterations=1)
        _drive_one_iteration(monkeypatch, eng, "success", suppress=False)
        monkeypatch.setattr(eng, "_detached_head", lambda: False)
        monkeypatch.setattr(eng, "_tracked_changes", lambda **_: " M src/app.py")

        def boom(err: Any) -> Any:
            raise AssertionError("a fix ran on a dirty tree")

        monkeypatch.setattr(eng, "apply_fix", boom)
        assert eng.run("123") is False

    def test_own_knowledge_base_write_is_not_a_dirty_tree(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class Result:
            stdout = " M .github/fix-knowledge-base.json\n M src/app.py\n"

        monkeypatch.setattr(engine.subprocess, "run", lambda *a, **k: Result())
        eng = make_engine()
        # Not the engine's own write (nothing saved yet): a user edit, so it counts
        assert ".github/fix-knowledge-base.json" in eng._tracked_changes(ignore_kb=True)
        eng.knowledge_base.save()
        assert eng._tracked_changes(ignore_kb=True) == " M src/app.py"
        assert ".github/fix-knowledge-base.json" in eng._tracked_changes()
        # A staged kb edit (MM) is the user's even when the working copy matches
        Result.stdout = "MM .github/fix-knowledge-base.json\n"
        assert eng._tracked_changes(ignore_kb=True) != ""

    def test_detached_head_aborts_before_any_fix(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eng = make_engine(auto_commit=True, max_iterations=1)
        _drive_one_iteration(monkeypatch, eng, "success", suppress=False)
        monkeypatch.setattr(eng, "_detached_head", lambda: True)
        applied: list[Any] = []
        monkeypatch.setattr(eng, "apply_fix", lambda e: applied.append(e))
        assert eng.run("123") is False
        assert applied == []

    def test_a_push_that_misses_the_repo_aborts_before_any_fix(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eng = make_engine(auto_commit=True, max_iterations=1)
        _drive_one_iteration(monkeypatch, eng, "success", suppress=False)
        monkeypatch.setattr(eng, "_push_problem", lambda: "wrong place.")
        applied: list[Any] = []
        monkeypatch.setattr(eng, "apply_fix", lambda e: applied.append(e))
        assert eng.run("123") is False
        assert applied == []

    def test_push_destination_is_read_from_git(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for var in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM"):
            monkeypatch.setenv(var, "/dev/null")

        def git(*args: str, cwd: Path = repo) -> None:
            subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)

        for name in ("o/r.git", "fork/r.git"):
            git("init", "-q", "--bare", str(repo / name))
        git("init", "-q", "-b", "feat")
        git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "a")
        eng = make_engine()
        assert "would fail" in (eng._push_problem() or "")  # no remote
        git("remote", "add", "origin", str(repo / "o/r.git"))
        git("push", "-q", "-u", "origin", "feat")
        hook = repo / ".git/hooks/pre-push"  # often runs the very tests that are failing
        hook.parent.mkdir(exist_ok=True)
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)
        assert eng._push_problem() is None
        hook.unlink()
        git("push", "-q", "origin", "feat:other")
        git("branch", "-u", "origin/other")
        git("config", "push.default", "upstream")
        assert "would not update feat" in (eng._push_problem() or "")  # another branch
        git("remote", "add", "fork", str(repo / "fork/r.git"))
        git("config", "push.default", "simple")
        git("branch", "-q", "-u", "origin/feat")
        git("branch", "other")
        git("config", "remote.origin.push", "refs/heads/other:refs/heads/feat")
        assert "would not update feat" in (eng._push_problem() or "")  # other commits
        git("config", "--unset", "remote.origin.push")
        assert eng._push_problem() is None
        git("push", "-q", "-u", "fork", "feat")
        assert "would not update feat in o/r" in (eng._push_problem() or "")  # another repository

    def test_knowledge_base_edit_on_disk_is_not_overwritten(self, repo: Path) -> None:
        eng = make_engine()
        kb = eng.knowledge_base
        kb.save()
        kb.kb_file.write_text('{"user": "edit"}')
        kb.save()
        assert kb.kb_file.read_text() == '{"user": "edit"}'
        kb.last_written = kb.kb_file.read_text()
        kb.kb_file.unlink()
        kb.save()
        assert not kb.kb_file.exists()


@pytest.mark.parametrize("workflow", ["ci.yml", "CI"])
def test_a_fix_leaves_other_workflows_alone(repo: Path, workflow: str) -> None:
    folder = repo / ".github" / "workflows"
    text = "name: {}\njobs:\n  t:\n    runs-on: x\n    steps:\n      - run: npm install\n"
    (folder / "ci.yml").write_text(text.format("CI"))
    (folder / "release.yml").write_text(text.format("Release"))
    fixer = engine.IterativeFixEngine(repo="o/r", workflow=workflow)
    assert fixer.fix_npm_eresolve() == engine.FixResult.SUCCESS
    assert "--legacy-peer-deps" in (folder / "ci.yml").read_text()
    assert (folder / "release.yml").read_text() == text.format("Release")


def test_an_ambiguous_or_unknown_workflow_edits_nothing_and_says_so(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = repo / ".github" / "workflows"
    for name in ("a.yml", "b.yml"):
        (folder / name).write_text("name: CI\njobs: {}\n")
    assert engine._workflow_files("CI") == [] and "2 files" in capsys.readouterr().out
    assert engine._workflow_files("12345") == [] and "0 files" in capsys.readouterr().out
    assert [f.name for f in engine._workflow_files("a.yml")] == ["a.yml"]
