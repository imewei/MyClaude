"""Science-suite hook payload tests.

Pipes realistic Claude Code hook stdin payloads into each science-suite hook
and asserts the hook actually reads them, rather than silently degrading to a
placeholder as it did when reading unset env vars.
"""

import json
import re
import subprocess
from pathlib import Path
from typing import ClassVar

import pytest

HOOKS_DIR = (
    Path(__file__).parent.parent.parent / "plugins" / "science-suite" / "hooks"
)
PROGRESS_RELPATH = Path(".claude") / "progress" / "science-suite.md"


def run_hook(script: str, payload: dict, cwd: Path | None = None) -> dict:
    """Run a hook with the payload on stdin and return its parsed JSON output."""
    result = subprocess.run(
        ["python3", str(HOOKS_DIR / script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(cwd) if cwd else None,
        check=False,
    )
    assert result.stdout, f"{script} produced no stdout (stderr: {result.stderr})"
    assert "hook error" not in result.stderr, result.stderr
    return json.loads(result.stdout)


def hook_context(out: dict) -> str:
    """Pull additionalContext from the shape Claude Code actually consumes.

    A top-level "additionalContext" key is silently ignored by Claude Code —
    only hookSpecificOutput.additionalContext reaches the model, so that is
    the shape tests must assert against, not the hook's own convention.
    """
    return out.get("hookSpecificOutput", {}).get("additionalContext") or out.get("systemMessage", "")


class TestUserPromptSubmit:
    """A skill-comply run (an external plugin, not in this repo) found models skip the hub routing
    tree and start coding. The hook now hints only when the prompt matches a registered hub's
    domain and does not repeat it every turn (it used to inject a ~120-token standing reminder)."""

    PAYLOAD: ClassVar[dict[str, str]] = {"hook_event_name": "UserPromptSubmit", "session_id": "sci1"}

    @pytest.fixture(autouse=True)
    def _isolated_state(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MYCLAUDE_HINT_DIR", str(tmp_path))

    def test_emits_routing_hint_for_matching_prompt(self):
        out = run_hook(
            "user_prompt_submit.py",
            {**self.PAYLOAD, "prompt": "optimize this jit compiled vmap function with numpyro mcmc"},
        )
        assert set(out) == {"hookSpecificOutput"}
        assert out["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit", (
            f"wrong hookEventName, a typo here would silently disable delivery: {out}"
        )
        context = hook_context(out)
        assert "science-suite:jax-computing" in context
        assert "science-suite:bayesian-inference" in context
        assert "science-hub" in context

    @pytest.mark.parametrize("prompt", ["what time is it", "thanks", "/benchmark"])
    def test_silent_on_unrelated_or_command_prompts(self, prompt):
        assert run_hook("user_prompt_submit.py", {**self.PAYLOAD, "prompt": prompt}) == {}

    def test_two_time_theory_is_not_measured_data(self):
        payload = {**self.PAYLOAD, "prompt": "derive the two-time covariance of an Ornstein-Uhlenbeck process"}
        assert "science-hub" not in hook_context(run_hook("user_prompt_submit.py", payload)).split("before")[0]

    def test_a_craft_stencil_gets_no_simulation_hint(self):
        payload = {**self.PAYLOAD, "prompt": "use a stencil to decorate a cake"}
        assert "simulation-and-hpc" not in hook_context(run_hook("user_prompt_submit.py", payload))

    def test_personally_identifiable_information_is_not_bayesian(self):
        payload = {**self.PAYLOAD, "prompt": "remove personally identifiable information from these records"}
        assert "bayesian-inference" not in hook_context(run_hook("user_prompt_submit.py", payload))

    @pytest.mark.parametrize(
        ("prompt", "hub"),
        [
            ("denoise this GPS trajectory with a low-pass filter", "advanced-simulations"),
            ("remove identifiable information from these records", "bayesian-inference"),
            ("redact identifiable model numbers from these invoices", "bayesian-inference"),
            ("update the model to redact personally identifiable information", "bayesian-inference"),
            ("make the parameters of the API easily identifiable", "bayesian-inference"),
            ("assess re-identifiability of these anonymized records", "bayesian-inference"),
            ("review the identifiability of people in this survey", "bayesian-inference"),
            ("redact personally-identifiable parameters from these logs", "bayesian-inference"),
            ("plot the radial distribution of galaxies around the cluster center", "advanced-simulations"),
            ("summarize this GPS trajectory analysis", "advanced-simulations"),
            ("make this outfit easily identifiable from a distance", "bayesian-inference"),
        ],
    )
    def test_everyday_words_get_no_science_hint(self, prompt, hub):
        out = run_hook("user_prompt_submit.py", {**self.PAYLOAD, "prompt": prompt})
        assert hub not in hook_context(out).split("before")[0]

    def test_finite_volume_gets_no_simulation_hint(self):
        payload = {**self.PAYLOAD, "prompt": "explain a finite-volume discretization"}
        assert "simulation-and-hpc" not in hook_context(run_hook("user_prompt_submit.py", payload))

    def test_oscillatory_shear_is_not_an_oscillator_problem(self):
        payload = {**self.PAYLOAD, "prompt": "draft the oscillatory shear protocol"}
        assert "nonlinear-dynamics" not in hook_context(run_hook("user_prompt_submit.py", payload))

    def test_hint_is_not_repeated_in_the_same_session(self):
        payload = {**self.PAYLOAD, "prompt": "train a transformer with pytorch"}
        assert "science-suite:deep-learning." in hook_context(run_hook("user_prompt_submit.py", payload))
        assert hook_context(run_hook("user_prompt_submit.py", payload)) == ""

    @pytest.mark.parametrize(
        ("prompt", "hub"),
        [
            ("what is the gel point of my triol plus diacid formulation", "continuum-mechanics-and-rheology"),
            ("fit broadband dielectric spectroscopy loss peaks", "continuum-mechanics-and-rheology"),
            ("reduce my 2D SAXS images to I(q)", "science-hub"),
            ("fit EXAFS data for a Zn crosslinked sample", "research-and-domains"),
            ("design a liquid crystal elastomer actuator", "statistical-physics"),
            ("model a self-oscillating BZ gel", "statistical-physics"),
            ("set up a LAMMPS bead-spring network run", "advanced-simulations"),
            ("write the SLURM and MPI launch script", "parallel-computing"),
            ("analyze the XPCS two-time correlation map", "science-hub"),
            ("export the classifier to ONNX and quantize it", "ml-deployment"),
            ("finite-difference solver for the 2D heat equation", "simulation-and-hpc"),
            ("are these fit parameters identifiable from the profile likelihood", "bayesian-inference"),
            ("discover the governing equations with SINDy", "nonlinear-dynamics"),
            ("design an LQR controller", "simulation-and-hpc"),
            ("show the two-time correlation map from the beamline", "science-hub"),
            ("run a GROMACS molecular dynamics equilibration", "advanced-simulations"),
            ("analyze the MD trajectory", "advanced-simulations"),
            ("parametrize a force field", "advanced-simulations"),
            ("start a HOOMD run", "advanced-simulations"),
            ("port this kernel to CUDA", "parallel-computing"),
            ("fit my DLS autocorrelation", "science-hub"),
            ("compute the Fisher information matrix", "bayesian-inference"),
            ("couple two nonlinear oscillators", "nonlinear-dynamics"),
            ("check the convergence order of my scheme", "simulation-and-hpc"),
            ("tune a PID control loop", "simulation-and-hpc"),
            ("compute the RDF from my simulation trajectory", "advanced-simulations"),
            ("use MDAnalysis to compute the radial distribution function", "advanced-simulations"),
            ("unwrap the coordinates in traj.xtc", "advanced-simulations"),
            ("is this model structurally identifiable", "bayesian-inference"),
            ("check the parameter identifiability of this fit", "bayesian-inference"),
            ("analyze the onset of an oscillatory instability in reaction-diffusion", "nonlinear-dynamics"),
        ],
    )
    def test_soft_matter_topics_hint_their_hub(self, prompt, hub):
        out = run_hook("user_prompt_submit.py", {**self.PAYLOAD, "prompt": prompt})
        assert f"this touches science-suite:{hub}." in hook_context(out)

    @pytest.mark.parametrize(
        "prompt",
        [
            "my Lux.jl training on CUDA ends up in Float32",
            "add a Lux neural closure to the model",
            "write a KernelAbstractions kernel",
        ],
    )
    def test_julia_ml_prompts_hint_their_hub(self, prompt):
        out = run_hook("user_prompt_submit.py", {**self.PAYLOAD, "prompt": prompt})
        assert "science-suite:julia-ml-and-dl" in hook_context(out)

    def test_illuminance_in_lux_is_not_julia_ml(self):
        out = run_hook("user_prompt_submit.py", {**self.PAYLOAD, "prompt": "the lamp gives 500 lux at the sample"})
        assert "julia-ml-and-dl" not in hook_context(out)

    def test_hint_names_only_registered_hubs(self):
        import json as _json

        plugin = _json.loads((HOOKS_DIR.parent / ".claude-plugin" / "plugin.json").read_text())
        registered = {s.rsplit("/", 1)[-1] for s in plugin["skills"]}
        source = (HOOKS_DIR / "user_prompt_submit.py").read_text()
        hubs = set(re.findall(r'^    "([a-z0-9-]+)":\s*r"', source, re.MULTILINE))
        hubs |= set(re.findall(r'^FALLBACK = "([a-z0-9-]+)"', source, re.MULTILINE))
        assert {"sciml-and-diffeq", "science-hub"} <= hubs
        assert hubs and hubs <= registered, f"unregistered hubs in hook: {hubs - registered}"
class TestPostToolUse:
    """PostToolUse must read tool_response and only flag numeric NaN/Inf."""

    def test_warns_on_nan_and_inf_in_stdout(self):
        out = run_hook(
            "post_tool_use.py",
            {
                "hook_event_name": "PostToolUse",
                "tool_name": "Bash",
                "tool_input": {"command": "python3 train.py"},
                "tool_response": {"stdout": "loss = nan\ngrad = inf"},
            },
        )
        context = hook_context(out)
        assert "nan" in context.lower(), f"no NaN warning in {out}"
        assert "inf" in context.lower(), f"no Inf warning in {out}"

    @pytest.mark.parametrize(
        "stdout",
        [
            "[ 1.  nan  2.]",
            "3-element Vector{Float64}:\n 1.0\n  nan\n 2.0",
            "mean     nan\nstd      nan",
            "100   nan    inf",
            "r_hat  nan",
            "nan",
            "energy=nan",
        ],
        ids=[
            "numpy-1d-repr",
            "julia-vector-display",
            "pandas-describe",
            "whitespace-table",
            "arviz-rhat",
            "bare-nan-line",
            "key-equals-nan",
        ],
    )
    def test_warns_on_real_diverged_output_formats(self, stdout):
        """Regression guard: the regex must catch the formats this suite actually emits."""
        out = run_hook(
            "post_tool_use.py",
            {
                "hook_event_name": "PostToolUse",
                "tool_name": "Bash",
                "tool_response": {"stdout": stdout},
            },
        )
        context = hook_context(out)
        assert "nan" in context.lower() or "inf" in context.lower(), (
            f"missed real diverged-output format {stdout!r}: {out}"
        )

    @pytest.mark.parametrize(
        "stdout",
        [
            "grep -rn nan src/\ntools/tests/test_nan_handling.py",
            "commit a1b2c3d fix nan handling in the solver",
            "collected 12 items\ntest_nan_guard.py .... [100%]",
        ],
    )
    def test_no_warning_on_unrelated_text(self, stdout):
        out = run_hook(
            "post_tool_use.py",
            {
                "hook_event_name": "PostToolUse",
                "tool_name": "Bash",
                "tool_response": {"stdout": stdout},
            },
        )
        context = hook_context(out)
        assert "verify the computation" not in context, (
            f"false positive on {stdout!r}: {out}"
        )

    def test_no_context_on_clean_output(self):
        """A regex scan can warn on a hit; it must not assert cleanliness on a miss."""
        out = run_hook(
            "post_tool_use.py",
            {
                "hook_event_name": "PostToolUse",
                "tool_name": "Bash",
                "tool_response": {"stdout": "loss = 0.031\naccuracy = 0.98"},
            },
        )
        assert "additionalContext" not in out
        assert "hookSpecificOutput" not in out


class TestSubagentStop:
    """SubagentStop must resolve the agent name and gate on relevance."""

    @pytest.mark.parametrize("key", ["agent_name", "subagent_type"])
    def test_resolves_numerical_agent_name(self, key):
        out = run_hook(
            "subagent_stop.py", {"hook_event_name": "SubagentStop", key: "jax-pro"}
        )
        context = hook_context(out)
        assert "jax-pro" in context, f"agent name not resolved: {out}"
        assert "unknown" not in context

    def test_silent_for_non_numerical_agent(self):
        out = run_hook(
            "subagent_stop.py",
            {"hook_event_name": "SubagentStop", "agent_name": "sci-workflow-engineer"},
        )
        assert "additionalContext" not in out, f"nudge fired on advisory agent: {out}"
        assert not hook_context(out), f"nudge fired on advisory agent: {out}"

    def test_resolves_continuum_mechanics_engineer(self):
        """continuum-mechanics-engineer (FEM/FEA, constitutive modeling) is
        clearly numerical but was missing from NUMERICAL_AGENTS — allowlist
        gap fixed alongside the audit's other findings."""
        out = run_hook(
            "subagent_stop.py",
            {"hook_event_name": "SubagentStop", "agent_name": "continuum-mechanics-engineer"},
        )
        context = hook_context(out)
        assert "continuum-mechanics-engineer" in context, f"agent name not resolved: {out}"


class TestSessionRoundTrip:
    """SessionEnd writes a namespaced summary that SessionStart reads back."""

    def test_progress_round_trip_keeps_timestamp(self, tmp_path):
        end = run_hook(
            "session_end.py",
            {"hook_event_name": "SessionEnd", "reason": "clear", "cwd": str(tmp_path)},
        )
        assert "clear" in end.get("systemMessage", ""), f"reason not read: {end}"

        progress_file = tmp_path / PROGRESS_RELPATH
        assert progress_file.exists(), "SessionEnd did not write the namespaced path"

        start = run_hook(
            "session_start.py",
            {"hook_event_name": "SessionStart", "source": "startup", "cwd": str(tmp_path)},
        )
        context = hook_context(start)
        assert "## Session ended:" in context, f"timestamp truncated away: {context}"
        assert "Science compute env:" in context

    def test_stale_progress_is_not_injected(self, tmp_path):
        progress_file = tmp_path / PROGRESS_RELPATH
        progress_file.parent.mkdir(parents=True)
        progress_file.write_text(
            "## Session ended: 2020-01-01 00:00 UTC\nReason: clear\n", encoding="utf-8"
        )
        start = run_hook(
            "session_start.py", {"hook_event_name": "SessionStart", "cwd": str(tmp_path)}
        )
        assert "## Session ended:" not in hook_context(start)

    def test_unparseable_progress_is_not_injected(self, tmp_path):
        progress_file = tmp_path / PROGRESS_RELPATH
        progress_file.parent.mkdir(parents=True)
        progress_file.write_text("?? some/stale/git/status.py\n", encoding="utf-8")
        start = run_hook(
            "session_start.py", {"hook_event_name": "SessionStart", "cwd": str(tmp_path)}
        )
        assert "stale/git/status" not in hook_context(start)


class TestNoEnvVarDependency:
    """The env vars nothing sets must not be the only source of truth."""

    def test_hooks_do_not_read_unset_env_vars(self):
        for script in ("post_tool_use.py", "subagent_stop.py"):
            source = (HOOKS_DIR / script).read_text(encoding="utf-8")
            assert "TOOL_OUTPUT" not in source
            assert "AGENT_NAME" not in source
