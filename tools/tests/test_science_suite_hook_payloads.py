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

    @pytest.mark.parametrize("prompt", ["what time is it", "thanks", "/benchmark", "fix the typo in README.md", "Pay attention to the commit message format"])
    def test_silent_on_unrelated_or_command_prompts(self, prompt):
        assert run_hook("user_prompt_submit.py", {**self.PAYLOAD, "prompt": prompt}) == {}

    @pytest.mark.parametrize(
        "prompt", ["why does self-attention scale quadratically", "add an attention head", "explain scaled dot-product attention"]
    )
    def test_attention_prompts_hint_deep_learning(self, prompt):
        assert "science-suite:deep-learning" in hook_context(run_hook("user_prompt_submit.py", {**self.PAYLOAD, "prompt": prompt}))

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
            "FD residual = nan",
            "Could not find root: residual = nan",
            "epoch 3 loss nan",
            "[nan nan nan]",
        ],
        ids=[
            "numpy-1d-repr",
            "julia-vector-display",
            "pandas-describe",
            "whitespace-table",
            "arviz-rhat",
            "bare-nan-line",
            "key-equals-nan",
            "finite-difference-line",
            "line-containing-find",
            "value-at-line-end",
            "all-nan-array",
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
            "step 100 nan (diverged)",
            "loss: nan at step 3",
            "nan 1.0 2.0",
            "mean  nan  0.01",
            "[nan inf]",
            "loss nan, acc 0.1",
            "step 10 loss nan (lr=0.001)",
            "Loss is NaN.",
            "train_loss nan  val_loss 0.3",
            "(nan+nanj)",
            "Loss is nan, stopping training",
            "step 4: the loss is nan, aborting",
            "Training loss is NaN (step 4)",
            "result nan",
            "[1.0, nan, 2.0]",
            "(nan, 0.3)",
            "[0.1, 0.2, nan]",
        ],
    )
    def test_warns_per_token(self, stdout):
        """One row per branch of the numeric-context rule; nan and inf are reported separately."""
        context = hook_context(run_hook("post_tool_use.py", {"tool_name": "Bash", "tool_response": {"stdout": stdout}}))
        assert "'nan' appears" in context
        assert ("'inf' appears" in context) is ("inf" in stdout)

    @pytest.mark.parametrize(
        "stdout",
        [
            "grep -rn nan src/\ntools/tests/test_nan_handling.py",
            "commit a1b2c3d fix nan handling in the solver",
            "collected 12 items\ntest_nan_guard.py .... [100%]",
            "modernize  nan-debug  reach-caching",
            "branches: fix-nan, inf-loop",
            "$ cat log | grep nan",
            "NaN/Inf check on compute job output (numerical integrity)",
            "- Diagnose training instability (NaN loss, exploding gradients)",
            "description: diagnosing nan, inf or diverging loss",
            "Guard against NaN.",
            "git grep -n nan",
            "cat files | xargs -n1 grep nan",
            "time rg nan",
            "  grep nan",
            "The distance is 0 and its gradient is NaN, even when jnp.where drops it.",
            "If the loss is NaN, lower the step size",
            "Check for NaN/Inf",
            "- Validation at boundaries (shape, dtype, NaN, units)",
            "Debug numerical code (NaN, tracing)",
            "edge values, no inf/nan",
            "- Parameters become NaN",
            "propagate through the ODE solver without NaN",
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

    @pytest.mark.parametrize("command", [
        "cd repo && /usr/bin/grep -n loss README.md | head -5", "git diff HEAD~1",
        "sed -n 1,20p notes.md; echo ==", "head -n 5 a.md b.py 2>/dev/null", "git -C repo show HEAD 2>&1 | tail -3",
    ])
    def test_no_warning_when_the_command_only_shows_source(self, command):
        payload = {"tool_input": {"command": command}, "tool_response": {"stdout": "| UDE loss = Inf | restart |\nloss: nan"}}
        assert not hook_context(run_hook("post_tool_use.py", payload))

    @pytest.mark.parametrize("command", [
        "python train.py", "python train.py | grep loss", "grep loss train.log", "tail -3 train.log", "cat results",
        "git diff; python train.py", "cat model.py | python", "git status && make run", "echo 'unclosed",
        'echo "$(python simulate.py)"', "find . -name '*.py' -exec python {} +", "grep -rhn loss runs/", "grep loss results", "cat notes.md results", "tail -n 3 results",
    ])
    def test_still_warns_when_the_command_may_compute_or_reads_results(self, command):
        payload = {"tool_input": {"command": command}, "tool_response": {"stdout": "loss: nan"}}
        assert "nan" in hook_context(run_hook("post_tool_use.py", payload)).lower()

    def test_a_folder_search_warns_only_for_matches_outside_source_files(self):
        payload = {"tool_input": {"command": "grep -rn 'nan\\|loss' ."}, "tool_response": {"stdout": "src/a.py:3:loss: nan"}}
        assert not hook_context(run_hook("post_tool_use.py", payload))
        payload["tool_response"]["stdout"] += "\nruns/a/train.out:12: loss: nan"
        for command in ("grep -rn 'nan\\|loss' .", "grep -rn loss README.md runs/", "grep -rn loss . 2>/dev/null", "git -C x grep -n loss"):
            payload["tool_input"]["command"] = command
            assert "nan" in hook_context(run_hook("post_tool_use.py", payload)).lower(), command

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


class TestSessionStart:
    def test_reports_the_compute_env_and_no_git_summary(self, tmp_path):
        progress = tmp_path / ".claude" / "progress" / "science-suite.md"
        progress.parent.mkdir(parents=True)
        progress.write_text("## Session ended: 2999-01-01 00:00 UTC\n", encoding="utf-8")
        context = hook_context(run_hook("session_start.py", {"cwd": str(tmp_path)}))
        assert context.startswith("Science compute env:")
        assert "Session ended" not in context, "dev-suite owns the progress summary"


class TestNoEnvVarDependency:
    """The env vars nothing sets must not be the only source of truth."""

    def test_hooks_do_not_read_unset_env_vars(self):
        for script in ("post_tool_use.py", "session_start.py"):
            source = (HOOKS_DIR / script).read_text(encoding="utf-8")
            assert "TOOL_OUTPUT" not in source
            assert "AGENT_NAME" not in source
