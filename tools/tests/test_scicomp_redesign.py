# tools/tests/test_scicomp_redesign.py
"""Tests for the scientific computing plugin redesign (v4.0.0).

All tests are written before implementation. Run with:
  uv run pytest tools/tests/test_scicomp_redesign.py -v
"""

import json
import tomllib
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).parent.parent.parent
PLUGINS = REPO / "plugins"
SCIENCE = PLUGINS / "science-suite"
RESEARCH = PLUGINS / "research-suite"
DEV_SUITE = PLUGINS / "dev-suite"
# Single source of truth for the marketplace version; plugin.json files must match it.
EXPECTED_VERSION = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["version"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _frontmatter(path: Path) -> dict:
    """Parse YAML frontmatter delimited by --- from a markdown file."""
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return {}
    parts = text.split("---", 2)
    return yaml.safe_load(parts[1]) if len(parts) >= 3 else {}


def _plugin_json(suite_dir: Path) -> dict:
    return json.loads((suite_dir / ".claude-plugin/plugin.json").read_text())


# ---------------------------------------------------------------------------
# Model Tier Changes
# ---------------------------------------------------------------------------

class TestModelTiers:
    def test_jax_pro_is_sonnet(self):
        fm = _frontmatter(SCIENCE / "agents/jax-pro.md")
        assert fm["model"] == "sonnet", "jax-pro writes JAX code (contractor tier) -> sonnet"

    def test_julia_pro_is_sonnet(self):
        fm = _frontmatter(SCIENCE / "agents/julia-pro.md")
        assert fm["model"] == "sonnet", "julia-pro writes Julia code (contractor tier) -> sonnet"

    def test_julia_implementer_is_sonnet(self):
        fm = _frontmatter(SCIENCE / "agents/julia-implementer.md")
        assert fm["model"] == "sonnet", "julia-implementer writes Julia package code (contractor tier) -> sonnet"

    def test_ml_expert_is_sonnet(self):
        fm = _frontmatter(SCIENCE / "agents/ml-expert.md")
        assert fm["model"] == "sonnet", "ml-expert writes sklearn/Optuna/MLflow code (contractor tier) -> sonnet"


# ---------------------------------------------------------------------------
# Agent Repurposing
# ---------------------------------------------------------------------------

class TestAgentRepurposing:
    def test_pinn_engineer_exists(self):
        assert (SCIENCE / "agents/pinn-engineer.md").exists()

    def test_sci_workflow_engineer_exists(self):
        assert (SCIENCE / "agents/sci-workflow-engineer.md").exists()

    def test_pinn_engineer_name_field(self):
        fm = _frontmatter(SCIENCE / "agents/pinn-engineer.md")
        assert fm.get("name") == "pinn-engineer"

    def test_sci_workflow_engineer_name_field(self):
        fm = _frontmatter(SCIENCE / "agents/sci-workflow-engineer.md")
        assert fm.get("name") == "sci-workflow-engineer"

    def test_pinn_engineer_model(self):
        fm = _frontmatter(SCIENCE / "agents/pinn-engineer.md")
        assert fm.get("model") == "sonnet", "pinn-engineer builds and trains PINNs (contractor tier) -> sonnet; theory routes to neural-network-master"

    def test_sci_workflow_engineer_model(self):
        fm = _frontmatter(SCIENCE / "agents/sci-workflow-engineer.md")
        assert fm.get("model") == "sonnet", "sci-workflow-engineer must use sonnet"


# ---------------------------------------------------------------------------
# Description Trimming (<=180 chars for all science-suite agents)
# ---------------------------------------------------------------------------

SCIENCE_AGENTS = [
    "jax-pro", "julia-pro", "julia-implementer", "julia-ml-hpc", "ml-expert",
    "neural-network-master", "nonlinear-dynamics-expert",
    "python-pro", "simulation-expert", "statistical-physicist",
    "pinn-engineer", "sci-workflow-engineer",
]


class TestDescriptionTrimming:
    # The v4.0.0 redesign capped agent descriptions at 180 chars purely for
    # context budget. That cap traded away dispatch sensitivity: a bare
    # capability list gives the harness nothing to match a user request
    # against. The plugin-dev agent spec asks for 200-1000 chars of explicit
    # triggering conditions. 500 keeps the budget bounded (~9.3 KB across all
    # 20 agents) while leaving room for "Use this agent when ..." triggers.
    # Worked scenarios live in the body's "When to invoke" section, which
    # costs nothing until the agent is dispatched.
    @pytest.mark.parametrize("agent", SCIENCE_AGENTS)
    def test_description_at_most_500_chars(self, agent):
        path = SCIENCE / f"agents/{agent}.md"
        fm = _frontmatter(path)
        desc = fm.get("description", "")
        assert len(desc) <= 500, (
            f"{agent} description is {len(desc)} chars (max 500): {desc!r}"
        )

    @pytest.mark.parametrize("agent", SCIENCE_AGENTS)
    def test_description_states_trigger_conditions(self, agent):
        path = SCIENCE / f"agents/{agent}.md"
        fm = _frontmatter(path)
        desc = fm.get("description", "")
        assert desc.startswith("Use this agent"), (
            f"{agent} description must open with an explicit trigger "
            f"condition: {desc!r}"
        )
        body = path.read_text(encoding="utf-8")
        assert "## When to invoke" in body, (
            f"{agent} body is missing a '## When to invoke' section"
        )

    @pytest.mark.parametrize("agent", SCIENCE_AGENTS)
    def test_description_not_empty(self, agent):
        path = SCIENCE / f"agents/{agent}.md"
        fm = _frontmatter(path)
        assert fm.get("description"), f"{agent} description must not be empty"


# ---------------------------------------------------------------------------
# New Commands - science-suite
# ---------------------------------------------------------------------------

class TestScienceSuiteCommands:
    def test_md_sim_exists(self):
        assert (SCIENCE / "skills/md-sim/SKILL.md").exists()

    def test_benchmark_exists(self):
        assert (SCIENCE / "skills/benchmark/SKILL.md").exists()

    @pytest.mark.parametrize("cmd", ["md-sim", "benchmark"])
    def test_command_has_name(self, cmd):
        fm = _frontmatter(SCIENCE / f"skills/{cmd}/SKILL.md")
        assert fm.get("name") == cmd

    @pytest.mark.parametrize("cmd", ["md-sim", "benchmark"])
    def test_command_has_description(self, cmd):
        fm = _frontmatter(SCIENCE / f"skills/{cmd}/SKILL.md")
        assert fm.get("description"), f"{cmd} must have a description"

    @pytest.mark.parametrize("cmd", ["md-sim", "benchmark"])
    def test_command_has_argument_hint(self, cmd):
        fm = _frontmatter(SCIENCE / f"skills/{cmd}/SKILL.md")
        assert fm.get("argument-hint"), f"{cmd} must have an argument-hint"


# ---------------------------------------------------------------------------
# New Commands - research-suite
# ---------------------------------------------------------------------------

class TestResearchSuiteCommands:
    def test_paper_implement_exists(self):
        assert (RESEARCH / "commands/paper-implement.md").exists()

    def test_lit_review_exists(self):
        assert (RESEARCH / "skills/lit-review/SKILL.md").exists()

    def test_replicate_exists(self):
        assert (RESEARCH / "commands/replicate.md").exists()

    @pytest.mark.parametrize("cmd", ["paper-implement", "replicate"])
    def test_command_has_name(self, cmd):
        fm = _frontmatter(RESEARCH / f"commands/{cmd}.md")
        assert fm.get("name") == cmd

    @pytest.mark.parametrize("cmd", ["paper-implement", "replicate"])
    def test_command_has_description(self, cmd):
        fm = _frontmatter(RESEARCH / f"commands/{cmd}.md")
        assert fm.get("description"), f"{cmd} must have a description"

    @pytest.mark.parametrize("cmd", ["paper-implement", "replicate"])
    def test_command_has_argument_hint(self, cmd):
        fm = _frontmatter(RESEARCH / f"commands/{cmd}.md")
        assert fm.get("argument-hint"), f"{cmd} must have an argument-hint"

    @pytest.mark.parametrize("field", ["name", "description", "argument-hint"])
    def test_lit_review_skill_frontmatter(self, field):
        fm = _frontmatter(RESEARCH / "skills/lit-review/SKILL.md")
        assert fm.get(field), f"lit-review must have {field}"
        if field == "name":
            assert fm["name"] == "lit-review"


# ---------------------------------------------------------------------------
# Plugin Manifest (plugin.json) Changes
# ---------------------------------------------------------------------------

class TestManifests:
    @pytest.mark.parametrize("suite_dir", [
        DEV_SUITE, RESEARCH, SCIENCE
    ], ids=["dev-suite", "research-suite", "science-suite"])
    def test_version_is_351(self, suite_dir):
        plugin = _plugin_json(suite_dir)
        assert plugin["version"] == EXPECTED_VERSION, \
            f"{suite_dir.name} version must be {EXPECTED_VERSION}, got {plugin['version']}"

    def test_science_suite_has_md_sim_command(self):
        plugin = _plugin_json(SCIENCE)
        assert "./skills/md-sim" in plugin.get("skills", [])

    def test_science_suite_has_benchmark_command(self):
        plugin = _plugin_json(SCIENCE)
        assert "./skills/benchmark" in plugin.get("skills", [])

    def test_research_suite_has_paper_implement(self):
        plugin = _plugin_json(RESEARCH)
        assert "./commands/paper-implement.md" in plugin.get("commands", [])

    def test_research_suite_has_lit_review(self):
        plugin = _plugin_json(RESEARCH)
        assert "./skills/lit-review" in plugin.get("skills", [])

    def test_research_suite_has_replicate(self):
        plugin = _plugin_json(RESEARCH)
        assert "./commands/replicate.md" in plugin.get("commands", [])

    def test_science_suite_agent_pinn_engineer_registered(self):
        plugin = _plugin_json(SCIENCE)
        assert "./agents/pinn-engineer.md" in plugin.get("agents", [])

    def test_science_suite_agent_sci_workflow_registered(self):
        plugin = _plugin_json(SCIENCE)
        assert "./agents/sci-workflow-engineer.md" in plugin.get("agents", [])



# ---------------------------------------------------------------------------
# Infrastructure
# ---------------------------------------------------------------------------

class TestInfrastructure:
    def test_claudeignore_exists(self):
        assert (REPO / ".claudeignore").exists(), \
            ".claudeignore must exist at repo root"

    def test_claudeignore_has_graphify_out(self):
        p = REPO / ".claudeignore"
        assert p.exists(), ".claudeignore missing"
        assert "graphify-out/" in p.read_text()

    def test_claudeignore_has_pycache(self):
        p = REPO / ".claudeignore"
        assert p.exists(), ".claudeignore missing"
        assert "__pycache__" in p.read_text()
