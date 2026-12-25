"""Cross-suite invariant tests.

Validates constraints that span all plugin suites:
- Version sync across manifests
- Agent model tier validity
- Hub skill routing tree structure
- Sub-skill orphan reachability
- Registered command count
- Hook script syntax validity
"""

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml  # type: ignore

REPO_ROOT = Path(__file__).parent.parent.parent
PLUGINS_ROOT = REPO_ROOT / "plugins"
SUITES = ["dev-suite", "research-suite", "science-suite"]

VALID_MODEL_TIERS = {"opus", "sonnet", "haiku", "inherit"}

# Expected registered command counts per CLAUDE.md
EXPECTED_REGISTERED_COMMANDS = {
    "dev-suite": 9,
    "research-suite": 2,
    "science-suite": 2,
}


def load_frontmatter(file_path: Path) -> dict | None:
    """Extract and parse YAML frontmatter from a markdown file."""
    content = file_path.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---", content, re.DOTALL)
    if match:
        try:
            return yaml.safe_load(match.group(1))
        except yaml.YAMLError:
            return None
    return None


def load_plugin_json(suite: str) -> dict:
    """Load a suite's plugin.json."""
    path = PLUGINS_ROOT / suite / ".claude-plugin" / "plugin.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --- Version Sync ---


class TestVersionSync:
    """All plugin.json files must declare the same version string."""

    def test_all_plugin_json_versions_match(self):
        versions = {}
        for suite in SUITES:
            data = load_plugin_json(suite)
            versions[suite] = data.get("version", "MISSING")

        unique_versions = set(versions.values())
        assert len(unique_versions) == 1, (
            f"Version mismatch across suites: {versions}"
        )
        assert "MISSING" not in unique_versions, (
            f"Suite missing version field: {versions}"
        )


# --- Agent Model Tier ---


class TestAgentModelTier:
    """Agent model field must be a valid tier value."""

    @pytest.mark.parametrize("suite", ["dev-suite", "research-suite", "science-suite"])
    def test_agent_model_field_is_valid_tier(self, suite: str):
        agents_dir = PLUGINS_ROOT / suite / "agents"
        if not agents_dir.exists():
            pytest.skip(f"{suite} has no agents directory")

        broken_yaml = []
        invalid = []
        for agent_file in agents_dir.glob("*.md"):
            fm = load_frontmatter(agent_file)
            if fm is None:
                broken_yaml.append(agent_file.name)
                continue
            model = fm.get("model")
            if model is not None and model not in VALID_MODEL_TIERS:
                invalid.append(f"{agent_file.name}: model='{model}'")

        assert not broken_yaml, (
            f"{suite} agents with broken YAML frontmatter: {broken_yaml}"
        )
        assert not invalid, (
            f"{suite} agents with invalid model tier: {invalid}"
        )


# --- Hub Skill Routing Tree ---


def _is_hub_skill(skill_md: Path) -> bool:
    """A hub skill routes to sub-skills via ``../`` relative links."""
    if not skill_md.exists():
        return False
    content = skill_md.read_text(encoding="utf-8")
    return "../" in content


class TestHubRoutingTree:
    """Hub skills must contain a Routing Decision Tree code block and Checklist."""

    @pytest.mark.parametrize("suite", SUITES)
    def test_hub_skills_have_routing_decision_tree(self, suite: str):
        data = load_plugin_json(suite)
        skills = data.get("skills", [])
        if not skills:
            pytest.skip(f"{suite} has no registered skills")

        missing_tree = []
        for skill_ref in skills:
            # skill_ref is a path like "./skills/backend-patterns"
            skill_path = skill_ref if isinstance(skill_ref, str) else skill_ref.get("name", "")
            skill_md = PLUGINS_ROOT / suite / skill_path / "SKILL.md"
            if not _is_hub_skill(skill_md):
                continue

            content = skill_md.read_text(encoding="utf-8")
            has_routing = "## Routing Decision Tree" in content or "## Routing" in content
            has_code_block = False
            if has_routing:
                parts = content.split("## Routing", 1)
                if len(parts) > 1:
                    has_code_block = "```" in parts[1]

            if not (has_routing and has_code_block):
                missing_tree.append(skill_path)

        assert not missing_tree, (
            f"{suite} hub skills missing Routing Decision Tree code block: {missing_tree}"
        )

    @pytest.mark.parametrize("suite", SUITES)
    def test_hub_skills_have_checklist(self, suite: str):
        data = load_plugin_json(suite)
        skills = data.get("skills", [])
        if not skills:
            pytest.skip(f"{suite} has no registered skills")

        missing_checklist = []
        for skill_ref in skills:
            skill_path = skill_ref if isinstance(skill_ref, str) else skill_ref.get("name", "")
            skill_md = PLUGINS_ROOT / suite / skill_path / "SKILL.md"
            # research-spark is a staged pipeline: its workspace_check.py gates each stage.
            if not _is_hub_skill(skill_md) or skill_md.parent.name == "research-spark":
                continue

            content = skill_md.read_text(encoding="utf-8")
            if "## Checklist" not in content:
                missing_checklist.append(skill_path)

        assert not missing_checklist, (
            f"{suite} hub skills missing Checklist section: {missing_checklist}"
        )


# --- Sub-skill Orphan Reachability ---


class TestSubSkillReachability:
    """Every sub-skill directory must be referenced by at least one hub."""

    @pytest.mark.parametrize("suite", SUITES)
    def test_no_orphan_sub_skills(self, suite: str):
        skills_dir = PLUGINS_ROOT / suite / "skills"
        if not skills_dir.exists():
            pytest.skip(f"{suite} has no skills directory")

        data = load_plugin_json(suite)
        hub_refs = data.get("skills", [])
        hub_names = set()
        for ref in hub_refs:
            name = ref if isinstance(ref, str) else ref.get("name", "")
            # Extract just the directory name from path like "./skills/foo"
            hub_names.add(Path(name).name)

        # Transitively collect all references reachable from registered hubs.
        # Handles multi-level chains: meta-router → hub → sub-skill.
        referenced_skills: set = set(hub_names)
        frontier = set(hub_names)
        while frontier:
            next_frontier: set = set()
            for skill_name in frontier:
                skill_md = skills_dir / skill_name / "SKILL.md"
                if not skill_md.exists():
                    continue
                content = skill_md.read_text(encoding="utf-8")
                refs = re.findall(r"\.\./([^/]+)/SKILL\.md", content)
                for r in refs:
                    if r not in referenced_skills:
                        referenced_skills.add(r)
                        next_frontier.add(r)
            frontier = next_frontier

        # All skill dirs on disk
        all_skill_dirs = {
            d.name
            for d in skills_dir.iterdir()
            if d.is_dir() and not d.name.startswith("_") and (d / "SKILL.md").exists()
        }

        orphans = all_skill_dirs - referenced_skills
        assert not orphans, (
            f"{suite} has orphan sub-skills not referenced by any hub: {sorted(orphans)}"
        )


# --- Registered Command Count ---


class TestCommandRegistration:
    """Registered command counts must match documented expectations."""

    @pytest.mark.parametrize("suite", SUITES)
    def test_registered_command_count(self, suite: str):
        data = load_plugin_json(suite)
        commands = data.get("commands", [])
        expected = EXPECTED_REGISTERED_COMMANDS[suite]
        assert len(commands) == expected, (
            f"{suite}: expected {expected} registered commands, got {len(commands)}. "
            f"Check if a skill-invoked command was accidentally registered."
        )


# --- Hook Script Syntax ---


class TestHookScriptSyntax:
    """All hook Python scripts must parse without syntax errors."""

    @pytest.mark.parametrize("suite", SUITES)
    def test_hook_scripts_parse(self, suite: str):
        hooks_dir = PLUGINS_ROOT / suite / "hooks"
        if not hooks_dir.exists():
            pytest.skip(f"{suite} has no hooks directory")

        syntax_errors = []
        for script in hooks_dir.glob("*.py"):
            try:
                source = script.read_text(encoding="utf-8")
                ast.parse(source, filename=str(script))
            except SyntaxError as e:
                syntax_errors.append(f"{script.name}: {e}")

        assert not syntax_errors, (
            f"{suite} hook scripts with syntax errors: {syntax_errors}"
        )


ALL_SUITES = ["dev-suite", "research-suite", "science-suite"]


def _all_skill_names() -> set[str]:
    return {
        p.parent.name
        for suite in ALL_SUITES
        for p in (PLUGINS_ROOT / suite / "skills").rglob("SKILL.md")
    }


def _registered_skill_names() -> set[str]:
    names: set[str] = set()
    for suite in ALL_SUITES:
        data = json.loads(
            (PLUGINS_ROOT / suite / ".claude-plugin" / "plugin.json").read_text()
        )
        names |= {Path(ref).name for ref in data.get("skills", [])}
    return names


def _agent_names() -> set[str]:
    return {
        a.stem for suite in ALL_SUITES for a in (PLUGINS_ROOT / suite / "agents").glob("*.md")
    }


class TestDispatchEdgesAreDeclared:
    """Every command and agent must name where work goes next.

    Routing here is carried by prose, not by a manifest field: a command says which
    agent or hub handles it, and an agent names the skills holding the worked detail.
    Nothing else in the toolchain checks those edges, so a command that names no
    target reads as a dead end and an agent that names no skill invites rewriting from
    memory what a skill already maintains.
    """

    @pytest.mark.parametrize("suite", ALL_SUITES)
    def test_every_command_names_an_agent_or_hub(self, suite: str):
        agents = _agent_names()
        hubs = _registered_skill_names()
        orphans = []
        for command in sorted((PLUGINS_ROOT / suite / "commands").glob("*.md")):
            text = command.read_text(encoding="utf-8")
            named = any(re.search(rf"\b{re.escape(n)}\b", text) for n in agents | hubs)
            if not named:
                orphans.append(command.stem)
        assert not orphans, (
            f"{suite} commands naming no agent and no registered hub: {orphans}. "
            "Add a 'Routes to `<agent>` via `<suite>:<hub>`' line."
        )

    @pytest.mark.parametrize("suite", ALL_SUITES)
    def test_every_agent_names_at_least_one_skill(self, suite: str):
        skills = _all_skill_names()
        orphans = []
        for agent in sorted((PLUGINS_ROOT / suite / "agents").glob("*.md")):
            text = agent.read_text(encoding="utf-8")
            if not any(re.search(rf"`{re.escape(s)}`", text) for s in skills):
                orphans.append(agent.stem)
        assert not orphans, (
            f"{suite} agents naming no skill: {orphans}. Add a 'Related Skills' "
            "section pointing at the skills that carry the worked detail."
        )

    @pytest.mark.parametrize("suite", ALL_SUITES)
    def test_agent_skill_references_resolve(self, suite: str):
        """A pointer to a skill that does not exist is worse than no pointer."""
        skills = _all_skill_names()
        agents = _agent_names()
        broken = []
        for agent in sorted((PLUGINS_ROOT / suite / "agents").glob("*.md")):
            section = re.search(
                r"## Related Skills(.*?)(?=\n## |\Z)", agent.read_text(), re.DOTALL
            )
            if not section:
                continue
            for name in re.findall(r"`([a-z0-9][a-z0-9-]{3,})`", section.group(1)):
                # Backticks in these sections also wrap suite names and library
                # names (`remake`, `tick`, `freud`). Skill and agent names are
                # always hyphenated, so require a hyphen and skip the suites.
                if "-" not in name or name in ALL_SUITES:
                    continue
                if name not in skills and name not in agents:
                    broken.append(f"{agent.stem} -> {name}")
        assert not broken, f"{suite} agents pointing at non-existent skills: {broken}"


class TestPortablePaths:
    """Component markdown must not reference the repository layout.

    When a suite is installed from a marketplace its files live under
    ~/.claude/plugins/cache/<marketplace>/<suite>/<version>/, so a path like
    `plugins/science-suite/skills/x/SKILL.md` only resolves when the user's cwd is
    this repository. Claude Code substitutes `${CLAUDE_PLUGIN_ROOT}` in component
    text at load time; that is the portable form. 197 files carried repo-relative
    paths before this test existed, including the hub routing header every hub
    told the model to Read from.
    """

    @pytest.mark.parametrize("suite", ALL_SUITES)
    def test_no_repo_relative_plugin_paths(self, suite: str):
        pattern = re.compile(r"\bplugins/(?:dev|research|science)-suite/")
        offenders = []
        root = PLUGINS_ROOT / suite
        for md in [*root.glob("agents/*.md"), *root.glob("commands/*.md"), *(root / "skills").rglob("*.md")]:
            for i, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
                if pattern.search(line):
                    offenders.append(f"{md.relative_to(PLUGINS_ROOT)}:{i}")
        assert not offenders, (
            f"{suite} components with repo-relative paths (use ${{CLAUDE_PLUGIN_ROOT}}/...): "
            f"{offenders[:8]}"
        )

    @pytest.mark.parametrize("suite", ALL_SUITES)
    def test_no_absolute_home_paths(self, suite: str):
        offenders = []
        root = PLUGINS_ROOT / suite
        for md in [*root.glob("agents/*.md"), *root.glob("commands/*.md"), *(root / "skills").rglob("*.md")]:
            if "/home/" in md.read_text(encoding="utf-8"):
                offenders.append(str(md.relative_to(PLUGINS_ROOT)))
        assert not offenders, f"{suite} components with absolute home paths: {offenders}"


class TestSessionContextHygiene:
    """What loads every session. Claude Code discovers every skills/*/SKILL.md (plugin.json's
    `skills` list only adds paths) and lists each name; the listing shares a budget of about 1%
    of the context window, so every extra model-invocable skill costs tokens and crowds out hub
    descriptions. Sub-skills are reached through hubs by path and must opt out of the listing."""

    @staticmethod
    def _frontmatter_text(path: Path) -> str:
        return path.read_text(encoding="utf-8").split("\n---\n", 1)[0]

    @pytest.mark.parametrize("suite", ALL_SUITES)
    def test_all_frontmatter_parses_as_yaml(self, suite: str):
        """A plain-scalar description containing ': ' is invalid YAML and can drop the item."""
        broken = []
        for path in [*(PLUGINS_ROOT / suite).glob("skills/*/SKILL.md"), *(PLUGINS_ROOT / suite).glob("agents/*.md"), *(PLUGINS_ROOT / suite).glob("commands/*.md")]:
            try:
                data = yaml.safe_load(self._frontmatter_text(path)[4:])
            except yaml.YAMLError:
                data = None
            if not isinstance(data, dict):
                broken.append(path.relative_to(PLUGINS_ROOT).as_posix())
        assert not broken, f"unparseable frontmatter: {broken}"

    @pytest.mark.parametrize("suite", ALL_SUITES)
    def test_only_hubs_and_agent_preloads_are_model_invocable(self, suite: str):
        registered = {Path(ref).name for ref in load_plugin_json(suite).get("skills", [])}
        preloaded: set[str] = set()
        for agent in (PLUGINS_ROOT / suite).glob("agents/*.md"):
            preloaded |= set((load_frontmatter(agent) or {}).get("skills") or [])
        visible = []
        for path in (PLUGINS_ROOT / suite).glob("skills/*/SKILL.md"):
            name = path.parent.name
            data = yaml.safe_load(self._frontmatter_text(path)[4:]) or {}
            if name not in registered and name not in preloaded and data.get("disable-model-invocation") is not True:
                visible.append(name)
        assert not visible, (
            f"{suite} sub-skills missing `disable-model-invocation: true` (they would be listed "
            f"in every session): {sorted(visible)}"
        )

    @pytest.mark.parametrize("suite", ALL_SUITES)
    def test_agents_do_not_preload_skills(self, suite: str):
        """`skills:` injects each skill's full text into every new subagent instance (1k-5k tokens
        per hub). Agents name their skills and read them by path on demand instead."""
        preloading = [
            agent.name
            for agent in (PLUGINS_ROOT / suite).glob("agents/*.md")
            if (load_frontmatter(agent) or {}).get("skills")
        ]
        assert not preloading, f"{suite} agents preload skills via frontmatter: {sorted(preloading)}"


class TestTriggerRouting:
    """Skill, agent, and hub names must line up. The static routing rules live in
    tools/validation/routing_checker.py (see test_validators_on_repo.py)."""

    @pytest.mark.parametrize(
        ("skill", "agent", "hub"),
        [
            ("zarr-cloud-arrays", "python-pro", "ml-and-data-science"),
            ("zarr-cloud-arrays", "julia-pro", "ml-and-data-science"),
            ("julia-implementer", "julia-pro", "julia-language"),
        ],
    )
    def test_skill_agent_hub_links(self, skill: str, agent: str, hub: str):
        """The agent names the skill, the skill names the agent, and the hub names both."""
        def read(kind: str, name: str) -> str:
            hits = list(PLUGINS_ROOT.glob(f"*/{kind}/{name}.md" if kind == "agents" else f"*/{kind}/{name}/SKILL.md"))
            return hits[0].read_text(encoding="utf-8")

        if skill == "julia-implementer":  # an agent, linked from the agent pair and the hub
            assert "julia-implementer" in read("agents", agent)
            assert "julia-implementer" in read("skills", hub)
            return
        assert skill in read("agents", agent), f"{agent} does not name {skill}"
        assert agent in read("skills", skill), f"{skill} does not name {agent}"
        assert skill in read("skills", hub), f"{hub} does not route to {skill}"


# --- The suites behave as one marketplace ---

# Claude Code never gives these to the background subagents the suites ship.
UNUSABLE_TOOLS = {"EnterPlanMode", "ExitPlanMode", "TaskCreate", "TaskUpdate", "Agent", "Task", "AskUserQuestion"}
HAND_OFF = "You cannot start other agents. When a part belongs to one of these, say so in your reply, with what it needs, and let the"
TOP_ROUTERS = {"dev-suite": "dev-hub", "research-suite": "research-hub", "science-suite": "science-hub"}
AGENT_FILES = sorted(PLUGINS_ROOT.glob("*-suite/agents/*.md"))


def test_marketplace_and_manifest_describe_a_suite_alike():
    market = json.loads((REPO_ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    listed = {p["name"]: p["description"] for p in market["plugins"]}
    assert listed == {s: load_plugin_json(s)["description"] for s in SUITES}


@pytest.mark.parametrize("path", AGENT_FILES, ids=lambda p: p.stem)
def test_agents_list_only_tools_they_get(path):
    tools = {t.strip() for t in str((load_frontmatter(path) or {}).get("tools", "")).split(",")}
    assert not tools & UNUSABLE_TOOLS


@pytest.mark.parametrize("path", AGENT_FILES, ids=lambda p: p.stem)
def test_agents_hand_work_back_the_same_way(path):
    text = path.read_text(encoding="utf-8")
    assert "TaskCreate" not in text
    assert not re.search(r"^## Delegation", text, re.MULTILINE), "use '## Hand Off'"
    if "## Hand Off" in text:
        assert HAND_OFF in text


@pytest.mark.parametrize("path", sorted(PLUGINS_ROOT.glob("*-suite/skills/*/SKILL.md")), ids=lambda p: p.parent.name)
def test_routers_keep_one_routing_tree(path):
    text = path.read_text(encoding="utf-8")
    if "## Routing Decision Tree" in text:
        assert not re.search(r"^## (Skill Selection|Routing) Table", text, re.MULTILINE)


@pytest.mark.parametrize("suite", SUITES)
def test_top_router_names_the_other_suites(suite):
    text = (PLUGINS_ROOT / suite / "skills" / TOP_ROUTERS[suite] / "SKILL.md").read_text(encoding="utf-8")
    section = text.split("## Other Suites", 1)[1].split("\n## ", 1)[0]
    assert "not installed" in section
    named = set(re.findall(r"`/?((?:dev|research|science)-suite):([a-z-]+)`", section))
    assert {s for s, _ in named} == set(SUITES) - {suite}
    for other, name in named:
        root = PLUGINS_ROOT / other
        assert (root / "skills" / name / "SKILL.md").is_file() or (root / "commands" / f"{name}.md").is_file(), name


def test_prompt_hint_hooks_share_their_code():
    def code(suite: str) -> str:
        text = (PLUGINS_ROOT / suite / "hooks" / "user_prompt_submit.py").read_text(encoding="utf-8")
        return text[text.index("REPEAT_AFTER = ") :]

    assert code("dev-suite") == code("science-suite")


@pytest.mark.parametrize(
    ("suite", "words"), [("dev-suite", "write a Dockerfile"), ("science-suite", "fit the XPCS g2 of a gel")]
)
def test_prompt_hints_ignore_background_notifications(suite, words, tmp_path):
    def hint(prompt: str) -> str:
        done = subprocess.run(
            [sys.executable, str(PLUGINS_ROOT / suite / "hooks" / "user_prompt_submit.py")],
            input=json.dumps({"prompt": prompt, "session_id": "notify"}),
            env={**os.environ, "MYCLAUDE_HINT_DIR": str(tmp_path)},
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        assert "hook error" not in done.stderr
        return done.stdout

    note = f"<task-notification>\n<task-id>x1</task-id>\n<result>{words}</result>\n</task-notification>"
    assert "additionalContext" not in hint(note)
    assert "additionalContext" in hint(f"{note}\n{words}"), "the user's own words still count"
