"""Listed descriptions are the routing surface: keep them short, about triggers, and owned."""

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
BASELINE_CHARS = {"science-suite": 15538, "research-suite": 4911}


def frontmatter(path):
    match = re.match(r"---\n(.*?)\n---", path.read_text(), re.DOTALL)
    assert match, path
    return yaml.safe_load(match.group(1))


def registered(suite):
    manifest = json.loads((ROOT / "plugins" / suite / ".claude-plugin/plugin.json").read_text())
    return [ROOT / "plugins" / suite / "skills" / Path(ref).name / "SKILL.md" for ref in manifest["skills"]]


@pytest.mark.parametrize("suite", BASELINE_CHARS)
def test_listing_does_not_grow(suite):
    base = ROOT / "plugins" / suite
    paths = [*base.glob("skills/*/SKILL.md"), *base.glob("commands/*.md")]
    listed = [d for d in map(frontmatter, paths) if d.get("disable-model-invocation") is not True]
    assert sum(len(str(d["description"])) for d in listed) <= BASELINE_CHARS[suite]


@pytest.mark.parametrize("suite", BASELINE_CHARS)
def test_descriptions_say_when_not_how(suite):
    for path in registered(suite):
        description = frontmatter(path)["description"]
        assert not re.search("Meta-orchestrator|Routes to", description), path.parent.name
        if path.parent.name != "daily-research-journal":
            assert description.startswith("Use when"), path.parent.name


@pytest.mark.parametrize("suite", BASELINE_CHARS)
def test_agent_descriptions_say_when(suite):
    for path in (ROOT / "plugins" / suite / "agents").glob("*.md"):
        assert frontmatter(path)["description"].startswith("Use this agent when"), path.stem


def test_science_hub_presents_itself_as_the_fallback():
    path = ROOT / "plugins/science-suite/skills/science-hub/SKILL.md"
    assert "fallback" in frontmatter(path)["description"].lower()


def test_fallback_hub_sends_md_to_its_owner():
    base = ROOT / "plugins/science-suite/skills/science-hub"
    text = (base / "SKILL.md").read_text() + (base / "references/research-focus.md").read_text()
    md = r"(?i:trajectory|GROMACS)"
    branches = re.findall(rf"\+-- [^\n]*{md}[^\n]*\n[| ]*--> ([^\n]+)", text)
    rows = [line for line in text.splitlines() if re.match(r"\| \S.*\|$", line) and re.search(md, line)]
    assert len(branches) == 2 and rows
    assert all("advanced-simulations" in target for target in branches + rows)
    assert "](../advanced-simulations/SKILL.md)" in text


@pytest.mark.parametrize("hub", ["science-hub", "advanced-simulations"])
def test_md_routers_can_reach_the_run_workflow(hub):
    text = (ROOT / "plugins/science-suite/skills" / hub / "SKILL.md").read_text()
    tree = text[text.index("## Routing Decision Tree") :]
    assert re.search(r"--> science-suite:md-sim(?![\w-])", tree)

