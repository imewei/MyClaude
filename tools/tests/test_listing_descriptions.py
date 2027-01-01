"""Listed descriptions are the routing surface: keep them short, about triggers, and owned."""

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
BASELINE_CHARS = {"science-suite": 15538, "research-suite": 4911, "dev-suite": 13608}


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
        if frontmatter(path).get("disable-model-invocation") is True:
            continue  # user-invoked: never listed, so never matched
        description = frontmatter(path)["description"]
        assert not re.search("Meta-orchestrator|Routes to", description), path.parent.name
        if path.parent.name != "daily-research-journal":
            # the herdr and jev skills use plugin-dev's third-person form; a label of at most 25 characters
            # may come first, because with many plugins the listing shows only about that much
            assert re.match(r"([^.]{1,24}\. )?(Use when|This skill should be used)", description), path.parent.name


@pytest.mark.parametrize("suite", BASELINE_CHARS)
def test_agent_descriptions_say_when(suite):
    for path in (ROOT / "plugins" / suite / "agents").glob("*.md"):
        # /review-pr's own passes say "only as one of ...": they must not be picked for anything else
        assert frontmatter(path)["description"].startswith(("Use this agent when", "Use this agent only as")), path.stem


def test_science_hub_presents_itself_as_the_fallback():
    path = ROOT / "plugins/science-suite/skills/science-hub/SKILL.md"
    assert "fallback" in frontmatter(path)["description"].lower()


def test_fallback_hub_sends_md_to_its_owner():
    base = ROOT / "plugins/science-suite/skills/science-hub"
    text = (base / "SKILL.md").read_text() + (base / "references/research-focus.md").read_text()
    md = r"(?i:trajectory|GROMACS)"
    branches = re.findall(rf"\+-- [^\n]*{md}[^\n]*\n[| ]*--> ([^\n]+)", text)
    branches = [b for b in branches if not b.endswith(":md-sim")]  # running one is the workflow's job
    rows = [line for line in text.splitlines() if re.match(r"\| \S.*\|$", line) and re.search(md, line)]
    assert len(branches) == 2 and rows
    assert all("advanced-simulations" in target for target in branches + rows)
    assert "](../advanced-simulations/SKILL.md)" in text


def test_fallback_hub_can_reach_the_md_run_workflow():
    text = (ROOT / "plugins/science-suite/skills/science-hub/SKILL.md").read_text()
    tree = text[text.index("## Routing Decision Tree") :]
    assert re.search(r"--> science-suite:md-sim(?![\w-])", tree)


def test_fallback_hub_claims_only_what_each_target_does():
    text = (ROOT / "plugins/science-suite/skills/science-hub/SKILL.md").read_text()
    run = re.search(r"\+-- (Run one [^\n]*)", text)
    assert run and all(word in run[1] for word in ("GROMACS", "OpenMM", "Lennard-Jones", "shear", "network", "aging"))
    entry = next(line for line in text.splitlines() if line.startswith("- [Research & Domains]"))
    assert "control" not in entry and "signal" not in entry



def test_delegated_serialization_has_a_branch_in_the_owning_hub():
    """machine-learning hands serialization to ml-deployment, which has to route it on."""
    text = (ROOT / "plugins/science-suite/skills/ml-deployment/SKILL.md").read_text()
    tree = text[text.index("## Routing Decision Tree") :].split("```")[1]
    assert re.search(r"(?i)serializ[^\n]*\n[| ]*--> science-suite:ml-engineering-production", tree)


@pytest.mark.parametrize(
    ("topic", "leaf"),
    [
        ("serializ", "ml-engineering-production"),
        ("scaling", "ml-engineering-production"),
        ("high-performance", "ml-engineering-production"),
        ("reproduc", "ml-pipeline-workflow"),
    ],
)
def test_delegated_ml_topics_are_handed_off_and_routed(topic, leaf):
    """What machine-learning hands to ml-deployment keeps a named route to its leaf."""
    skills = ROOT / "plugins/science-suite/skills"
    trees = [
        (skills / hub / "SKILL.md").read_text().split("## Routing Decision Tree")[1].split("```")[1]
        for hub in ("machine-learning", "ml-deployment")
    ]
    assert topic in trees[0].lower()
    assert re.search(rf"(?i){topic}[^\n]*\n[| ]*--> science-suite:{leaf}", trees[1])


def test_deployment_redirect_keeps_its_own_federated_training():
    """The redirect must not send away the federated or pipeline training this hub owns."""
    text = (ROOT / "plugins/science-suite/skills/ml-deployment/SKILL.md").read_text()
    description = re.search(r'^description: "(.*)"$', text, re.MULTILINE)[1]
    assert "federated learning across data owners" in description
    assert "automated training and retraining" in description
    redirect = description.split("federated learning across data owners.")[1]
    assert redirect.strip() == "To design or tune a model use deep-learning or machine-learning."


def test_deployment_description_claims_every_branch_of_its_tree():
    """Each leaf the hub routes to is visible in the listing, so no branch reads as out of scope."""
    text = (ROOT / "plugins/science-suite/skills/ml-deployment/SKILL.md").read_text()
    description = re.search(r'^description: "(.*)"$', text, re.MULTILINE)[1]
    claims = {
        "model-deployment-serving": "serving",
        "model-optimization-deployment": "quantization",
        "ml-engineering-production": "production ML engineering (serialization",
        "ml-pipeline-workflow": "automated training and retraining",
        "devops-ml-infrastructure": "cloud infrastructure",
        "federated-learning": "federated learning",
    }
    tree = text.split("## Routing Decision Tree")[1].split("```")[1]
    assert set(re.findall(r"--> science-suite:([a-z-]+)", tree)) == set(claims)
    assert [c for c in claims.values() if c not in description] == []


def test_jax_pro_keeps_its_own_production_deployment():
    """jax-core-programming puts production deployment on jax-pro, so only serving and MLOps leave."""
    text = (ROOT / "plugins/science-suite/agents/jax-pro.md").read_text()
    assert "production deployment |" in text
    assert "for serving or MLOps ml-expert." in frontmatter(
        ROOT / "plugins/science-suite/agents/jax-pro.md"
    )["description"]
