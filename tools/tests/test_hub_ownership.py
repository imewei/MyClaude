import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REMOVED = ("deep-learning-hub", "statistical-physics-hub")


def shipped_files():
    for path in sorted((ROOT / "plugins").rglob("*")):
        rel = path.relative_to(ROOT).as_posix()
        # eval graders and recorded calibration runs name what existed then
        recorded = "/evals/" in rel or "/references/experiments/" in rel or "calibration-raw" in rel
        if path.suffix in {".md", ".py", ".json"} and not recorded:
            yield rel, path.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", REMOVED)
def test_nothing_shipped_names_a_removed_hub(name):
    assert [rel for rel, text in shipped_files() if name in text] == []


OWNERS = {
    "advanced-simulations": "md-simulation-setup ml-force-fields trajectory-analysis multiscale-modeling",
    "bayesian-inference": "parameter-identifiability bayesian-ude-workflow bayesian-pinn point-processes",
    "sciml-and-diffeq": "neural-pde",
    "nonlinear-dynamics": "bifurcation-analysis equation-discovery",
    "statistical-physics": "glass-and-collective-dynamics physical-learning-systems extreme-value-statistics",
    "science-hub": "correlation-analysis",
    "deep-learning": "advanced-ml-systems",
    "ml-deployment": "model-optimization-deployment model-deployment-serving ml-engineering-production "
    "ml-pipeline-workflow devops-ml-infrastructure",
    "jax-computing": "jax-optimization-pro",
    "julia-language": "ecosystem-selection",
    "ml-and-data-science": "data-wrangling-communication statistical-analysis",
    "parallel-computing": "gpu-acceleration",
    "simulation-and-hpc": "numerical-methods-implementation",
}
CORRELATION_CLUSTER = [
    "correlation-experimental-data",
    "correlation-math-foundations",
    "correlation-physical-systems",
    "correlation-computational-methods",
    "saxs-waxs-reduction",
    "rheo-xpcs",
    "gisaxs-dwba-fitting",
]
SKILLS = ROOT / "plugins/science-suite/skills"


def linking_hubs(sub):
    manifest = json.loads((ROOT / "plugins/science-suite/.claude-plugin/plugin.json").read_text())
    hubs = {Path(ref).name for ref in manifest["skills"]}
    return {h for h in hubs if f"](../{sub}/SKILL.md)" in (SKILLS / h / "SKILL.md").read_text()}


@pytest.mark.parametrize(
    ("sub", "owner"), [(s, o) for o, subs in OWNERS.items() for s in subs.split()]
)
def test_only_the_owner_links_a_shared_sub_skill(sub, owner):
    assert linking_hubs(sub) == {owner}


@pytest.mark.parametrize("sub", CORRELATION_CLUSTER)
def test_correlation_cluster_has_one_router(sub):
    assert linking_hubs(sub) == set()
    assert f"](../{sub}/SKILL.md)" in (SKILLS / "correlation-analysis/SKILL.md").read_text()


@pytest.mark.parametrize("suite", ["science-suite", "research-suite"])
def test_every_sub_skill_is_still_named_somewhere(suite):
    base = ROOT / "plugins" / suite
    docs = {p: p.read_text() for p in base.rglob("*.md") if p.name != "README.md"}
    orphans = [
        skill.name
        for skill in sorted((base / "skills").iterdir())
        if not skill.name.startswith(("_", "."))  # local tool folders such as .claude are not skills
        and not any(
            re.search(rf"(?<![\w-]){re.escape(skill.name)}(?![\w-])", text)
            for p, text in docs.items()
            if skill not in p.parents
        )
    ]
    assert orphans == []


# `hub`: `sub`, `hub` → sub: `sub`, or hub (sub, sub)
PAIR = re.compile(
    r"([a-z][\w-]+)`{0,2}\s*(?::|→\s*sub:|\()\s*"
    r"((?:`{0,2}[a-z][\w-]+`{0,2}(?:\s*\([^)]*\))?(?:,\s*)?)+)"
)


def test_written_hub_paths_name_the_owner():
    """A reader told to open a hub for a sub-skill is sent to the hub that owns it."""
    owner = {sub: hub for hub, subs in OWNERS.items() for sub in subs.split()}
    docs = [(p.relative_to(ROOT).as_posix(), p.read_text(encoding="utf-8")) for p in (ROOT / "docs").rglob("*.rst")]
    wrong = []
    for rel, text in [*shipped_files(), *docs]:
        if not rel.endswith((".md", ".rst")):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            for hub, subs in PAIR.findall(line):
                if hub in OWNERS:
                    wrong += [(rel, number, hub, s) for s in re.findall(r"[a-z][\w-]+", subs) if owner.get(s, hub) != hub]
            if rel.endswith("/SKILL.md") and line.startswith("Hub: "):
                sub = rel.split("/")[-2]
                if sub in owner and f":{owner[sub]}`" not in line:
                    wrong.append((rel, number, "footer", sub))
    assert wrong == []


READ_FIRST = "before looking for inputs or answering.**"


def routers():
    """Registered hubs, and the slash-only sub-hubs they hand off to, whose tree selects a slash-only sub-skill."""
    for suite, sub_hubs in {
        "science-suite": ["correlation-analysis"], "research-suite": ["research-practice"], "dev-suite": [],
    }.items():
        base = ROOT / "plugins" / suite
        manifest = json.loads((base / ".claude-plugin/plugin.json").read_text())
        slash_only = {
            p.parent.name for p in base.glob("skills/*/SKILL.md") if "\ndisable-model-invocation: true\n" in p.read_text()
        }
        for name in [*(Path(ref).name for ref in manifest["skills"]), *sub_hubs]:
            path = base / "skills" / name / "SKILL.md"
            tree = re.search(r"^## [^\n]*Decision Tree\n(.*?)(?=^## |\Z)", path.read_text(), re.DOTALL | re.MULTILINE)
            if tree and slash_only & set(re.findall(r"[a-z0-9-]+", tree.group(1))):
                yield path


def test_every_router_says_to_read_the_selected_sub_skill_first():
    paths = list(routers())
    assert len(paths) >= 29
    assert [p.parent.name for p in paths if READ_FIRST not in p.read_text()] == []


def test_agents_that_compute_statistics_know_the_statistics_skill():
    """A subagent starts with its own prompt only, so the skill has to be named there."""
    agents = ["science-suite/agents/" + a for a in ("jax-pro", "julia-pro", "ml-expert", "statistical-physicist")]
    agents.append("research-suite/agents/research-expert")
    missing = [a for a in agents if "`statistical-analysis`" not in (ROOT / "plugins" / f"{a}.md").read_text()]
    assert missing == []
