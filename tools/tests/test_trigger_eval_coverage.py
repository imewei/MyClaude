import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SUITES = ("science-suite", "research-suite")
USER_ONLY = {"daily-research-journal"}
CROSS_DOMAIN = "science-hub-cross-domain"
MIN_NEGATIVES = {"science-suite": 4, "research-suite": 2}
# cases that pass only by reading one sub-skill
LEAF_ONLY = {
    "gisaxs-dwba-fitting": "gisaxs-dwba-fitting",
    "parameter-identifiability": "parameter-identifiability",
    "reach-msd": "trajectory-analysis",
    "reach-physical-learning": "physical-learning-systems",
    "reach-quantize": "model-optimization-deployment",
    "reach-two-time": "correlation-experimental-data",
    "rheo-xpcs": "rheo-xpcs",
}


def cases(suite):
    paths = sorted((ROOT / "plugins" / suite / "evals/triggers").glob("*/case.yaml"))
    return [yaml.safe_load(p.read_text()) for p in paths]


def registered(suite):
    manifest = json.loads((ROOT / "plugins" / suite / ".claude-plugin/plugin.json").read_text())
    return {Path(ref).name for ref in manifest["skills"]} - USER_ONLY


def accepts(case, tool, tool_input):
    """True if a positive grader in this case accepts one such tool call."""
    body = json.dumps(tool_input, separators=(",", ":"))
    for g in case["graders"]:
        if g.get("max") == 0:
            continue
        if g["type"] == "regex" and re.search(g["pattern"], f'"name":"{tool}","input":{body}'):
            return True
        if g["type"] == "tool_used" and g["tool"] == tool and re.search(g["input_match"], body):
            return True
    return False


@pytest.mark.parametrize("suite", SUITES)
def test_every_registered_skill_has_a_case(suite):
    missing = [
        s
        for s in sorted(registered(suite))
        if not any(
            accepts(c, "Skill", {"skill": f"{suite}:{s}"})
            or accepts(c, "Read", {"file_path": f"/p/skills/{s}/SKILL.md"})
            for c in cases(suite)
        )
    ]
    assert missing == []


@pytest.mark.parametrize("suite", SUITES)
def test_every_agent_has_a_dispatch_case(suite):
    missing = [
        a.stem
        for a in sorted((ROOT / "plugins" / suite / "agents").glob("*.md"))
        if not any(accepts(c, "Agent", {"subagent_type": f"{suite}:{a.stem}"}) for c in cases(suite))
    ]
    assert missing == []


def test_science_hub_alone_passes_only_the_cross_domain_case():
    lenient = [
        c["name"]
        for c in cases("science-suite")
        if c["name"] != CROSS_DOMAIN
        and accepts(c, "Skill", {"skill": "science-suite:science-hub"})
    ]
    assert lenient == []


@pytest.mark.parametrize("suite", SUITES)
def test_negative_cases_forbid_any_skill_or_agent(suite):
    negative = [c for c in cases(suite) if c["name"].startswith("no-fire-")]
    assert len(negative) >= MIN_NEGATIVES[suite]
    for case in negative:
        forbidden = {g["tool"] for g in case["graders"] if g.get("max") == 0}
        assert forbidden >= {"Skill", "Agent", "Task", "Read"}, case["name"]


@pytest.mark.parametrize("suite", SUITES)
def test_graders_read_one_field_of_one_tool_call(suite):
    """A backup file, or a path named after a different Read call, is not a read of the skill."""
    skills = [p.name for p in (ROOT / "plugins" / suite / "skills").iterdir()]
    loose = []
    for case in cases(suite):
        for g in (g for g in case["graders"] if g["type"] == "regex"):
            for skill in skills:
                path = f"/p/skills/{skill}/SKILL.md"
                stray = f'"name":"Read","input":{{"file_path":"/p/{skill}/SKILL.md"}}'
                backup = f'"name":"Read","input":{{"file_path":"{path}.bak"}}'
                later = f'"name":"Read","input":{{"file_path":"/p/a.md"}},"x":{{"file_path":"{path}"}}'
                if any(re.search(g["pattern"], line) for line in (backup, later, stray)):
                    loose.append((case["name"], skill))
    assert loose == []


def forbids(case, tool, tool_input):
    body = json.dumps(tool_input, separators=(",", ":"))
    return any(
        g.get("max") == 0 and g["tool"] == tool and re.search(g["input_match"], body)
        for g in case["graders"]
    )


@pytest.mark.parametrize("suite", SUITES)
def test_agent_cases_fail_when_another_specialist_is_also_dispatched(suite):
    agents = [a.stem for a in (ROOT / "plugins" / suite / "agents").glob("*.md")]
    for case in (c for c in cases(suite) if c["name"].startswith("agent-")):
        wanted = case["name"].removeprefix("agent-")
        for tool in ("Agent", "Task"):
            for other in agents:
                call = {"subagent_type": f"{suite}:{other}"}
                assert forbids(case, tool, call) == (other != wanted), (case["name"], tool, other)
            assert not forbids(case, tool, {"subagent_type": "Explore"}), case["name"]


@pytest.mark.parametrize(("name", "leaf"), LEAF_ONLY.items())
def test_leaf_only_cases_accept_their_leaf(name, leaf):
    case = next(c for c in cases("science-suite") if c["name"] == name)
    assert accepts(case, "Read", {"file_path": f"/p/skills/{leaf}/SKILL.md"})


def skill_event(skill):
    return f'"name":"Skill","input":{{"skill":"{skill}"}}'


def passes(case, trace):
    return any(re.search(g["pattern"], trace) for g in case["graders"] if g["type"] == "regex")


@pytest.mark.parametrize("suite", SUITES)
def test_a_wrong_hub_picked_first_fails_the_case(suite):
    hubs = sorted(registered(suite) - {"science-hub"})
    for case in cases(suite):
        allowed = [h for h in hubs if accepts(case, "Skill", {"skill": f"{suite}:{h}"})]
        if not allowed:
            continue
        right = skill_event(f"{suite}:{allowed[0]}")
        wrong = skill_event(f"{suite}:{next(h for h in hubs if h not in allowed)}")
        assert passes(case, f"first line\n{right}\n{wrong}"), case["name"]
        assert not passes(case, f"first line\n{wrong}\n{right}"), case["name"]
        if suite == "science-suite":
            assert passes(case, f"{skill_event('science-suite:science-hub')}\n{right}"), case["name"]


@pytest.mark.parametrize("suite", SUITES)
def test_each_agent_case_accepts_its_own_agent(suite):
    for case in (c for c in cases(suite) if c["name"].startswith("agent-")):
        call = {"subagent_type": f"{suite}:{case['name'].removeprefix('agent-')}"}
        assert accepts(case, "Agent", call) and accepts(case, "Task", call), case["name"]


@pytest.mark.parametrize("suite", SUITES)
def test_negative_cases_reject_a_skill_file_read_only(suite):
    for case in (c for c in cases(suite) if c["name"].startswith("no-fire-")):
        path = f"/p/{suite}/skills/x/SKILL.md"
        assert forbids(case, "Read", {"file_path": path}), case["name"]
        assert not forbids(case, "Read", {"file_path": path + ".bak"}), case["name"]
