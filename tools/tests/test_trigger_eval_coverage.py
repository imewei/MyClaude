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
# cases that pass only by reading one sub-skill: (leaf, hub allowed as first pick)
LEAF_ONLY = {
    "gisaxs-dwba-fitting": ("gisaxs-dwba-fitting", "science-hub"),
    "parameter-identifiability": ("parameter-identifiability", "bayesian-inference"),
    "reach-msd": ("trajectory-analysis", "advanced-simulations"),
    "reach-physical-learning": ("physical-learning-systems", "statistical-physics"),
    "reach-quantize": ("model-optimization-deployment", "ml-deployment"),
    "reach-two-time": ("correlation-computational-methods", "science-hub"),
    "rheo-xpcs": ("rheo-xpcs", "science-hub"),
}

def cases(suite):
    paths = sorted((ROOT / "plugins" / suite / "evals/triggers").glob("*/case.yaml"))
    return [yaml.safe_load(p.read_text()) for p in paths]


def registered(suite):
    manifest = json.loads((ROOT / "plugins" / suite / ".claude-plugin/plugin.json").read_text())
    return {Path(ref).name for ref in manifest["skills"]} - USER_ONLY


def passes(case, trace):
    """A case passes only when every one of its pattern graders matches."""
    patterns = [g["pattern"] for g in case["graders"] if g["type"] == "regex"]
    return bool(patterns) and all(re.search(p, trace) for p in patterns)


def accepts(case, tool, tool_input):
    """True if a trace holding this one tool call passes the case."""
    body = json.dumps(tool_input, separators=(",", ":"))
    return passes(case, f'"name":"{tool}","input":{body}')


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
        for tool, tool_input in (
            ("Skill", {"skill": f"{suite}:{min(registered(suite))}"}),
            ("Agent", {"subagent_type": f"{suite}:x"}),
            ("Task", {"subagent_type": f"{suite}:x"}),
            ("Read", {"file_path": "/p/skills/x/SKILL.md"}),
        ):
            assert forbids(case, tool, tool_input), (case["name"], tool)


@pytest.mark.parametrize("suite", SUITES)
def test_graders_read_one_field_of_one_tool_call(suite):
    """A backup file, or a path named after a different Read call, is not a read of the skill."""
    skills = [p.name for p in (ROOT / "plugins" / suite / "skills").iterdir()]
    loose = []
    for case in cases(suite):
        for skill in skills:
            path = f"/p/skills/{skill}/SKILL.md"
            stray = f'"name":"Read","input":{{"file_path":"/p/{skill}/SKILL.md"}}'
            backup = f'"name":"Read","input":{{"file_path":"{path}.bak"}}'
            later = f'"name":"Read","input":{{"file_path":"/p/a.md"}},"x":{{"file_path":"{path}"}}'
            if any(passes(case, line) for line in (backup, later, stray)):
                loose.append((case["name"], skill))
    assert loose == []


def forbids(case, tool, tool_input):
    body = json.dumps(tool_input, separators=(",", ":"))
    return any(
        g.get("max") == 0 and g["tool"] == tool and re.search(g["input_match"], body)
        for g in case["graders"]
    )


def skill_event(skill):
    return f'"name":"Skill","input":{{"skill":"{skill}"}}'


def read_event(skill):
    return f'"name":"Read","input":{{"file_path":"/p/skills/{skill}/SKILL.md"}}'


def route(suite, case):
    """(hubs allowed as first pick, sub-skill files the case accepts)."""
    skills = sorted(p.name for p in (ROOT / "plugins" / suite / "skills").iterdir())
    reads = [s for s in skills if accepts(case, "Read", {"file_path": f"/p/skills/{s}/SKILL.md"})]
    if case["name"] in LEAF_ONLY:
        return [LEAF_ONLY[case["name"]][1]], reads
    hubs = sorted(registered(suite))
    return [h for h in hubs if accepts(case, "Skill", {"skill": f"{suite}:{h}"})], reads


@pytest.mark.parametrize("suite", SUITES)
def test_the_first_hub_pick_has_to_be_an_allowed_one(suite):
    for case in cases(suite):
        allowed, reads = route(suite, case)
        if not allowed:
            continue
        # behind the top router the leaf read is itself the domain pick
        top_router_leaf = case["name"] in LEAF_ONLY and allowed == ["science-hub"]
        right = [skill_event(f"{suite}:{allowed[0]}")]
        if case["name"] in LEAF_ONLY:
            right.append(read_event(LEAF_ONLY[case["name"]][0]))
        good = "\n".join(["first line", *right])
        assert passes(case, good), case["name"]
        for hub in sorted(registered(suite) - {*allowed, "science-hub"}):
            wrong = skill_event(f"{suite}:{hub}")
            assert passes(case, f"{good}\n{wrong}"), (case["name"], hub)
            assert not passes(case, "\n".join(["first line", wrong, *right])), (case["name"], hub)
            opened = "\n".join(["first line", read_event(hub), *right])  # opening its file is a pick too
            assert not passes(case, opened), (case["name"], hub, "read")
            for right_hub in set(allowed) - ({"science-hub"} if top_router_leaf else set()):  # opened or called, a right pick scores alike
                called, read = (
                    "\n".join(["first line", pick, wrong, *right])
                    for pick in (skill_event(f"{suite}:{right_hub}"), read_event(right_hub))
                )
                assert passes(case, called) == passes(case, read), (case["name"], right_hub, hub)
        for leaf in [] if top_router_leaf else reads:
            assert not passes(case, f"{read_event(leaf)}\n{wrong}\n{right[0]}"), case["name"]
        if suite == "science-suite":
            hub = skill_event("science-suite:science-hub")
            assert passes(case, "\n".join([hub, *right])), case["name"]


@pytest.mark.parametrize("suite", SUITES)
def test_each_agent_has_its_own_case(suite):
    by_name = {c["name"]: c for c in cases(suite)}
    for agent in (a.stem for a in (ROOT / "plugins" / suite / "agents").glob("*.md")):
        case = by_name.get(f"agent-{agent}")
        assert case, agent
        call = {"subagent_type": f"{suite}:{agent}"}
        assert accepts(case, "Agent", call) and accepts(case, "Task", call), agent


@pytest.mark.parametrize("suite", SUITES)
def test_a_case_that_accepts_an_agent_forbids_the_other_specialists(suite):
    agents = [a.stem for a in (ROOT / "plugins" / suite / "agents").glob("*.md")]
    for case in cases(suite):
        wanted = [a for a in agents if accepts(case, "Agent", {"subagent_type": f"{suite}:{a}"})]
        if not wanted or route(suite, case)[0]:
            continue
        for tool in ("Agent", "Task"):
            for other in agents:
                call = {"subagent_type": f"{suite}:{other}"}
                assert forbids(case, tool, call) == (other not in wanted), (case["name"], tool, other)
            assert not forbids(case, tool, {"subagent_type": "Explore"}), case["name"]


@pytest.mark.parametrize("suite", SUITES)
def test_negative_cases_reject_a_skill_file_read_only(suite):
    for case in (c for c in cases(suite) if c["name"].startswith("no-fire-")):
        path = f"/p/{suite}/skills/x/SKILL.md"
        assert forbids(case, "Read", {"file_path": path}), case["name"]
        assert not forbids(case, "Read", {"file_path": path + ".bak"}), case["name"]


@pytest.mark.parametrize("suite", SUITES)
def test_the_first_pick_ignores_built_ins_and_a_subagents_later_calls(suite):
    agents = [a.stem for a in (ROOT / "plugins" / suite / "agents").glob("*.md")]
    for case in cases(suite):
        allowed, _ = route(suite, case)
        if not allowed:
            continue
        right = [skill_event(f"{suite}:{allowed[0]}")]
        if case["name"] in LEAF_ONLY:
            right.append(read_event(LEAF_ONLY[case["name"]][0]))
        assert passes(case, "\n".join([skill_event("dataviz"), *right])), case["name"]
        other = next(h for h in sorted(registered(suite)) if h not in [*allowed, "science-hub"])
        for agent in agents:
            call = f'"name":"Agent","input":{{"subagent_type":"{suite}:{agent}"}}'
            if passes(case, call):
                assert passes(case, f"{call}\n{skill_event(f'{suite}:{other}')}"), case["name"]


def agent_event(suite, agent):
    return f'"name":"Agent","input":{{"subagent_type":"{suite}:{agent}"}}'


@pytest.mark.parametrize("suite", SUITES)
def test_a_wrong_pick_by_bare_name_fails_the_case(suite):
    for case in cases(suite):
        allowed, _ = route(suite, case)
        if not allowed:
            continue
        other = next(h for h in sorted(registered(suite)) if h not in [*allowed, "science-hub"])
        right = [skill_event(f"{suite}:{allowed[0]}")]
        if case["name"] in LEAF_ONLY:
            right.append(read_event(LEAF_ONLY[case["name"]][0]))
        assert not passes(case, "\n".join([skill_event(other), *right])), case["name"]


@pytest.mark.parametrize(
    "name", [n for n, (_, hub) in LEAF_ONLY.items() if hub == "science-hub"]
)
def test_science_hub_does_not_hide_a_wrong_hub(name):
    case = next(c for c in cases("science-suite") if c["name"] == name)
    leaf = read_event(LEAF_ONLY[name][0])
    trace = [
        skill_event("science-suite:science-hub"),
        skill_event("science-suite:statistical-physics"),
        leaf,
    ]
    assert not passes(case, "\n".join(trace))
    assert passes(case, "\n".join([trace[0], leaf]))


@pytest.mark.parametrize("suite", SUITES)
def test_a_case_accepting_skills_and_an_agent_allows_a_later_hand_off(suite):
    agents = [a.stem for a in (ROOT / "plugins" / suite / "agents").glob("*.md")]
    for case in cases(suite):
        allowed, _ = route(suite, case)
        wanted = [a for a in agents if passes(case, agent_event(suite, a))]
        if not (allowed and wanted):
            continue
        hub = skill_event(f"{suite}:{allowed[0]}")
        for agent in agents:
            assert passes(case, f"{hub}\n{agent_event(suite, agent)}"), (case["name"], agent)
            if agent not in wanted:
                first = f"{agent_event(suite, agent)}\n{agent_event(suite, wanted[0])}"
                assert not passes(case, first), (case["name"], agent)
                assert not forbids(case, "Agent", {"subagent_type": f"{suite}:{agent}"}), agent


@pytest.mark.parametrize("suite", SUITES)
def test_a_bare_command_name_counts_as_a_wrong_pick(suite):
    commands = [p.stem for s in SUITES for p in (ROOT / "plugins" / s / "commands").glob("*.md")]
    for case in cases(suite):
        allowed, _ = route(suite, case)
        if not allowed:
            continue
        right = [skill_event(f"{suite}:{allowed[0]}")]
        if case["name"] in LEAF_ONLY:
            right.append(read_event(LEAF_ONLY[case["name"]][0]))
        for command in commands:
            if not accepts(case, "Skill", {"skill": command}):
                trace = "\n".join([skill_event(command), *right])
                assert not passes(case, trace), (case["name"], command)


def test_every_leaf_only_case_exists():
    assert set(LEAF_ONLY) - {c["name"] for c in cases("science-suite")} == set()


@pytest.mark.parametrize("suite", SUITES)
def test_only_the_evaluated_suite_or_a_bare_name_is_accepted(suite):
    other = next(s for s in SUITES if s != suite)
    for case in cases(suite):
        for skill in registered(suite):
            if accepts(case, "Skill", {"skill": f"{suite}:{skill}"}):
                assert accepts(case, "Skill", {"skill": skill}), (case["name"], skill)
                assert not accepts(case, "Skill", {"skill": f"{other}:{skill}"}), case["name"]
        for agent in (a.stem for a in (ROOT / "plugins" / suite / "agents").glob("*.md")):
            if accepts(case, "Agent", {"subagent_type": f"{suite}:{agent}"}):
                call = {"subagent_type": f"{other}:{agent}"}
                assert not accepts(case, "Agent", call), case["name"]


def test_a_bare_top_router_call_counts_like_the_prefixed_one():
    for case in cases("science-suite"):
        allowed, _ = route("science-suite", case)
        if not allowed:
            continue
        right = [skill_event(f"science-suite:{allowed[0]}")]
        if case["name"] in LEAF_ONLY:
            right.append(read_event(LEAF_ONLY[case["name"]][0]))
        assert passes(case, "\n".join([skill_event("science-hub"), *right])), case["name"]


@pytest.mark.parametrize("suite", SUITES)
def test_negative_cases_fail_on_any_skill_call(suite):
    names = [f"{suite}:{s}" for s in registered(suite)] + sorted(registered(suite)) + ["dataviz"]
    for case in (c for c in cases(suite) if c["name"].startswith("no-fire-")):
        for name in names:
            assert forbids(case, "Skill", {"skill": name}), (case["name"], name)


def test_the_measured_scattering_case_also_mentions_memory_or_aging():
    """Review Focus 3: the prompt matches two owners and must still reach the measurement leaf."""
    case = next(c for c in cases("science-suite") if c["name"] == "rheo-xpcs")
    prompt = case["execution"]["prompt"].lower()
    assert "xpcs" in prompt and re.search(r"\bag(es|ed|ing)\b|memory", prompt)


def test_research_cases_do_not_exempt_a_top_router():
    for case in cases("research-suite"):
        allowed, _ = route("research-suite", case)
        if not allowed:
            continue
        right = skill_event(f"research-suite:{allowed[0]}")
        for hub in ("science-hub", "research-suite:science-hub"):
            assert not passes(case, f"{skill_event(hub)}\n{right}"), (case["name"], hub)
