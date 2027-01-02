"""Tests for the graph refinement step, and a guard that the committed graph went through it."""

import collections
import json
import sys
from pathlib import Path

import pytest

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from tools.maintenance.refine_graph import LAYER, clean_edge, mentions, name_groups

AGENT = "plugins/a-suite/agents/jax-pro.md"
DOCS = "plugins/b-suite/skills/docs/SKILL.md"
NETS = "plugins/a-suite/skills/deep-nets/SKILL.md"
DUP = {p: f"plugins/{p}/skills/dup/SKILL.md" for p in ("a-suite", "b-suite")}
REF = "plugins/a-suite/skills/s/references/r.md"
HERE = "plugins/a-suite/skills/s/SKILL.md"
UNITS = {
    "jax-pro": [(AGENT, "a-suite", "agent")],
    "docs": [(DOCS, "b-suite", "skill")],
    "deep-nets": [(NETS, "a-suite", "skill")],
    "dup": [(f, p, "skill") for p, f in DUP.items()],
}


@pytest.mark.parametrize(
    ("text", "doc", "expected"),
    [
        ("ask jax-pro now", "docs/y.md", {AGENT}),
        ("jax-prose and my-jax-pro", "docs/y.md", set()),
        ("read the docs in docs/", "docs/y.md", set()),
        ("run `/docs update`", "docs/y.md", {DOCS}),
        ("run /docs now", "docs/y.md", {DOCS}),
        ("it covers `test`, `docs`", "docs/y.md", set()),
        ("`jax-pro`\n\nit covers `test`, `docs`", "docs/y.md", {AGENT}),
        ("use `jax-pro` or `docs`", "docs/y.md", {AGENT, DOCS}),
        ("@jax-pro, `@docs` and @docs", "docs/y.md", {AGENT}),
        ("| x | deep-nets, y |", "docs/y.md", {NETS}),
        ("train deep-nets models", "docs/y.md", set()),
        ("`/dup`", "docs/y.md", set()),
        ("`/dup`", HERE, {DUP["a-suite"]}),
        ("b-suite:dup", "docs/y.md", {DUP["b-suite"]}),
        ("other-suite:dup", "docs/y.md", set()),
        ("see references/r.md", HERE, {REF}),
        ("see r.md", "docs/y.md", {REF}),
        ("see r.md", REF, set()),
    ],
)
def test_a_document_links_only_what_it_names(text, doc, expected):
    assert set(mentions(doc, text, UNITS, {"r.md": [REF]})) == expected


def test_the_link_records_the_first_line():
    assert mentions("docs/y.md", "x\n`jax-pro`\n`jax-pro`", UNITS, {}) == {AGENT: 2}


NODES = {
    "doc": {"label": "SKILL.md", "source_file": HERE},
    "ref": {"label": "r.md", "source_file": REF},
    "far": {"label": "Agent", "source_file": "plugins/a-suite/skills/other/scripts/x.py"},
    "near": {"label": "Agent", "source_file": "plugins/a-suite/skills/s/scripts/x.py"},
    "f": {"label": "walk()", "source_file": "x.py"},
    "T": {"label": "Params", "source_file": "x.jl"},
}


def clean(a, b, text="", **fields):
    edge = {"source": a, "target": b, "relation": "references", "confidence": "INFERRED", "source_file": HERE, **fields}
    return clean_edge(edge, NODES, {"doc", "ref"}, lambda _: text)


def test_a_guess_from_a_shared_name_stays_inside_its_skill():
    guess = {"_origin": "ast", "context": "Agent", "confidence_score": 0.95}
    assert clean("doc", "far", **guess) is None
    assert clean("doc", "near", **guess) is not None


def test_only_recursion_may_link_to_itself():
    assert clean("f", "f", relation="calls", confidence="EXTRACTED") is not None
    assert clean("T", "T", relation="calls", confidence="EXTRACTED") is None
    assert clean("f", "f", relation="contains", confidence="EXTRACTED") is None


def test_a_certain_guess_is_relabelled_or_capped():
    named = clean("doc", "far", "starts an Agent", _origin="semantic", confidence_score=1.0)
    assert (named["confidence"], named["confidence_score"]) == ("EXTRACTED", 1.0)
    unnamed = clean("doc", "far", "nothing here", _origin="semantic", confidence_score=1.0)
    assert (unnamed["confidence"], unnamed["confidence_score"]) == ("INFERRED", 0.95)


def test_model_made_file_links_are_replaced_but_concept_links_stay():
    assert clean("doc", "ref", _origin="semantic", confidence="EXTRACTED") is None
    assert clean("doc", "far", _origin="semantic", confidence="EXTRACTED") is not None
    assert clean("doc", "ref", _layer=LAYER) is None


def test_group_names_are_unique_and_say_something():
    nodes = {
        "1": {"label": "graders", "source_file": "e/triggers/p/c.yaml"},
        "2": {"label": "graders", "source_file": "e/triggers/q/c.yaml"},
        "3": {"label": "Alpha", "source_file": "e/skills/z/SKILL.md"},
        "4": {"label": "Beta", "source_file": "e/skills/z/SKILL.md"},
    }
    groups = {0: ["1"], 1: ["2"], 2: ["3"], 3: ["4"]}
    names = name_groups(groups, nodes, collections.Counter(), {0: "graders", 2: "Good", 3: "Good"})
    assert names == {0: "p", 1: "q", 2: "Good", 3: "z: Beta"}


def test_the_committed_graph_was_refined():
    """After a graphify update, run `make graph-refine` before committing graphify-out/."""
    graph = json.loads((project_root / "graphify-out" / "graph.json").read_text())
    nodes = {n["id"]: n for n in graph["nodes"]}
    groups = collections.defaultdict(set)
    for n in nodes.values():
        groups[n["community_name"]].add(n["community"])
    assert [name for name, ids in groups.items() if len(ids) > 1] == []

    links = graph["links"]
    assert any(e.get("_layer") == LAYER for e in links)
    assert [e for e in links if e["confidence"] == "INFERRED" and e.get("confidence_score") == 1.0] == []
    loops = [e for e in links if e["source"] == e["target"]]
    assert [e for e in loops if e["relation"] != "calls" or not nodes[e["source"]]["label"].endswith("()")] == []
