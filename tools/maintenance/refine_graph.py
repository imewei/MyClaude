"""Refine graphify-out/graph.json after a graphify update.

Every document gets the same kind of file links: one per agent, skill, command or file it names.
Model agents add such links unevenly, so theirs are replaced. Links that graphify guessed from a
shared name, and self-links that are not recursion, are dropped. Grouping ignores the file links,
and every group gets a unique name. Running it twice gives the same graph.

Usage (needs graphify's own Python, which the make target finds):
    make graph-refine
"""

import collections
import json
import os
import re
from pathlib import Path

LAYER = "mention"
DOC = (".md", ".rst", ".txt")
UNIT = re.compile(r"plugins/([^/]+)/(?:skills/([^/]+)/SKILL|agents/([^/]+)|commands/([^/]+))\.md$")
PATHLIKE = re.compile(r"[\w$.{}/-]+\.(?:md|rst|txt|py|jl|sh|ya?ml|json|toml|tex)\b")


def names_a_unit(text: str, pos: int, units: dict) -> bool:
    """Whether the paragraph around `pos` names a hyphenated unit; if not, a word such as `docs` there may be a folder."""
    end = text.find("\n\n", pos)
    paragraph = text[text.rfind("\n\n", 0, pos) + 1 : end if end >= 0 else None]
    return any("-" in w and w in units for w in re.findall(r"[\w-]+", paragraph))


def mentions(doc: str, text: str, units: dict, files: dict) -> dict[str, int]:
    """{target file: first line} for every unit or file that `text` names unambiguously; `files` is {name: paths}."""
    out: dict[str, int] = {}
    plugin = doc.split("/")[1] if doc.startswith("plugins/") else ""

    def add(f, pos):
        if f != doc:
            out.setdefault(f, text.count("\n", 0, pos) + 1)

    for name, targets in units.items():
        if name not in text:
            continue
        n = re.escape(name)
        for m in re.finditer(rf"(?<![\w-])([\w-]+-suite):{n}(?![\w-])", text):
            for f, p, _ in targets:
                if p == m[1]:
                    add(f, m.start())
        local = [t for t in targets if t[1] == plugin] or targets
        if len({t[1] for t in local}) > 1:
            continue  # the same name in two other plugins: only a qualified name is clear
        # marked as code or bold, a slash command, or a path; a plain word only if it is an agent's name
        marked = rf"`/?{n}(?:`| [^`\n]*`)|\*\*{n}\*\*|(?:^|[\s(|])/{n}(?=[\s,.;)|]|$)|(?:skills|agents|commands)/{n}(?:/|\.md)|\.\./{n}/SKILL\.md"
        for f, _, kind in local:
            # elsewhere a plain hyphenated name counts only as an item of a list or table
            plain = rf"|@{n}(?![\w-])" if kind == "agent" else ""  # elsewhere `@benchmark` is a Julia macro
            plain += "" if "-" not in name else rf"|(?<![\w:/`-]){n}(?![\w/`-])" if kind == "agent" else rf"|(?:[|,(>]\s+|\(|^\s*){n}(?=\s*(?:[,;|)(]|$))"
            for hit in re.finditer(marked + plain, text, re.MULTILINE):
                if "-" in name or hit[0][:2] not in (f"`{name[0]}", "**") or names_a_unit(text, hit.start(), units):
                    add(f, hit.start())
                    break
    for m in PATHLIKE.finditer(text):
        raw = m[0].replace("${CLAUDE_PLUGIN_ROOT}", f"plugins/{plugin}")
        skill = "/".join(doc.split("/")[:4])
        for base in (os.path.dirname(doc), skill, f"plugins/{plugin}", ""):
            f = os.path.normpath(os.path.join(base, raw))
            if "/" in raw and f in files.get(Path(f).name, ()):
                add(f, m.start())
                break
        else:  # a bare or partial name counts if only one file, in this skill or else anywhere, ends with it
            ends = files.get(raw.split("/")[-1], ()) if "$" not in raw and ".." not in raw else ()
            ends = [f for f in ends if f.endswith("/" + raw)]
            ends = [f for f in ends if f.startswith(skill + "/")] or ends
            if len(ends) == 1 and Path(raw).name not in ("SKILL.md", "README.md"):
                add(ends[0], m.start())
    return out


def owner(path):
    parts = Path(path).parts
    for k in ("skills", "triggers", "agents", "commands"):
        if k in parts[:-1]:
            return Path(parts[parts.index(k) + 1]).stem
    return Path(path).stem if path else ""


def name_groups(groups, nodes, degree, keep):
    """Unique names: a carried-over name if it says something, else 'owner: most telling member'."""
    count = collections.Counter(n["label"] for n in nodes.values())
    stub = {n["label"] for n in nodes.values() if not n.get("source_file")}

    def dull(s):
        return not s or count[s] > 1 or s in stub or re.fullmatch(r"(SKILL|README)\.md|Community \d+|main(\(\))?|os|sys|re", s)

    used, out = set(), {}
    for c in sorted(groups, key=lambda c: (c not in keep, -len(groups[c]), c)):
        ids = sorted(groups[c], key=lambda i: (-degree[i], i))
        own = collections.Counter(filter(None, (owner(nodes[i].get("source_file") or "") for i in ids))).most_common(1)
        own = own[0][0] if own else "external"
        tell = [re.sub(r"\s+", " ", nodes[i]["label"])[:60] for i in ids if not dull(nodes[i]["label"])]
        tries = [keep[c]] if c in keep and not dull(keep[c]) else []
        tries += [f"{own}: {t}" if t != own else own for t in tell[:5]] + [own, f"{own}: {ids[0]}"]
        out[c] = next((t for t in tries if t not in used), f"{own} #{c}")
        used.add(out[c])
    return out


def clean_edge(e, nodes, files, read):
    """The edge as it should stand, or None to drop it. `read` returns a file's text."""
    a, b = nodes[e["source"]], nodes[e["target"]]
    doc, code = e.get("source_file") or "", b.get("source_file") or ""
    if e.get("_layer") == LAYER:
        return None
    # File links come from mentions(), the same way for every document.
    if e.get("_origin") == "semantic" and e["relation"] == "references" and {e["source"], e["target"]} <= files:
        return None
    # A call from a function to itself is recursion; any other self-link is two things under one ID.
    if e["source"] == e["target"] and not (e["relation"] == "calls" and a["label"].endswith("()")):
        return None
    if e.get("confidence") != "INFERRED":
        return e
    # graphify links a word in code marks to any symbol with that name; outside the same skill that is chance.
    if e.get("_origin") == "ast" and e.get("context") and doc.endswith(DOC) and doc.split("/")[:4] != code.split("/")[:4]:
        return None
    # A certain link is an explicit one with the wrong label, if the document names its target; else it is a guess.
    if e.get("confidence_score") == 1.0:
        names = {b["label"].strip("()"), Path(code).name, Path(code).parent.name if code.endswith("/SKILL.md") else ""} - {"", "SKILL.md"}
        text = read(doc).lower()
        if any(n.lower() in text for n in names):
            return {**e, "confidence": "EXTRACTED"}
        return {**e, "confidence_score": 0.95}  # the highest score the extraction prompt allows a guess
    return e


def main() -> None:
    from graphify.analyze import god_nodes, suggest_questions, surprising_connections
    from graphify.build import build_from_json
    from graphify.cluster import cluster, score_all
    from graphify.detect import detect
    from graphify.export import to_json
    from graphify.report import generate

    out, root = Path("graphify-out"), Path.cwd()
    g = json.loads((out / "graph.json").read_text())
    nodes, edges = {n["id"]: n for n in g["nodes"]}, g.get("links") or g["edges"]
    before = {i: (n.get("community"), n.get("community_name")) for i, n in nodes.items()}

    det = detect(root, gitignore=True)
    corpus = {str(Path(f).relative_to(root)) for v in det["files"].values() for f in v}
    # A file's node is labelled with its name, or with the end of its path when names repeat.
    fid = {f: i for i, n in nodes.items() if (f := n.get("source_file")) and n["label"].endswith(Path(f).name) and f"/{f}".endswith("/" + n["label"])}
    for f in sorted(corpus):  # .rst and .txt have no structural pass, so no file node yet
        if f.endswith(DOC) and f not in fid:
            i = re.sub(r"\W+", "_", str(Path(f).with_suffix(""))).lower()
            nodes.setdefault(i, {"id": i, "label": Path(f).name, "file_type": "document", "source_file": f, "_origin": "semantic"})
            fid[f] = i
    units = collections.defaultdict(list)
    for f in fid:
        if m := UNIT.match(f):
            units[m[2] or m[3] or m[4]].append((f, m[1], "skill" if m[2] else "agent" if m[3] else "command"))

    # A model-made stub for 'suite:skill' is the skill itself.
    alias = {}
    for i, n in list(nodes.items()):
        m = re.fullmatch(r"([\w-]+-suite):([\w-]+)", n["label"])
        hit = [f for f, p, _ in units.get(m[2], ()) if p == m[1]] if m else []
        if n.get("_origin") == "semantic" and hit and i != fid[hit[0]]:
            alias[i] = fid[hit[0]]
            del nodes[i]
    files = set(fid.values())

    def read(f):
        return Path(f).read_text(errors="replace") if f and Path(f).exists() else ""

    moved = [{**e, "source": alias.get(e["source"], e["source"]), "target": alias.get(e["target"], e["target"])} for e in edges]
    kept = [c for e in moved if (c := clean_edge(e, nodes, files, read))]
    pairs = {frozenset((e["source"], e["target"])) for e in kept}
    per_doc, by_name = {}, collections.defaultdict(list)
    for f in fid:
        by_name[Path(f).name].append(f)
    for f in sorted(f for f in fid if f.endswith(DOC)):
        hits = mentions(f, read(f), units, by_name)
        per_doc[f] = len(hits)
        for t, line in hits.items():
            if (p := frozenset((fid[f], fid[t]))) not in pairs:
                pairs.add(p)
                kept.append({"source": fid[f], "target": fid[t], "relation": "references", "confidence": "EXTRACTED", "confidence_score": 1.0,
                             "weight": 1.0, "source_file": f, "source_location": f"L{line}", "_origin": "semantic", "_layer": LAYER})
    hyper = [{**h, "nodes": [alias.get(i, i) for i in h["nodes"]]} for h in g.get("hyperedges", [])]
    G = build_from_json({"nodes": list(nodes.values()), "edges": kept, "hyperedges": hyper}, root=str(root), directed=False)
    plain = G.copy()
    plain.remove_edges_from([(u, v) for u, v, d in G.edges(data=True) if d.get("_layer") == LAYER])
    groups = cluster(plain)

    size = collections.Counter(c for c, _ in before.values())
    keep = {}
    for c, ids in groups.items():
        (old, name), k = collections.Counter(before.get(i, (None, None)) for i in ids).most_common(1)[0]
        if name and 2 * k >= len(ids) and 2 * k >= size[old]:
            keep[c] = name
    names = name_groups(groups, dict(G.nodes(data=True)), dict(plain.degree()), keep)

    cost = json.loads((out / "cost.json").read_text()) if (out / "cost.json").exists() else {}
    tokens = {"input": cost.get("total_input_tokens", 0), "output": cost.get("total_output_tokens", 0)}
    # Do graphify's shrink check here: merged twins may go, anything else missing is a loss.
    left = {d["label"].lower() for _, d in G.nodes(data=True)}
    lost = [i for i in before if i in nodes and i not in G and nodes[i]["label"].lower() not in left]
    if lost:
        raise SystemExit(f"graph.json not written: {len(lost)} nodes would be lost, such as {lost[:3]}")
    if not to_json(G, groups, str(out / "graph.json"), community_labels=names, force=True):
        raise SystemExit("graph.json not written: graphify refused")
    commit = json.loads((out / "graph.json").read_text()).get("built_at_commit")
    report = generate(G, groups, score_all(plain, groups), names, god_nodes(G), surprising_connections(G, groups), det, tokens, root.name,
                      suggested_questions=suggest_questions(G, groups, names), built_at_commit=commit)
    (out / "GRAPH_REPORT.md").write_text(report)
    (out / ".graphify_labels.json").write_text(json.dumps({str(c): n for c, n in names.items()}, ensure_ascii=False))
    print(f"{G.number_of_nodes()} nodes, {G.number_of_edges()} links, {len(groups)} groups, {len(set(names.values()))} names; "
          f"{sum(per_doc.values())} file mentions in {len(per_doc)} documents")



if __name__ == "__main__":
    main()
