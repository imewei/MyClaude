"""Structural checks for the sources, the evidence map, and the generated templates.

A pass means the files are consistent and within budget. It does not mean every rule is
technically right; that is what EVIDENCE.md and the probes in tests/ are for.

Checks: rule syntax (bold RFC keyword, trailing unique ID, '- ' bullets only, no normative
keywords outside a rule); evidence-map structure, coverage, references, and probe existence;
generated files match their sources with no stray files; size budgets (Antigravity's 24 KB
per-file limit on every generated AGENTS.md; an estimated Codex budget of 32 KiB for the user
file plus the largest project file; Claude's 200-line guidance as a warning; user-level byte
budgets); no language-specific terms in user-level files (a maintainability heuristic).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blocks
from generate_templates import PROFILES, ROOT, render, render_user

KEYWORD = re.compile(r"^- \*\*(MUST NOT|MUST|SHOULD NOT|SHOULD|MAY)\*\*")
BOLD_KEYWORD = re.compile(r"\*\*(MUST|SHOULD|MAY)( NOT)?\*\*")
RULE_ID = re.compile(r"\[([A-Z]{1,3}-\d{2})\]\s*$")
CODEX_LIMIT, CLAUDE_LINES = 32 * 1024, 200
USER_CORE_BYTES, USER_ADAPTER_BYTES, AGY_FILE_BYTES = 8000, 1600, 24000
LANGUAGE_TERMS = re.compile(r"\b(Julia|SciML|JAX|Diffrax|Python|NumPy)\b")
BASES = {"docs", "observed", "convention", "policy", "inference"}
STATUSES = {"PASS", "PARTIAL", "FAIL", "UNRUN", "DOC_ONLY", "NOT_APPLICABLE"}
EVIDENCE_REQUIRED = ("JL", "JX", "MX")
# Deliberate overlaps between the standalone project policy and the user level (see README).
EQUIVALENTS = [("U-02", "NI-01"), ("U-05", "NI-02"), ("U-09", "SC-05"), ("U-15", "AG-02"),
               ("U-16", "AG-01"), ("U-17", "AG-01"), ("U-27", "AG-03"), ("U-28", "AG-04"),
               ("U-25", "AG-05"), ("U-30", "VF-09"), ("U-31", "SC-13"), ("U-31", "SC-16"), ("U-21", "AG-07"),
               ("U-22", "AG-07")]

errors, warnings, ids = [], [], {}
rel = lambda p: p.relative_to(ROOT)

# --- rule syntax ----------------------------------------------------------------------
SOURCES = [*ROOT.glob("policies/*.md"), *ROOT.glob("profiles/*.md"), *ROOT.glob("adapters/*.md"),
           ROOT / "user/core.md", *ROOT.glob("user/adapters/*.md")]
for src in sorted(SOURCES):
    for n, line in enumerate(src.read_text().splitlines(), 1):
        where = f"{rel(src)}:{n}"
        if re.match(r"^(\s*[*+]|\s+-) ", line):
            errors.append(f"{where}: use '- ' for rule bullets, not indented")
            continue
        if not line.startswith("- "):
            if BOLD_KEYWORD.search(line):
                errors.append(f"{where}: normative keyword outside a rule bullet")
            continue
        if not KEYWORD.match(line):
            errors.append(f"{where}: rule does not start with a bold RFC keyword")
        m = RULE_ID.search(line)
        if not m:
            errors.append(f"{where}: rule has no trailing [ID]")
        elif m.group(1) in ids:
            errors.append(f"{where}: duplicate ID {m.group(1)} (also {ids[m.group(1)]})")
        else:
            ids[m.group(1)] = where

for src in [*SOURCES, ROOT / "README.md", ROOT / "EVIDENCE.md"]:
    for rid in sorted(set(re.findall(r"\b(?:[A-Z]{2}|U)-\d{2}\b", src.read_text())) - set(ids)):
        errors.append(f"{rel(src)}: refers to {rid}, which is not a rule")

for a, b in EQUIVALENTS:
    for rid in (a, b):
        if rid not in ids:
            errors.append(f"validate_templates.py EQUIVALENTS: {rid} no longer exists; update the overlap table")

# --- evidence map -----------------------------------------------------------------------
# Probes live only in the probe suites; other test files may mention probe names in fixtures.
PROBE_DIRS = [ROOT / "tests/jax", ROOT / "tests/julia"]
PROBE = re.compile(r'^def (test_\w+)\(|^\s*@testset "([^"]+)"', re.MULTILINE)  # definitions only, not mentions
probes = {py or jl for d in PROBE_DIRS for p in d.rglob("*") if p.suffix in {".py", ".jl"}
          for py, jl in PROBE.findall(p.read_text())}
seen = {}
for n, line in enumerate((ROOT / "EVIDENCE.md").read_text().splitlines(), 1):
    cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.startswith("|") else []
    if not cells or cells[0] in ("Rule", "---"):
        continue
    if len(cells) != 5:
        errors.append(f"EVIDENCE.md:{n}: row has {len(cells)} columns, expected 5")
        continue
    rid, basis, ref, probe, status = cells
    where = f"EVIDENCE.md:{n} ({rid})"
    if rid not in ids:
        errors.append(f"{where}: no such rule")
    if rid in seen:
        errors.append(f"{where}: duplicate row (also line {seen[rid]})")
    seen[rid] = n
    if basis not in BASES:
        errors.append(f"{where}: basis '{basis}' not in {sorted(BASES)}")
    if status not in STATUSES:
        errors.append(f"{where}: status '{status}' not in {sorted(STATUSES)}")
    if basis == "docs" and "https://" not in ref:
        errors.append(f"{where}: basis 'docs' needs a URL")
    has_probe = probe not in ("—", "-", "")
    if status in {"PASS", "PARTIAL", "FAIL", "UNRUN"} and not has_probe:
        errors.append(f"{where}: status {status} needs a probe")
    if status in {"DOC_ONLY", "NOT_APPLICABLE"} and has_probe:
        errors.append(f"{where}: status {status} cannot list a probe")
    if status == "DOC_ONLY" and basis != "docs":
        errors.append(f"{where}: DOC_ONLY requires basis 'docs'")
    if has_probe:
        for name in (p.strip() for p in probe.split(";")):
            if name not in probes:
                errors.append(f"{where}: probe '{name}' not found in tests/")
for rid in ids:
    if rid.split("-")[0] in EVIDENCE_REQUIRED and rid not in seen:
        errors.append(f"EVIDENCE.md: no row for {rid}")

# --- generated files: content, inventory, budgets ------------------------------------------
expected = {f"generated/{p}/{name}": text for p in PROFILES for name, text in render(p).items()}
expected |= {f"generated/user/{r}": text for r, text in render_user().items()}
version = (ROOT / "VERSION").read_text().strip()
installed_size = lambda scope, text: len(blocks.put_block(None, scope, version, text).encode())  # with its markers
actual = {str(rel(p)) for p in (ROOT / "generated").rglob("*") if p.is_file() and p.name != ".DS_Store"}
for rid, where in ids.items():  # a source file the generator does not know would be left out silently
    if not any(f"[{rid}]" in text for text in expected.values()):
        errors.append(f"{where}: rule {rid} is not in any generated file")
for path in sorted(actual - set(expected)):
    errors.append(f"{path} is not produced by the generator: delete it")
for path, text in expected.items():
    f = ROOT / path
    if not f.is_file() or f.read_bytes() != text.encode():  # bytes: a CRLF copy is drift too
        errors.append(f"{path} is stale or missing: run scripts/generate_templates.py")
    if path.endswith("AGENTS.md") and (size := installed_size(path.split("/")[1], text)) > AGY_FILE_BYTES:
        errors.append(f"{path}: {size} bytes once installed, over Antigravity's 24 KB per-file limit")

for p in PROFILES:
    out = render(p)
    size, lines = installed_size(p, out["AGENTS.md"]), out["AGENTS.md"].count("\n") + out["CLAUDE.md"].count("\n")
    if lines > CLAUDE_LINES:
        warnings.append(f"{p}: {lines} lines with CLAUDE.md, above Claude Code's 200-line guidance")
    print(f"{p}: {size} bytes installed, {lines} lines (AGENTS.md + CLAUDE.md)")

user = render_user()
for src in [ROOT / "user/core.md", *ROOT.glob("user/adapters/*.md")]:
    text = src.read_text()
    limit = USER_CORE_BYTES if src.name == "core.md" else USER_ADAPTER_BYTES
    if len(text.encode()) > limit:
        errors.append(f"{rel(src)}: {len(text.encode())} bytes, over the {limit}-byte budget")
    if m := LANGUAGE_TERMS.search(text):
        errors.append(f"{rel(src)}: language-specific term '{m.group(0)}' belongs in a project profile")
largest = max(installed_size(p, render(p)["AGENTS.md"]) for p in PROFILES)
codex_total = installed_size("user", user["codex/AGENTS.md"]) + largest
if codex_total > CODEX_LIMIT:
    errors.append(f"estimated Codex load (user + largest project) {codex_total} bytes exceeds 32 KiB")
print(f"user level: core {len(user['agent-standards/AGENTS.md'].encode())} bytes; estimated Codex load "
      f"(user + largest project, excluding nested files) {codex_total} of {CODEX_LIMIT} bytes")

for w in warnings:
    print("warning:", w)
for e in errors:
    print("error:", e)
print(f"{len(ids)} rules, {len(seen)} evidence rows, {len(errors)} errors, {len(warnings)} warnings")
sys.exit(1 if errors else 0)
