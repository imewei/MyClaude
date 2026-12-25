# Routing and Hub Reorganization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the right skill or agent fire in `research-suite` and `science-suite`, with one owning hub per shared sub-skill.

**Architecture:** Build a strict trigger eval and record a baseline on the unchanged plugins. Then merge the twin hubs, assign ownership, rewrite descriptions and the hook, and run the same eval again.

**Tech Stack:** Claude Code plugin Markdown, `claude plugin eval` cases in YAML, pytest under `tools/tests/`, Python hooks.

**Spec:** `docs/superpowers/specs/2026-12-24-routing-reorg-design.md`

## Global Constraints

- No commits or pushes unless the user asks. No version bump.
- Eval spend stops at **$200** in total, across every run including smoke runs and reruns. Keep a running total from `costUsd`.
- A case passes on 3 of 3 runs. A new failure is rerun once with `--runs 6` on both old and changed plugins before it counts as a regression.
- Never loosen a grader after the baseline is recorded. Never add keyword lists to a description to win one prompt.
- Agent model tiers, tools and colors do not change. Agent bodies stay under 10,000 characters.
- Listed skill and command description characters: at most 15,538 (science) and 4,911 (research).
- Scientific examples stay float64 / complex128 / int64.
- Removed names: `deep-learning-hub`, `statistical-physics-hub`. Surviving names: `deep-learning`, `statistical-physics`.
- `claude plugin eval` needs the signed-in CLI, so it runs outside the Bash sandbox. Always pass `--ablation none --trust-plugin --no-publish`.
- `$S` below is `/tmp/claude-1000/s/011440868302/scratchpad/routing`.

## Review Focus

1. A file still names a removed hub, so the model calls a skill that no longer exists. Expected: no mention under `plugins/` outside eval graders and recorded calibration data (Task 3 test).
2. Demoting a duplicate listing leaves a sub-skill with no route. Expected: every sub-skill is still named by another file in its suite (Task 5 test).
3. A measured-scattering prompt that also mentions memory or aging matches two owners. Expected: it reaches the measurement leaf (case `rheo-xpcs`, Task 1).
4. A user on the default 1% listing budget loses descriptions. Expected: listed characters do not grow (Task 6 test).
5. A user types a removed slash name after upgrading. Expected: `CHANGELOG.md` names the replacement (Task 7).

---

### Task 1: Strict trigger eval

**Files:**
- Create: `tools/tests/test_trigger_eval_coverage.py`
- Create: `plugins/{science,research}-suite/evals/triggers/<name>/case.yaml` (41 new cases)
- Modify: the 21 existing `case.yaml` files in the two suites

**Interfaces:**
- Produces: case names used by later eval runs; `accepts(case, tool, tool_input) -> bool`.

- [ ] **Step 1: Write the failing test**

```python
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
        assert forbidden >= {"Skill", "Agent"}, case["name"]
```

- [ ] **Step 2: Run it and see it fail**

Run: `uv run pytest tools/tests/test_trigger_eval_coverage.py -q`
Expected: FAIL, listing missing skills, all 15 agents, lenient cases and no negatives.

- [ ] **Step 3: Retarget the 21 existing cases**

Replace each case's graders with one `regex` grader on `target: trace`, `name: routed`, built from this pattern. Omit an alternative that has no entry.

```text
"name":"(?:Skill","input":\{[^\n]*?"skill":"(?:[\w-]+:)?(?:SKILLS)"|Read","input":\{[^\n]*?/(?:READS)/SKILL\.md|(?:Agent|Task)","input":\{[^\n]*?"subagent_type":"(?:[\w-]+:)?(?:AGENTS)")
```

Write old and new hub names as `statistical-physics(?:-hub)?` and `deep-learning(?:-hub)?`.

| Case | SKILLS | READS | AGENTS |
|---|---|---|---|
| gisaxs-dwba-fitting | | gisaxs-dwba-fitting | |
| gromacs | md-sim, advanced-simulations | md-simulation-setup | |
| group-comparison | analyze-data, ml-and-data-science | statistical-analysis-fundamentals, data-analysis | |
| interacting-hysteron-simulation | statistical-physics(?:-hub)?, nonlinear-dynamics | interacting-hysteron-simulation | nonlinear-dynamics-expert |
| julia-gpu-training | julia-ml-and-dl | | |
| julia-neural-operator | julia-ml-and-dl, sciml-and-diffeq | | |
| julia-nonlinear-solvers | sciml-and-diffeq, julia-language | | |
| julia-scientific-data | julia-language | | |
| julia-type-stability | julia-language | | |
| julia-ude-ode | sciml-and-diffeq, julia-ml-and-dl | | |
| memory-variable-dynamics | nonlinear-dynamics, continuum-mechanics-and-rheology | memory-variable-dynamics | |
| parameter-identifiability | | parameter-identifiability | |
| profile-jax | benchmark, jax-computing | | |
| relaxation-spectrum-inference | bayesian-inference, continuum-mechanics-and-rheology | relaxation-spectrum-inference | |
| rheo-xpcs | | rheo-xpcs | |
| slurm-mpi | parallel-computing | | |
| vitrimer-bond-swap-simulation | advanced-simulations, continuum-mechanics-and-rheology | vitrimer-bond-swap-simulation | |
| xgboost | machine-learning | | |
| beamtime-experiment-log | research-hub, research-spark | beamtime-experiment-log | |
| lit-review | lit-review | | |
| replicate | replicate | | |

- [ ] **Step 4: Add the hub and sub-skill cases**

Same file shape as the existing cases: `schema_version: "1.1"`, `runs: 3`, `max_turns: 6`, `timeout_seconds: 240`, one `routed` grader. "reach" rows use READS only.

| Name | Prompt | Target |
|---|---|---|
| science-hub-cross-domain | I have rheology data, XPCS two-time maps and an MD trajectory from the same gel and don't know where to start. Plan the whole analysis. | science-hub |
| architecture-choice | Which architecture should predict stress from 3D microstructure images: a CNN, a vision transformer or a GNN? Justify it. | deep-learning(?:-hub)? |
| training-divergence | My transformer's loss goes to NaN after a few hundred steps. Diagnose it. | deep-learning(?:-hub)? |
| llm-rag | Build a retrieval-augmented pipeline over our lab's PDF papers and show how to check that answers are grounded. | llm-and-ai |
| ml-serving | Serve my trained scikit-learn model behind FastAPI with request batching and drift monitoring. | ml-deployment |
| exafs-fit | Fit the EXAFS of a Zn-crosslinked gel to get coordination number and bond distance. | research-and-domains |
| time-series-forecast | Test whether this monthly instrument-drift series is stationary and forecast next year with ARIMA. | time-series-analysis |
| ising-monte-carlo | Write a Metropolis Monte Carlo for the 2D Ising model and locate the critical temperature by finite-size scaling. | statistical-physics(?:-hub)? |
| entropy-production | Derive the entropy production of a driven Langevin particle and test the Crooks theorem on simulated work values. | statistical-physics(?:-hub)? |
| heat-stencil | Implement a fourth-order finite-difference solver for the 2D heat equation and verify its convergence order. | simulation-and-hpc |
| jax-custom-vjp | Write a custom_vjp for an implicit fixed-point layer in JAX that works under jit and vmap. | jax-computing |
| hyperelastic-fit | Fit Neo-Hookean and Ogden models to my uniaxial and biaxial rubber data and check stability. | continuum-mechanics-and-rheology |
| duffing-bifurcation | Trace the bifurcation diagram of a driven Duffing oscillator and locate the period-doubling points. | nonlinear-dynamics |
| numpyro-hierarchical | Write a hierarchical NumPyro model for rate constants across five batches and fix the divergences. | bayesian-inference |
| research-spark-notes (research) | Here are my scattered notes on why annealed gels remember strain history. Turn them into a research question with competing ideas. | research-spark |
| referee-report (research) | Write a referee report on this abstract: "Our gel remembers any strain exactly, based on one sample." | scientific-review |
| reach-quantize | Quantize my PyTorch model to INT8 for inference and measure the accuracy loss. | reach: model-optimization-deployment |
| reach-msd | Compute the MSD and self-intermediate scattering function from my LAMMPS trajectory. | reach: trajectory-analysis |
| reach-two-time | Compute the two-time correlation from my XPCS speckle stack and correct for baseline drift. | reach: correlation-experimental-data |
| reach-physical-learning | Design a training protocol that makes a spring network learn a target strain response. | reach: physical-learning-systems |

- [ ] **Step 5: Add the agent and negative cases**

Agent cases are named `agent-<agent>`, use `timeout_seconds: 360`, AGENTS = that agent only, and prompts of the form `Delegate this to the best specialist agent and report its answer. Do not work on it yourself or ask me for files first: <task>`. (A trial run showed that a plain hand-off request makes the model search for files and not dispatch.)

| Agent | Task |
|---|---|
| continuum-mechanics-engineer | fit a constitutive model to vitrimer stress relaxation and report the activation energy. |
| jax-pro | find out why my jitted JAX function retraces on every call and fix it. |
| julia-implementer | add tests, CI and Documenter docs to my Julia package. |
| julia-ml-hpc | scale my Lux.jl training to four GPUs with MPI. |
| julia-pro | build a stiff DAE model in ModelingToolkit and estimate its parameters. |
| ml-expert | build a gradient-boosting model with nested cross-validation and SHAP explanations. |
| neural-network-master | decide why my network's loss landscape is so sharp and how the architecture should change. |
| nonlinear-dynamics-expert | compute the Lyapunov spectrum of a network of coupled oscillators. |
| pinn-engineer | recover an unknown diffusivity field from sparse data with a physics-informed network. |
| python-pro | turn my numerical scripts into a typed package with a Rust extension for the hot loop. |
| sci-workflow-engineer | template a reproducible LLM-assisted pipeline for an XPCS beamtime campaign. |
| simulation-expert | set up and equilibrate a coarse-grained bead-spring polymer network. |
| statistical-physicist | derive the memory kernel governing aging in my two-time correlation data. |
| research-expert (research) | do a power analysis for a two-factor gel experiment before we collect data. |
| research-spark-orchestrator (research) | take my sparse notes on physical learning through to a literature-informed concept note. |

Negative cases use three graders, all `min: 0, max: 0`: `tool: Skill` with `input_match: '"skill"'`, and `tool: Agent` and `tool: Task` with `input_match: '"subagent_type"'`.

| Name | Prompt |
|---|---|
| no-fire-lux-units | What is the difference between lux and lumen when rating a desk lamp? |
| no-fire-attention-email | Draft a two-line email asking my team to pay attention to the new parking rules. |
| no-fire-parallel-grammar | Make this sentence grammatically parallel: "She likes hiking and to swim." |
| no-fire-percentage | What is 17 percent of 2,340? |
| no-fire-git-undo (research) | How do I undo my last git commit but keep the changes? |
| no-fire-recipe (research) | Is anything missing from this pancake recipe: 200 g flour, 2 eggs, 300 ml milk? |

- [ ] **Step 6: Run the test and validators**

Run: `uv run pytest tools/tests/test_trigger_eval_coverage.py -q && make validate`
Expected: all pass. 62 cases in total.

---

> **Task 1 as built.** Review tightened the graders, so the committed test and cases replace the Task 1 code block above. Each routed case also has a `first-pick` grader (the first suite skill other than `science-hub` must be an allowed one), agent cases forbid the other suite agents, the case that accepts both a skill and an agent counts another specialist only when it comes first, and no-fire cases also forbid `Task` and skill-file reads. The report (Tasks 2 and 8) counts `routed` and `first-pick` separately. Positive graders accept only the evaluated plugin's namespace or a bare name. A wrong specialist dispatched before the intended skill is not graded in skill cases. Cases are frozen from the baseline on: before the after-run (Task 8), `git diff <baseline commit> -- plugins/*/evals` must be empty.

### Task 2: Smoke check and baseline

**Files:**
- Create: `$S/baseline/{science-suite,research-suite}/` (copies of the unchanged plugins with the new cases)
- Create: `$S/summarize.py`, `$S/before-science/`, `$S/before-research/`

**Interfaces:**
- Produces: `summarize.py <dir> [<dir2>]` prints `case  passed/runs` (two columns when comparing) and total `costUsd`.

- [ ] **Step 1: Copy the unchanged plugins**

Run: `mkdir -p $S/baseline && cp -r plugins/science-suite plugins/research-suite $S/baseline/`

- [ ] **Step 2: Smoke run, two cases, one run each**

Run: `claude plugin eval plugins/science-suite --case 'agent-jax-pro' --runs 1 --keep-temp --ablation none --trust-plugin --no-publish --output-dir $S/smoke-agent`, then the same with `--case 'slurm-mpi' --output-dir $S/smoke-hub`.

- [ ] **Step 3: Confirm the two assumptions in the kept traces**

Each result's `tracePath` points to `trace.jsonl`. Expected: the agent trace contains `"subagent_type"`, and the hub trace contains `Routing hint:`.
If an agent dispatch does not appear, stop and tell the user before spending more. If the hint is absent, record that the eval does not exercise the hook and rely on the hook tests alone.

- [ ] **Step 4: Run the baseline**

Run for each suite: `claude plugin eval plugins/<suite> --ablation none --trust-plugin --no-publish --keep-temp -j 4 --max-cost-usd <85 science, 15 research> --output-dir $S/before-<suite>`
Expected: exit 0 or 1 (1 means some cases failed, which is fine here). Exit 2 means the cap was hit: stop and report.

- [ ] **Step 5: Record the result**

Report the pass count, the failing cases, what each failing run called instead, and the spend so far.

---

### Task 3: Merge the deep-learning hub into `deep-learning`

**Files:**
- Create: `tools/tests/test_hub_ownership.py`
- Modify: `plugins/science-suite/skills/deep-learning/SKILL.md`; delete `skills/deep-learning-hub/`
- Modify: `plugins/science-suite/.claude-plugin/plugin.json`, `.claude-plugin/marketplace.json`, `tools/validation/routing_checker.py` (drop the pair from `LOOKALIKES`), `plugins/science-suite/hooks/user_prompt_submit.py` (rename the `HUBS` key), `tools/tests/test_science_suite_hook_payloads.py:78`
- Modify: every skill and agent that names the removed hub (`git grep -n deep-learning-hub -- plugins`), and `plugins/dev-suite/skills/jev-skill-router/references/calibration-set.json`

**Interfaces:**
- Produces: `REMOVED` in `test_hub_ownership.py`; registered skill `deep-learning`.

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REMOVED = ("deep-learning-hub",)


def shipped_files():
    for path in sorted((ROOT / "plugins").rglob("*")):
        rel = path.relative_to(ROOT).as_posix()
        recorded = "/evals/" in rel or "/references/experiments/" in rel or "calibration-raw" in rel
        if path.suffix in {".md", ".py", ".json"} and not recorded:
            yield rel, path.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", REMOVED)
def test_nothing_shipped_names_a_removed_hub(name):
    assert [rel for rel, text in shipped_files() if name in text] == []
```

Change line 78 of the hook test to expect `science-suite:deep-learning`.

- [ ] **Step 2: Run and see both fail**

Run: `uv run pytest tools/tests/test_hub_ownership.py tools/tests/test_science_suite_hook_payloads.py -q`
Expected: FAIL.

- [ ] **Step 3: Merge**

`deep-learning` takes the hub's Precision note, routing tree, selection table and expert agents, and keeps its own framework snippet and checklist. The tree's "standard training loop" branch becomes "stay here". Drop the duplicate checklist lines and write one description covering both (Task 6 rules).

- [ ] **Step 4: Run tests and validators**

Run: `uv run pytest tools/tests/test_hub_ownership.py tools/tests/test_science_suite_hook_payloads.py -q && make validate`
Expected: PASS.

---

### Task 4: Merge the statistical-physics hub into `statistical-physics`

**Files:**
- Create: `plugins/science-suite/skills/equilibrium-statistical-mechanics/SKILL.md`
- Move: `skills/statistical-physics/references/julia-ising-metropolis.md` to the new skill's `references/`
- Modify: `skills/statistical-physics/SKILL.md`; delete `skills/statistical-physics-hub/`
- Modify: the same list of manifest, checker, hook and test files as Task 3 (hook test lines 88-89), plus every skill and agent naming the hub in all three suites

**Interfaces:**
- Consumes: `REMOVED` from Task 3.
- Produces: registered skill `statistical-physics`; sub-skill `equilibrium-statistical-mechanics`.

- [ ] **Step 1: Add `"statistical-physics-hub"` to `REMOVED` and set hook test lines 88-89 to `statistical-physics`**

- [ ] **Step 2: Run and see it fail** (same command as Task 3; expected FAIL)

- [ ] **Step 3: Create the sub-skill**

Frontmatter: `name: equilibrium-statistical-mechanics`, a `Use when …` description, `disable-model-invocation: true`. Body: the old skill's "1. Equilibrium Statistical Mechanics" section with its three subsections, moved verbatim, and the reference file.

- [ ] **Step 4: Write the merged hub**

The hub's routing tree, plus a branch to `equilibrium-statistical-mechanics` and a one-line pointer to `correlation-analysis` (written as a backtick path, not a Markdown link). No domain content of its own.

- [ ] **Step 5: Run** `uv run pytest tools/tests -q && make validate`. Expected: PASS, including the context budget check.

---

### Task 5: One owner per shared sub-skill

**Files:**
- Modify: `tools/tests/test_hub_ownership.py`
- Modify: the registered hubs under `plugins/science-suite/skills/`

**Interfaces:**
- Produces: the rule that only an owner uses a Markdown link `](../<sub>/SKILL.md)`; other hubs write ``read `../<sub>/SKILL.md` ``.

- [ ] **Step 1: Write the failing test**

```python
import json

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
    "ml-and-data-science": "data-wrangling-communication statistical-analysis-fundamentals",
    "parallel-computing": "gpu-acceleration",
    "simulation-and-hpc": "numerical-methods-implementation",
}
CORRELATION_CLUSTER = (
    "correlation-experimental-data correlation-math-foundations correlation-physical-systems "
    "correlation-computational-methods saxs-waxs-reduction rheo-xpcs gisaxs-dwba-fitting"
).split()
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
        if not skill.name.startswith("_")
        and not any(skill.name in text for p, text in docs.items() if skill not in p.parents)
    ]
    assert orphans == []
```

- [ ] **Step 2: Run and see it fail**

Run: `uv run pytest tools/tests/test_hub_ownership.py -q`
Expected: ownership cases FAIL, orphan cases PASS.

- [ ] **Step 3: Edit the hubs**

In each non-owner, remove the Core Skills entry and table row for the sub-skill and keep at most one pointer line. In the owner, make sure the link exists. `simulation-and-hpc` points MD work at `advanced-simulations` or the leaf files; `machine-learning` points deployment at `ml-deployment`.

- [ ] **Step 4: Run** `uv run pytest tools/tests -q && make validate`. Expected: PASS.

---

### Task 6: Descriptions, hook and routing trees

**Files:**
- Create: `tools/tests/test_listing_descriptions.py`
- Modify: frontmatter of the registered skills in both suites (not `daily-research-journal`), the 15 agent files, `science-suite/hooks/user_prompt_submit.py`, `tools/tests/test_science_suite_hook_payloads.py`

- [ ] **Step 1: Write the failing tests**

```python
import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
BASELINE_CHARS = {"science-suite": 15538, "research-suite": 4911}


def frontmatter(path):
    return yaml.safe_load(re.match(r"---\n(.*?)\n---", path.read_text(), re.DOTALL).group(1))


@pytest.mark.parametrize("suite", BASELINE_CHARS)
def test_listing_does_not_grow(suite):
    base = ROOT / "plugins" / suite
    paths = [*base.glob("skills/*/SKILL.md"), *base.glob("commands/*.md")]
    listed = [d for d in map(frontmatter, paths) if d.get("disable-model-invocation") is not True]
    assert sum(len(str(d["description"])) for d in listed) <= BASELINE_CHARS[suite]


@pytest.mark.parametrize("suite", BASELINE_CHARS)
def test_descriptions_say_when_not_how(suite):
    manifest = json.loads((ROOT / "plugins" / suite / ".claude-plugin/plugin.json").read_text())
    for ref in manifest["skills"]:
        path = ROOT / "plugins" / suite / "skills" / Path(ref).name / "SKILL.md"
        assert not re.search("Meta-orchestrator|Routes to", frontmatter(path)["description"]), ref


def test_science_hub_presents_itself_as_the_fallback():
    path = ROOT / "plugins/science-suite/skills/science-hub/SKILL.md"
    assert "fallback" in frontmatter(path)["description"].lower()
```

Add to the parametrized list in the hook test:

```python
("set up a LAMMPS bead-spring network run", "advanced-simulations"),
("write the SLURM and MPI launch script", "parallel-computing"),
("analyze the XPCS two-time correlation map", "science-hub"),
("export the classifier to ONNX and quantize it", "ml-deployment"),
```

- [ ] **Step 2: Run and see them fail**

Run: `uv run pytest tools/tests/test_listing_descriptions.py tools/tests/test_science_suite_hook_payloads.py -q`

- [ ] **Step 3: Rewrite descriptions**

Skills start with `Use when`; agents with `Use this agent when`. Order: the situations in words a user types, then the nearest look-alike and when to use it instead. Only an owner claims a topic. `science-hub`: the fallback for tasks spanning domains or matching no hub, plus measured scattering and correlation data (XPCS, DLS, SAXS, WAXS, GISAXS).

- [ ] **Step 4: Update the hook regexes**

Add an `advanced-simulations` key holding the MD terms; `simulation-and-hpc` keeps numerics, signal processing, control and `\bhpc\b`; `parallel-computing` takes `slurm`, `\bmpi\b`, `\bcuda\b`; `science-hub` takes `xpcs|\bdls\b|two-time` with the scattering terms.

- [ ] **Step 5: Run** `uv run pytest tools/tests -q && make validate`. Expected: PASS.

- [ ] **Step 6: Review**

Dispatch `plugin-dev:skill-reviewer` once over the changed descriptions, against this task's Step 3 rules and the Global Constraints. Fix what it finds that the rules support, then rerun Step 5.

---

### Task 7: Docs and counts

**Files:**
- Modify: `CLAUDE.md`, `README.md`, `plugins/science-suite/README.md`, `docs/suites/science-suite.rst`, `docs/integration-map.rst`, `docs/reference/cheatsheet.md`, `docs/guides/scientific-workflows.rst`, `CHANGELOG.md`, `docs/changelog.rst`

- [ ] **Step 1: Update names and counts**

`science-suite` is now 21 registered (19 hubs plus `md-sim`, `benchmark`) and 145 sub-skills. `README.md` says 140 today; correct it to 145. Past changelog entries stay as written.

- [ ] **Step 2: Add an "Unreleased" entry to both changelogs**

State that `/science-suite:deep-learning-hub` and `/science-suite:statistical-physics-hub` are removed, with `deep-learning` and `statistical-physics` as replacements.

- [ ] **Step 3: Verify**

Run: `make verify && make docs`
Expected: all checks pass. Tests that create commits need signing off for the run: prefix `GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=commit.gpgsign GIT_CONFIG_VALUE_0=false`.

---

### Task 8: Re-run the eval and compare

- [ ] **Step 1: Run the same commands as Task 2 Step 4** with `--output-dir $S/after-<suite>` and `--max-cost-usd` caps that together stay within what is left of the $200.

- [ ] **Step 2: Compare** with `$S/summarize.py`.

- [ ] **Step 3: For each case that passed before and fails now**, run it with `--runs 6` on `$S/baseline/<suite>` and on `plugins/<suite>`. A real regression gets a fix to the owning description or tree (never the grader), then one rerun.

- [ ] **Step 4: Report** before and after pass counts, remaining failures, total spend, and what was not measured (cross-suite collisions; the hook, if Task 2 showed it does not run). Leave everything uncommitted.
