---
name: research-and-domains
description: Meta-orchestrator for AI-research methods, scientific Python systems, and specialized domains outside the main JAX, Julia, ML, simulation, and research hubs. Routes to self-improving-AI surveys, DSPy scientific prompt programs, RLAIF training, Python systems engineering (uv packaging, PyO3/Rust extensions, type-driven design, asyncio, profiling, Hypothesis property-based tests, PySide6 scientific GUIs), and domain skills such as quantum computing, bioinformatics, computer vision, reinforcement learning, and symbolic math. Not for soft-matter memory or physical learning, scattering data, or rheology (reach those through science-hub); reinforcement learning here means software agents. For study design or literature synthesis use research-suite research-hub. Also X-ray absorption and emission spectroscopy (XANES, EXAFS, XES).
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Research and Domains

Orchestrator for scientific Python systems, AI-research methods, and specialized scientific domains. Routes problems to the appropriate specialized skill.

> **General research methodology has moved.** Study design, paper implementation, quality assessment, scientific writing (IMRaD), and evidence synthesis (PRISMA, meta-analysis, GRADE) now live behind the `research-hub` hub in `research-suite` (it loads `research-practice`). This hub retains AI-research methods (autonomous-agent research, scientific DSPy programs, RLAIF training) and Python/domain specializations that pair naturally with scientific computing.

> **Soft-matter and materials questions are not routed here.** Memory formation, aging, physical learning, XPCS or in situ SAXS/GISAXS data, rheology, and coarse-grained network MD belong to `science-hub` targets (`statistical-physics-hub`, `correlation-analysis`, `continuum-mechanics-and-rheology`, `simulation-and-hpc`). Words such as "train", "learning", and "memory" in those prompts do not make them RL, DSPy, or RLAIF tasks.

## Core Skills

| Category | Skill | Purpose |
|----------|-------|---------|
| AI Research | [Self-Improving AI](../self-improving-ai/SKILL.md) | Four families: inference-time scaling, self-refinement, autonomous research loops, evolutionary search |
| AI Research | [DSPy Basics](../dspy-basics/SKILL.md) | Programmatic prompts: Signatures, Modules, MIPROv2, BootstrapFewShot, ReAct |
| AI Research | [RLAIF Training](../rlaif-training/SKILL.md) | DPO / KTO / PPO with `trl`; Constitutional AI; AI-as-judge preference generation |
| Python | [Python Development](../python-development/SKILL.md) | Idiomatic Python, software engineering |
| Python | [Python Packaging Advanced](../python-packaging-advanced/SKILL.md) | PyPI, build backends |
| Python | [Rust Extensions](../rust-extensions/SKILL.md) | PyO3/maturin high-perf extensions |
| Python | [Type-Driven Design](../type-driven-design/SKILL.md) | Type safety, protocols |
| Python | [Modern Concurrency](../modern-concurrency/SKILL.md) | asyncio, threading, multiprocessing |
| Python | [Robust Testing](../robust-testing/SKILL.md) | Property-based testing (Hypothesis), mutation testing, advanced pytest fixtures for scientific code |
| Python | [PySide6 Scientific GUI](../pyside6-scientific-gui/SKILL.md) | PySide6 + PyQtGraph apps around JAX: worker threads, float64 plots, theming |
| Domain | [Quantum Computing](../quantum-computing/SKILL.md) | Qiskit, PennyLane, VQE/QAOA |
| Domain | [Bioinformatics](../bioinformatics/SKILL.md) | Genomics, proteomics, BioPython |
| Domain | [Computer Vision](../computer-vision/SKILL.md) | Image processing, detection |
| Domain | [Reinforcement Learning](../reinforcement-learning/SKILL.md) | RL algorithms, policy optimization |
| Domain | [Symbolic Math](../symbolic-math/SKILL.md) | SymPy, CAS, algebraic solvers |
| Domain | [X-ray Absorption & Emission](../xas-xes-spectroscopy/SKILL.md) | XANES, EXAFS, XES |

## Routing Decision Tree

```
What is the task category?
|
+-- Material that remembers or learns / scattering or rheology data / polymer-network simulation ("train a polymer network to remember a strain", "XPCS g2 vs waiting time")?
|   --> (out of hub) science-suite:science-hub, then its statistical-physics-hub, correlation-analysis, continuum-mechanics-and-rheology, or simulation-and-hpc
|
+-- X-ray absorption or emission spectroscopy (XANES, EXAFS, XES)?
|   --> science-suite:xas-xes-spectroscopy
|
+-- General research methodology (study design, paper write-up, lit review, meta-analysis)?
|   --> (out of hub) research-suite:research-hub
|
+-- Self-improving AI taxonomy / autonomous research loops / four-families overview?
|   --> science-suite:self-improving-ai
|
+-- DSPy scientific prompt programs / MIPROv2 / BootstrapFewShot / ReAct tools?
|   --> science-suite:dspy-basics
|
+-- RLAIF / Constitutional AI / DPO / KTO / PPO with `trl`?
|   --> science-suite:rlaif-training
|
+-- Python systems / packaging / performance?
|   (Canonical Python-tooling home for this marketplace as of the
|    dev-suite trim -- covers general uv/packaging/async/profiling
|    as well as scientific-specific concerns)
|   --> science-suite:python-development / science-suite:python-packaging-advanced
|   --> science-suite:rust-extensions / science-suite:type-driven-design / science-suite:modern-concurrency
|   --> science-suite:robust-testing (Hypothesis property-based tests, mutation testing)
|
+-- Desktop GUI for numerics (PySide6/PyQt, PyQtGraph, frozen UI)?
|   --> science-suite:pyside6-scientific-gui
|
+-- Specialized scientific domain?
    +-- Quantum circuits / VQE / QAOA? --> science-suite:quantum-computing
    +-- Genomics / proteomics?         --> science-suite:bioinformatics
    +-- Images / detection?            --> science-suite:computer-vision
    +-- RL agents / environments?      --> science-suite:reinforcement-learning
    +-- Symbolic / algebraic math?     --> science-suite:symbolic-math
|
+-- None of the above / concern is ambiguous?
    --> Delegate to the most domain-relevant expert agent (e.g., `jax-pro` for
        Python AI research, `julia-pro` for Julia domains; quantum computing and
        bioinformatics have no dedicated agent, so read their skill directly) for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Using This Hub in Adaptive-Network Research

Skills here that support a soft-matter and scattering program as tools; the physics itself lives elsewhere (see the note above).

| Need | Skill |
|------|-------|
| Typed config and metadata objects for experiment or beamtime records | `science-suite:type-driven-design` |
| Concurrent file I/O or parallel frame processing in a data pipeline | `science-suite:modern-concurrency` |
| Property-based checks of reduction or analysis invariants (normalization, monotonic q, shape) | `science-suite:robust-testing` |
| Derive or check a constitutive or relaxation equation symbolically, then generate code | `science-suite:symbolic-math` |
| Micrographs of filler dispersion or 2D detector images treated as images | `science-suite:computer-vision` |
| Closed-loop agent design that proposes the next experiment (loop design only) | `science-suite:self-improving-ai` |
| Software RL agent as a digital baseline for a physical-learning task | `science-suite:reinforcement-learning` |

## Checklist

- [ ] Use routing tree to identify task category before selecting a sub-skill
- [ ] For general research methodology questions, delegate to `research-suite:research-hub`
- [ ] Validate Python packaging locally with `pip install -e .` before publishing
- [ ] Test Rust extensions with `cargo test` before building Python wheels
- [ ] Check quantum circuit depth and gate count against target hardware limits
- [ ] Confirm bioinformatics pipelines handle both DNA and protein alphabets
- [ ] Use `mypy --strict` when applying type-driven design patterns
- [ ] Validate RL agents against known baselines before novel environment testing
- [ ] Send prompts about materials that store history or learn, or about scattering and rheology data, to `science-hub` instead of answering from this hub
