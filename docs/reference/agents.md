# Agent Reference

**27 Agents** across 3 suites | **Version:** 4.3.2

Agents are specialized AI personas with defined model tiers, tool access, and domain expertise. Each agent runs at a model tier (`opus` = Opus 5.6, `sonnet` = Sonnet 5.6, `haiku` = Haiku 5.5) with an `effort` matched to its role. Opus is the architect, Sonnet is the contractor: **opus** (effort `high`) for research, planning, review/audit, theory, and subsystem explanation; **sonnet** (`medium`, or `high` for numerics-critical agents) for code edits, bug fixes, and implementation; **haiku** (`low`) for mechanical doc generation. Fable 5.2 is reserved for the advisor role and is not pinned to any agent.

---

## Dev Suite (`dev-suite`) — 12 Agents

Full-stack engineering, infrastructure, CI/CD, quality assurance, and debugging.

| Agent | Model | Description |
|-------|-------|-------------|
| `software-architect` | opus | Scalable backend systems, microservices, and high-performance APIs (REST/GraphQL/gRPC) |
| `app-developer` | sonnet | Web, iOS, and Android applications. Masters React, Next.js, Flutter, and React Native |
| `automation-engineer` | sonnet | Software delivery pipelines and Git collaboration. Masters GitHub Actions and GitLab CI |
| `quality-specialist` | opus | Code reviews, security audits, and test automation strategies |
| `sre-expert` | sonnet | System reliability, observability (monitoring, logging, tracing), and incident response |
| `documentation-expert` | haiku | Technical documentation, manuals, and tutorials |

**`/review-pr` fan-out agents** — adapted from `ecc`; run as `/review-pr`'s six parallel passes, not standalone (except `code-simplifier`, also used by `/refactor-clean`). General-purpose review routes to `quality-specialist` instead.

| Agent | Model | Description |
|-------|-------|-------------|
| `code-reviewer` | sonnet | Full CRITICAL→LOW security/quality/performance checklist pass over a diff |
| `comment-analyzer` | haiku | Comment accuracy and rot risk — stale, inaccurate, or low-value comments |
| `pr-test-analyzer` | sonnet | PR test coverage quality — missing tests, shallow assertions, coverage gaps |
| `silent-failure-hunter` | sonnet | Swallowed errors, empty catches, dangerous fallbacks, lost error context |
| `type-design-analyzer` | sonnet | Whether new or changed types make illegal states harder to represent |
| `code-simplifier` | sonnet | Simplification of deeply nested or duplicated logic without behavior change |

---

## Research Suite (`research-suite`) — 2 Agents

Scientific research workflows: peer review, idea-to-plan refinement, and methodology orchestration. New in v3.4.0 (split from `science-suite`).

| Agent | Model | Description |
|-------|-------|-------------|
| `research-expert` | opus | Unified specialist for research methodology, evidence synthesis (PRISMA/GRADE), statistical rigor, IMRaD structuring, paper-to-code reproduction, and publication-quality visualization (one-off tasks) |
| `research-spark-orchestrator` | opus | Autonomous driver for the research-spark refinement pipeline (9-stage pipeline to a research concept note + optional theory and prototype tracks); owns `_state.yaml`, enforces artifact contract, asks the parent for fresh reviewers at Stages 4B/5/9 |

---

## Science Suite (`science-suite`) — 13 Agents

Scientific computing, HPC, physics simulations, ML/DL, and nonlinear dynamics. `research-expert` moved to `research-suite` in v3.4.0. In v4.0.2, `jax-pro`, `julia-pro`, `pinn-engineer`, and `ml-expert` run at sonnet (implementation agents); theory agents stay at opus.

| Agent | Model | Description |
|-------|-------|-------------|
| `jax-pro` | sonnet | JAX expert — jit/vmap/pmap, sharding, VJP/JVP, XLA/HLO, Optax, Diffrax, Pallas, NumPyro. Delegates MD, bifurcation, general Bayes, and productionization to peers |
| `julia-pro` | sonnet | Julia/SciML expert — dispatch, type stability, DiffEq.jl, ModelingToolkit, SciMLSensitivity, UDE, SINDy, Turing, Optimization.jl. Delegates ML/HPC to julia-ml-hpc and package scaffolding, tests, docs, and release audits to julia-implementer |
| `neural-network-master` | opus | Deep learning authority: architecture design, theory, and implementation (Transformers, CNNs, diagnostics) |
| `nonlinear-dynamics-expert` | opus | Bifurcation analysis, chaos, coupled networks, pattern formation, and equation discovery (SINDy/UDE) |
| `simulation-expert` | sonnet | Molecular dynamics, statistical mechanics, and numerical methods (HPC/GPU) |
| `statistical-physicist` | opus | Correlation functions, non-equilibrium dynamics, and ensemble theory |
| `pinn-engineer` | sonnet | Physics-informed AI for PINNs, NeuralPDE.jl, DeepXDE, BPINN/BNNODE, and inverse PDEs |
| `continuum-mechanics-engineer` | opus | FEM/FEA, constitutive modeling, DMA/rheology, transient networks (CAN/vitrimers), and nanocomposites |
| `julia-implementer` | sonnet | Julia package lifecycle lead: scaffolding, idiomatic code, tests, Documenter docs, exports, precompilation, profiling, debugging, and read-only audits |
| `julia-ml-hpc` | sonnet | Julia ML, Deep Learning, and HPC (Lux.jl, MLJ.jl, CUDA.jl, MPI.jl, GNNLux) |
| `python-pro` | sonnet | Python systems engineering: type-driven development, Rust extensions, performance, and Zarr/HDF5 conversion jobs (`zarr-cloud-arrays`) |
| `sci-workflow-engineer` | sonnet | Scientific LLM workflows: JAX/Julia codegen prompts, experiment templates, and AI-assisted pipelines |
| `ml-expert` | sonnet | Classical ML/MLOps with scikit-learn, XGBoost/LightGBM, Optuna, SHAP, and MLflow/W&B |

---

## Model Tier Summary

| Tier | Count | Agents |
|------|-------|--------|
| **opus** | 8 | software-architect, quality-specialist, research-expert, research-spark-orchestrator, neural-network-master, nonlinear-dynamics-expert, statistical-physicist, continuum-mechanics-engineer |
| **sonnet** | 17 | app-developer, automation-engineer, sre-expert, jax-pro, julia-pro, julia-implementer, pinn-engineer, ml-expert, julia-ml-hpc, simulation-expert, python-pro, sci-workflow-engineer, code-reviewer, pr-test-analyzer, silent-failure-hunter, type-design-analyzer, code-simplifier |
| **haiku** | 2 | documentation-expert, comment-analyzer |

---

## Cross-Suite Delegation

An agent cannot start another one: it names the next agent in its reply and the main session dispatches it. Key patterns:

| From | To | Boundary |
|------|----|----------|
| `sre-expert` | `software-architect` | Reliability/Infrastructure -> Architecture |
| `julia-pro` | `julia-ml-hpc` | SciML/ODE <-> ML training/GPU/HPC |
| `julia-pro` / `julia-ml-hpc` | `julia-implementer` | Modeling/ML code <-> package lifecycle (tests, docs, release) |
| `jax-pro` / `julia-pro` / `julia-implementer` | `quality-specialist` (dev-suite) | Implementation <-> Independent audit of precision, JIT or type safety, reproducibility |
| `neural-network-master` | `julia-ml-hpc` | DL theory <-> Julia implementation |
| `nonlinear-dynamics-expert` | `jax-pro` / `julia-pro` | Theory <-> Implementation |
| `statistical-physicist` | `jax-pro` | Theory <-> JAX implementation |
| `code-reviewer` / `pr-test-analyzer` / `silent-failure-hunter` / `type-design-analyzer` / `code-simplifier` / `comment-analyzer` | `code-review` skill (`code-reviewer` also names `quality-specialist`) | `/review-pr` narrow fan-out pass <-> general-purpose review/audit |

See the [Integration Map](../integration-map.rst) for the other hand-offs and the MCP servers two skills use.

---

## Resources

- [Commands Reference](commands.md)
- [Quick Reference Cheatsheet](cheatsheet.md)
- [Integration Map](../integration-map.rst) — Suite dependencies and skill coverage
- [Glossary](../glossary.rst) — Key terms (Hub Skill, Sub-Skill)

*Generated from v4.3.2 validated marketplace data.*
