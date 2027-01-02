---
name: science-hub
description: "Use when a scientific-computing request spans several domains or you cannot tell which hub owns it (the fallback), and for measured scattering or correlation data: XPCS g2 and two-time maps, speckle stacks, DLS, SAXS, WAXS or GISAXS images, including gels under shear or during aging, and writing FFT or multi-tau correlators. A question inside one domain goes to that domain's hub, such as jax-computing, statistical-physics or advanced-simulations (observables from an MD trajectory)."
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Read the sub-skill the tree selects before looking for inputs or answering.** This hub routes; the method, and which inputs it needs, are in the sub-skill.

# Science Suite (science-hub)

Top-level entry point for the science-suite plugin. Identifies the correct hub skill and delegates.

## Expert Agents

Located in `${CLAUDE_PLUGIN_ROOT}/agents/`:

- **`continuum-mechanics-engineer`** — FEM/FEA, constitutive modeling, DMA/rheology, transient networks, nanocomposites; associative-network relaxation
- **`jax-pro`** — JAX/XLA expert: JIT, vmap, pmap, custom VJPs, NumPyro
- **`julia-pro`** — Julia language and SciML: dispatch, type stability, DiffEq/ModelingToolkit, Turing, interop
- **`julia-implementer`** — Julia package lifecycle: scaffold, test, docs, exports, precompile, profile, debug, audit
- **`julia-ml-hpc`** — Julia ML + HPC: Lux, GNNLux, CUDA.jl, distributed
- **`ml-expert`** — Classical ML: scikit-learn, XGBoost, MLflow pipelines
- **`neural-network-master`** — Deep learning: architectures, training diagnostics; physical vs digital learning
- **`nonlinear-dynamics-expert`** — Dynamical systems, chaos, SINDy, bifurcations; hysteresis, multistability
- **`pinn-engineer`** — PINNs, NeuralPDE, BPINNs, MethodOfLines; physics-informed constitutive fits
- **`python-pro`** — Python toolchain, packaging, async, performance
- **`sci-workflow-engineer`** — LLM-assisted scientific workflows: codegen prompts, experiment templates, scientific RAG, LLM evaluation; scattering-campaign pipelines
- **`simulation-expert`** — MD, Monte Carlo, GPU-accelerated physics; coarse-grained network MD, S(q)
- **`statistical-physicist`** — Langevin, fluctuation theorems, soft matter, phase transitions; aging, memory kernels

## Hub Skills

- [Nonlinear Dynamics](../nonlinear-dynamics/SKILL.md) — Bifurcations, chaos, Lyapunov, SINDy, chimera states
- [JAX Computing](../jax-computing/SKILL.md) — JAX/JIT/vmap/pmap, custom VJPs, NumPyro, JAX-MD
- [Julia Language](../julia-language/SKILL.md) — Core Julia, packaging, testing, type-stable patterns
- [Julia ML & DL](../julia-ml-and-dl/SKILL.md) — MLJ, Flux/Lux, CUDA.jl, GNN in Julia
- [SciML & DiffEq](../sciml-and-diffeq/SKILL.md) — DiffEq.jl, ModelingToolkit, UDEs, neural PDE
- [Correlation Analysis](../correlation-analysis/SKILL.md) — slash-only, load with Read. Correlation functions: math, physics, computational, experimental
- [Statistical Physics](../statistical-physics/SKILL.md) — Phase transitions, Langevin, fluctuation theorems, soft matter, aging
- [Deep Learning](../deep-learning/SKILL.md) — Neural architectures, Transformers/CNNs/GNNs, training diagnostics
- [ML & Data Science](../ml-and-data-science/SKILL.md) — data analysis, curve fitting, plots, Zarr/HDF5, MLflow
- [Machine Learning](../machine-learning/SKILL.md) — scikit-learn, XGBoost, feature engineering, cross-validation
- [LLM & AI](../llm-and-ai/SKILL.md) — LLM integration into scientific workflows, RAG, codegen
- [ML Deployment](../ml-deployment/SKILL.md) — Model serving, optimization, deployment pipelines
- [Advanced Simulations](../advanced-simulations/SKILL.md) — MD setup (GROMACS/OpenMM/LAMMPS), force fields, trajectory analysis, multiscale, rare events
- [Simulation & HPC](../simulation-and-hpc/SKILL.md) — GPU physics, numerical methods, signal processing, control
- [Time Series Analysis](../time-series-analysis/SKILL.md) — Stationarity, ARIMA/GARCH, forecasting, change points
- [Continuum Mechanics & Rheology](../continuum-mechanics-and-rheology/SKILL.md) — FEM/FEA, constitutive modeling, DMA/rheology, transient networks, nanocomposites
- [Research & Domains](../research-and-domains/SKILL.md) — Bioinformatics, quantum
- [Bayesian Inference](../bayesian-inference/SKILL.md) — NumPyro NUTS, Turing, MCMC diagnostics, variational inference

## Routing Decision Tree

```text
What is the primary task?
|
+-- Adaptive soft matter (test first; these words collide with later branches)
|   +-- Memory formation / training or annealing protocol / aging and rejuvenation / physical learning ("train a polymer network to remember a strain")? (fitting measured XPCS or SAXS: branches below)
|   |   --> science-suite:statistical-physics (physical-learning-systems; glass-and-collective-dynamics for aging)
|   |       interacting hysterons to simulate stay there (interacting-hysteron-simulation); a Preisach, single-hysteron or Kovacs model fitted as dynamics, or a bistability read as a bifurcation --> nonlinear-dynamics
|   +-- GISAXS Yoneda or DWBA fitting? --> science-suite:gisaxs-dwba-fitting
|   +-- XPCS under shear or flow? --> science-suite:rheo-xpcs
|   +-- Measured scattering: XPCS g2 / two-time map / waiting time, in situ SAXS-WAXS-GISAXS series?
|   |   --> science-suite:correlation-analysis (saxs-waxs-reduction to plan and reduce; correlation-computational-methods to compute g2 or two-time maps from frames; correlation-experimental-data to model); physics of the aging --> statistical-physics
|   +-- X-ray absorption or emission (XANES, EXAFS, XES)?
|   |   --> science-suite:research-and-domains (xas-xes-spectroscopy)
|   +-- Network synthesis or design (which dynamic bond, gel point, graft density) or dielectric spectra?
|   |   --> science-suite:continuum-mechanics-and-rheology (polymer-network-synthesis; dielectric-spectroscopy)
|   +-- Mechanophore, liquid crystal elastomer, self-oscillating or autonomous soft material?
|   |   --> science-suite:statistical-physics (stimuli-responsive-autonomous-materials)
|   +-- Vitrimer / associative network / gel stress relaxation, LAOS, relaxation spectrum?
|   |   --> science-suite:continuum-mechanics-and-rheology (transient-networks-and-can; dma-rheology for LAOS and spectra); then jax-computing (jax-optimization-pro), bayesian-inference for the fit
|   +-- S(q), g(r), MSD from a simulation trajectory (bead-spring)?
|       --> science-suite:advanced-simulations (trajectory-analysis); then correlation-analysis (correlation-physical-systems) to compare with measured I(q)
|
+-- Dynamical systems / chaos / SINDy / bifurcation / coupled oscillators / pattern formation / synchronization / Lyapunov exponents / attractors / chimera states / multistability / hysteresis loops?
|   --> science-suite:nonlinear-dynamics
|
+-- JAX code, JIT, vmap, pmap, custom VJP, JAX-MD / Diffrax / Optax / PINN in JAX / XLA performance?
|   --> science-suite:jax-computing
|
+-- Julia language, packaging, dispatch, type stability, Julia distributed (Distributed.jl, MPI.jl) / Pkg / Makie or Plots.jl / testing / Python interop?
|   --> science-suite:julia-language
|
+-- Julia ML/DL: Lux, MLJ, CUDA.jl, GNN / Flux.jl / GNNLux / Enzyme or Zygote / KernelAbstractions?
|   --> science-suite:julia-ml-and-dl
|
+-- DiffEq.jl, ModelingToolkit, UDEs, SciML / NeuralPDE / PINN in Julia / Catalyst.jl / JuMP?
|   --> science-suite:sciml-and-diffeq
|
+-- Correlation functions (MSD, VACFs, g(r), DLS, SAXS, XPCS, scattering, spectroscopy) / structure factor / microrheology?
|   --> science-suite:correlation-analysis
|
+-- Phase transitions / Monte Carlo sampler choice or implementation (Metropolis, cluster, Wang-Landau) / Langevin / Fokker-Planck / stochastic dynamics / non-equilibrium / active matter / rare events / extreme value statistics / soft matter / free energy / entropy production / MIPS / flocking / coarse-graining / GPD tails / avalanches?
|   --> science-suite:statistical-physics
|
+-- Neural architecture, CNNs/Transformers/GNNs, training / backpropagation / diverging loss / exploding or vanishing gradients / ablations / hyperparameter search / multi-GPU training (software networks only)?
|   --> science-suite:deep-learning
|
+-- scikit-learn, XGBoost, feature engineering, cross-validation?
|   --> science-suite:machine-learning
|
+-- MLflow, data analysis / EDA, plots and figures, curve fitting, Zarr / pandas / least squares (fitting step only; a relaxation fit starts at its domain hub) / matplotlib?
|   --> science-suite:ml-and-data-science
|
+-- Group comparison, statistical test, confidence interval, sample size or power?
|   --> science-suite:statistical-analysis
|
+-- LLM integration, RAG, AI-assisted science, codegen / LangChain / LangGraph / embeddings / NLP / tokenization / LLM-as-judge evaluation?
|   --> science-suite:llm-and-ai
|
+-- Serving, ONNX, TensorRT, deployment pipeline / FastAPI / TorchServe / Triton / BentoML / quantization / pruning / Airflow / Kubernetes / federated learning / differential privacy?
|   --> science-suite:ml-deployment
|
+-- Run one GROMACS or OpenMM simulation (JAX-MD: simple systems such as Lennard-Jones) now from a structure file, not a polymer-network build or a shear, quench, aging, training or bond-swap protocol ("run MD on this PDB")?
|   --> science-suite:md-sim
|
+-- MD / GROMACS/OpenMM/LAMMPS / driven protocols / trajectory analysis / ML force fields / MDAnalysis / MACE / NequIP?
|   --> science-suite:advanced-simulations
|
+-- Running or scaling Monte Carlo simulations / GPU physics / HPC (non-Julia; Julia distributed -> julia-language, Julia GPU kernels -> julia-ml-and-dl) / signal processing / FFT / control theory / numerical methods / filtering / PID / LQR / MPC?
|   --> science-suite:simulation-and-hpc
|
+-- Regularly sampled time series: stationarity / ARIMA / GARCH / forecasting / change-point or anomaly detection?
|   --> science-suite:time-series-analysis
|
+-- FEM/FEA, constitutive modeling, DMA/rheology, transient networks, nanocomposites / weak forms / hyperelastic or viscoelastic laws / storage and loss modulus / WLF / time-temperature superposition / sticky Rouse / Halpin-Tsai / Mori-Tanaka / percolation?
|   --> science-suite:continuum-mechanics-and-rheology
|
+-- Bioinformatics / quantum computing / computer vision / RL / symbolic math / DSPy / RLAIF / self-improving AI / scientific Python / Rust extensions / genomics / VQE / QAOA / SymPy / type-driven design?
|   --> science-suite:research-and-domains
|
+-- Bayesian modeling, Turing.jl, NumPyro models, MCMC, NUTS, variational inference, posterior diagnostics / ArviZ / R-hat / BlackJAX / Pigeons / parallel tempering / multimodal posteriors / Hawkes / credible intervals?
|   --> science-suite:bayesian-inference
|
+-- None of the above / concern is ambiguous?
    --> Identify whether the task is Python/JAX or Julia, then re-enter the
        routing tree. If still unclear, delegate to `jax-pro` or `julia-pro`.
```

## Other Suites

When the work moves past this suite, invoke the target below. If that suite is not installed, say so and continue with what is here.

| The work becomes | Go to |
|---|---|
| A feature to plan and build against reference solutions and tolerances | `dev-suite:eng-feature-dev` |
| NaN, tracer errors or instability in code that exists | `/dev-suite:smart-debug` |
| Tests for numerical code | `/dev-suite:test-generate` |
| CI, releases, services or other general engineering | `dev-suite:dev-hub` |
| A paper to implement, or its numbers to check | `/research-suite:paper-implement`, `/research-suite:replicate` |
| Study design, literature, the user's own idea or a manuscript | `research-suite:research-hub` |
| A proposal to write around this problem (its estimates and pilot results go into the proposal's `claims.md`) | `research-suite:research-proposal` |

## Checklist

- [ ] Identify the primary domain using the routing decision tree before invoking any hub skill
- [ ] If the task spans two hubs (e.g., Bayesian + SciML), start with the inference hub and delegate computation to the SciML hub
- [ ] Confirm the target ecosystem (JAX/Python vs. Julia) before selecting a sub-skill within the hub
- [ ] Delegate to the appropriate expert agent for problems requiring deep domain judgment
- [ ] Verify that hardware constraints (CPU/GPU/memory) are compatible with the chosen hub's default tools
- [ ] For cross-language workflows, check the jax-julia-interop skill, which `nonlinear-dynamics` routes to
- [ ] After routing, read the hub skill's own routing tree before touching any code
- [ ] Do not invoke multiple hub skills simultaneously — resolve one hub's output before chaining to the next
- [ ] Break ties by input: measured scattering to correlation-analysis, a simulation trajectory to advanced-simulations, a material or protocol (vitrimer, memory, aging) to its domain hub before any generic fitting hub
- [ ] Relaxation time with no named data: ask whether the data are g2 or intermediate scattering function, or G(t) or G*(omega); route to the hub that owns that data (correlation-analysis or continuum-mechanics-and-rheology), then bayesian-inference for the posterior

## Further reading in this skill

- **`references/research-focus.md`** - question-to-skill-to-agent map for memory, aging, adaptive networks, and in situ scattering; open it when the hub does not name the sub-skill or agent
