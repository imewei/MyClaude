Scientific Computing Suite
==========================

High-performance computing, physics/chemistry simulations, ML/DL, Julia, JAX, and data science workflows. Uses the :term:`Hub Skill` architecture with 19 hubs routing to 144 sub-skills.

**Version:** 4.3.2 | **13 Agents** | **2 Registered Commands** | **22 Registered Skills → 144 Sub-skills** | **3 Hook Events**

.. note::

   In v3.4.0, ``research-expert`` plus 5 methodology skills (``research-methodology``, ``research-quality-assessment``, ``research-paper-implementation``, ``scientific-communication``, ``evidence-synthesis``) moved to the new :doc:`research-suite <research-suite>`. This suite now focuses purely on *computational* work. Research-*methodology* delegations from science-suite agents route to the research-suite instead.

Agents
------

.. agent:: neural-network-master
   :description: Deep learning authority specializing in architecture design, theory, and implementation (Transformers, CNNs, diagnostics).
   :model: opus
   :version: 4.3.2

.. agent:: nonlinear-dynamics-expert
   :description: Expert in bifurcation analysis, chaos, coupled networks, pattern formation, and equation discovery (SINDy/UDE).
   :model: opus
   :version: 4.3.2

.. agent:: simulation-expert
   :description: Expert in molecular dynamics, statistical mechanics, and numerical methods (HPC/GPU).
   :model: sonnet
   :version: 4.3.2

.. agent:: statistical-physicist
   :description: Expert in correlation functions, non-equilibrium dynamics, and ensemble theory.
   :model: opus
   :version: 4.3.2

.. agent:: jax-pro
   :description: JAX expert — jit/vmap/pmap, sharding, VJP/JVP, XLA/HLO, Optax, Diffrax, Pallas, NumPyro. Delegates MD, bifurcation, general Bayes, and productionization to peers.
   :model: sonnet
   :version: 4.3.2

.. agent:: julia-pro
   :description: Julia/SciML expert — dispatch, type stability, DiffEq.jl, ModelingToolkit, SciMLSensitivity, UDE, SINDy, Turing, Optimization.jl. Delegates ML/HPC to julia-ml-hpc and package engineering to julia-implementer.
   :model: sonnet
   :version: 4.3.2

.. agent:: julia-implementer
   :description: Julia package lifecycle lead: scaffolding, idiomatic code, tests, Documenter docs, exports, precompilation, profiling, debugging, audits, and releases.
   :model: sonnet
   :version: 4.3.2

.. agent:: julia-ml-hpc
   :description: Julia ML/HPC expert for Lux.jl, MLJ.jl, CUDA.jl, MPI.jl, and GNNLux. Delegates SciML/ODE to julia-pro.
   :model: sonnet
   :version: 4.3.2

.. agent:: pinn-engineer
   :description: Physics-informed AI for PINNs, NeuralPDE.jl, DeepXDE, BPINN/BNNODE, physics-constrained losses, and inverse PDEs.
   :model: sonnet
   :version: 4.3.2

.. agent:: python-pro
   :description: Python systems engineer for production Python, type-driven design, PyO3/Rust extensions, async, uv/ruff toolchain, and Zarr/HDF5 conversion jobs.
   :model: sonnet
   :version: 4.3.2

.. agent:: sci-workflow-engineer
   :description: Scientific LLM workflow engineer for JAX/Julia codegen prompts, experiment templates, scientific RAG, and AI-assisted pipelines.
   :model: sonnet
   :version: 4.3.2

.. agent:: ml-expert
   :description: Classical ML/MLOps with scikit-learn, XGBoost/LightGBM, Optuna, SHAP, and MLflow/W&B. Delegates DL to neural-network-master.
   :model: sonnet
   :version: 4.3.2

.. agent:: continuum-mechanics-engineer
   :description: Expert in FEM/FEA, constitutive modeling, DMA/rheology, transient networks (CAN/vitrimers), and nanocomposites.
   :model: opus
   :version: 4.3.2

Registered Commands
-------------------

Two slash commands are registered in ``plugin.json`` (``analyze-data`` and ``run-experiment``, since v4.0.0).
``md-sim`` and ``benchmark`` (since v4.1.0) and ``statistical-analysis`` (new in v4.3.0) are typed the same way but are workflow skills:

.. command:: md-sim
   :description: Molecular dynamics simulation setup, running, and trajectory analysis (GROMACS/OpenMM/JAX-MD).

.. command:: benchmark
   :description: Scientific code benchmarking across backends and hardware targets, with comparison reports.

.. command:: statistical-analysis
   :description: Group comparisons on independent units, effect sizes, intervals, equivalence and sample size, with a JAX script and Julia recipes.

.. command:: analyze-data
   :description: Analyze data files with statistical tests, visualization, and reproducible reporting. Runs only when typed.

.. command:: run-experiment
   :description: Design and execute computational experiments with hypothesis tracking.

The legacy ``paper-review`` command moved to ``research-suite`` and was then removed in favor of the ``scientific-review`` skill (produces a ``.docx`` deliverable with journal-specific adaptation — strictly better output).

Hub Skills
----------

Skills use a hub architecture: 22 skills registered in ``plugin.json`` (19 hubs and the ``md-sim``, ``benchmark`` and ``statistical-analysis`` workflow skills) route to 144 specialized sub-skills. Hubs
overlap by design — a sub-skill reachable from several hubs is listed under each; counts below are per-hub routing
fan-out, not disjoint partitions. ``science-hub`` is the top-level router.

Hub: science-hub (1 sub-skill)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Top-level router for all scientific computing topics.

Routes to hubs: ``nonlinear-dynamics``, ``jax-computing``, ``julia-language``, ``julia-ml-and-dl``, ``sciml-and-diffeq``, ``statistical-physics``, ``deep-learning``, ``ml-and-data-science``, ``llm-and-ai``, ``ml-deployment``, ``advanced-simulations``, ``simulation-and-hpc``, ``continuum-mechanics-and-rheology``, ``research-and-domains``, ``bayesian-inference``, ``time-series-analysis``; to the ``md-sim`` and ``statistical-analysis`` skills

- ``correlation-analysis`` — Second-tier hub for correlation functions: math foundations, physical systems, computational methods, experimental data

Sub-hub: correlation-analysis (under science-hub; 7 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Measured scattering and correlation data. ``science-hub`` also opens ``gisaxs-dwba-fitting`` and ``rheo-xpcs`` directly.

- ``correlation-math-foundations`` — Two-point functions, cumulants, Fourier/Laplace transforms, Wiener-Khinchin
- ``correlation-physical-systems`` — Condensed matter, soft matter, biological, non-equilibrium correlations
- ``correlation-computational-methods`` — FFT-based autocorrelation, multi-tau correlators, JAX-accelerated GPU
- ``correlation-experimental-data`` — DLS, SAXS/SANS, XPCS, FCS, rheology data interpretation
- ``gisaxs-dwba-fitting`` — GISAXS Born versus DWBA modelling, Yoneda band, BornAgain set-up and fits
- ``rheo-xpcs`` — XPCS under shear or flow: advective decorrelation envelope, oscillatory, start-up and step protocols
- ``saxs-waxs-reduction`` — In situ SAXS/WAXS planning, reduction, anisotropy and orientation

Hub: jax-computing (6 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Meta-orchestrator for JAX scientific computing.

Routes to hubs: ``bayesian-inference``

- ``jax-mastery`` — JIT, vmap, grad, pmap, functional transformations
- ``jax-core-programming`` — Pytrees, custom primitives, XLA operations, device memory
- ``jax-optimization-pro`` — Optax, custom schedules, Optimistix least squares, convergence diagnostics
- ``jax-bayesian-pro`` — JAX-specific NumPyro integration and GPU-accelerated sampling
- ``jax-diffeq-pro`` — Diffrax solvers, neural ODEs, stiff systems, adjoint methods
- ``jax-physics-applications`` — JAX-MD, JAX-CFD, PINNs, differentiable physics

Hub: julia-language (24 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Meta-orchestrator for Julia language and ecosystem.

Routes to sub-hub: ``julia-mastery``

- ``core-julia-patterns`` — Broadcasting, comprehensions, closures, standard library
- ``package-management`` — Pkg.jl, Project.toml, Manifest.toml, environments
- ``package-development-workflow`` — PkgTemplates.jl, documentation, versioning, registration
- ``compiler-patterns`` — PackageCompiler.jl, system images, standalone executables
- ``performance-tuning`` — @btime, memory allocation, SIMD, threading, type stability
- ``julia-testing-patterns`` — Test.jl, Aqua.jl, JET.jl static analysis
- ``ci-cd-patterns`` — GitHub Actions for Julia: test matrix, coverage, releases
- ``julia-scientific-data`` — CSV, Arrow, DataFrames, HDF5, Zarr, FFT/DSP and long-memory series in Float64
- ``visualization-patterns`` — Makie.jl, Plots.jl, interactive and publication-quality figures
- ``web-development-julia`` — Genie.jl, HTTP.jl, REST APIs
- ``julia-hpc-distributed`` — Distributed.jl, MPI.jl, SLURM, multi-node parallelism
- ``interop-patterns`` — PythonCall.jl, RCall.jl, CxxWrap.jl, cross-language data exchange
- ``ecosystem-selection`` — Choosing optimal Julia packages for a domain
- ``generating-julia-package`` — Project environments, package layouts, UUIDs, and pre-registration checks.
- ``developing-julia-package`` — Idiomatic package code: module layout, dispatch, types, formatting, docstrings.
- ``auditing-julia-package-practices`` — Evidence-based package review with prioritized findings and go/no-go.
- ``documenting-julia-package`` — Documenter.jl: makedocs, doctests, GitHub Pages deployment.
- ``fixing-julia-exports`` — Trim a package's public API: explicit test imports, `public`, deprecation.
- ``precompiling-julia-package`` — Measure and reduce load/first-call latency with PrecompileTools.jl.
- ``profiling-julia-performance`` — Diagnose slow runtime, type instability, allocations with Profile, JET.jl, AllocCheck.jl.
- ``debugging-julia`` — Non-interactive diagnosis of exceptions and wrong results: traces, `@code_typed`, JET.
- ``creating-julia-app`` — CLI apps and MCP servers with `@main` and `[apps]`.
- ``testing-julia-package`` — Test projects (workspace or extras), `Pkg.test()`, focused and parallel runs.
- ``using-juliacheck`` — Rule-based static checks with JuliaCheck.jl.

Sub-hub: julia-mastery (under julia-language; 21 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Master the Julia language for scientific computing.

Routes to hubs: ``nonlinear-dynamics``, ``parallel-computing``

- ``core-julia-patterns`` — Broadcasting, comprehensions, closures, standard library
- ``sciml-ecosystem`` — Package selection guide for DifferentialEquations.jl, ModelingToolkit, Optimization.jl
- ``differential-equations`` — ODE/SDE/PDE solvers, callbacks, ensemble simulations
- ``modeling-toolkit`` — Symbolic differential equations, automatic simplification
- ``neural-pde`` — NeuralPDE.jl: PINNs with ModelingToolkit
- ``turing-model-design`` — Turing.jl: probabilistic models, Julia-native Bayesian workflows
- ``performance-tuning`` — @btime, memory allocation, SIMD, threading, type stability
- ``package-development-workflow`` — PkgTemplates.jl, documentation, versioning, registration
- ``variational-inference-patterns`` — ELBO, mean-field, normalizing flows, amortized inference
- ``optimization-patterns`` — Optimization.jl for parameter estimation and inverse problems
- ``jump-optimization`` — JuMP.jl: LP, QP, NLP, MIP with HiGHS, Ipopt
- ``mcmc-diagnostics`` — R-hat, ESS, BFMI, trace plots, ArviZ convergence diagnostics
- ``julia-testing-patterns`` — Test.jl, Aqua.jl, JET.jl static analysis
- ``package-management`` — Pkg.jl, Project.toml, Manifest.toml, environments
- ``catalyst-reactions`` — Chemical reaction networks, deterministic and stochastic simulations
- ``visualization-patterns`` — Makie.jl, Plots.jl, interactive and publication-quality figures
- ``web-development-julia`` — Genie.jl, HTTP.jl, REST APIs
- ``sciml-modern-stack`` — Lux.jl neural networks, SciMLSensitivity adjoint methods, UDEs, DEQ
- ``interop-patterns`` — PythonCall.jl, RCall.jl, CxxWrap.jl, cross-language data exchange
- ``ci-cd-patterns`` — GitHub Actions for Julia: test matrix, coverage, releases
- ``compiler-patterns`` — PackageCompiler.jl, system images, standalone executables

Hub: julia-ml-and-dl (10 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Meta-orchestrator for Julia ML and deep learning.

- ``julia-neural-networks`` — Flux.jl and Lux.jl: model definition, training loops
- ``julia-neural-architectures`` — CNNs, RNNs, Transformers in Flux/Lux
- ``julia-training-diagnostics`` — Loss curves, gradient norms, convergence monitoring
- ``julia-ad-backends`` — Zygote.jl, Enzyme.jl, ForwardDiff.jl, DifferentiationInterface.jl
- ``julia-gpu-kernels`` — CUDA.jl, KernelAbstractions.jl, custom GPU kernels
- ``julia-graph-neural-networks`` — GraphNeuralNetworks.jl: GCN, GAT, message passing
- ``julia-neural-operators`` — Fourier neural operators and DeepONets with NeuralOperators.jl
- ``julia-reinforcement-learning`` — ReinforcementLearning.jl: DQN, PPO, environments
- ``julia-ml-pipelines`` — MLJ.jl: data pipelines, cross-validation, tuning
- ``julia-model-deployment`` — ONNX export, HTTP.jl serving, PackageCompiler sysimages

Hub: sciml-and-diffeq (13 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Meta-orchestrator for Scientific Machine Learning and differential equations in Julia.

- ``sciml-ecosystem`` — Package selection guide for DifferentialEquations.jl, ModelingToolkit, Optimization.jl
- ``sciml-modern-stack`` — Lux.jl neural networks, SciMLSensitivity adjoint methods, UDEs, DEQ
- ``differential-equations`` — ODE/SDE/PDE solvers, callbacks, ensemble simulations
- ``modeling-toolkit`` — Symbolic differential equations, automatic simplification
- ``optimization-patterns`` — Optimization.jl for parameter estimation and inverse problems
- ``neural-pde`` — NeuralPDE.jl: PINNs with ModelingToolkit
- ``bayesian-pinn`` — BNNODE / BayesianPINN (extracted from neural-pde for budget management) *(new in v3.1.4)*
- ``julia-nonlinear-linear-solvers`` — NonlinearSolve.jl, LinearSolve.jl, Krylov methods, boundary-value problems
- ``catalyst-reactions`` — Chemical reaction networks, deterministic and stochastic simulations
- ``jump-optimization`` — JuMP.jl: LP, QP, NLP, MIP with HiGHS, Ipopt
- ``equation-discovery`` — SINDy, DataDrivenDiffEq.jl, PySINDy, sparse regression
- ``bifurcation-analysis`` — Numerical continuation, codim-1/2 bifurcations, normal forms; BifurcationKit.jl engine, AUTO-07p as the alternative
- ``bayesian-ude-workflow`` — Turing + DiffEq + Lux staged pipeline for Bayesian Universal Differential Equations *(new in v3.1.4)*

Hub: nonlinear-dynamics (10 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Meta-orchestrator for nonlinear dynamics analysis.

Routes to hubs: ``continuum-mechanics-and-rheology``, ``bayesian-inference``, ``time-series-analysis``

- ``bifurcation-analysis`` — Numerical continuation, codim-1/2 bifurcations, normal forms; BifurcationKit.jl engine, AUTO-07p as the alternative
- ``chaos-attractors`` — Lyapunov exponents, attractor reconstruction, fractal dimension, recurrence
- ``network-coupled-dynamics`` — Kuramoto synchronization, master stability, chimera states, epidemic models
- ``pattern-formation`` — Turing instability, dispersion relations, spiral waves, amplitude equations
- ``equation-discovery`` — SINDy, DataDrivenDiffEq.jl, PySINDy, sparse regression
- ``jax-julia-interop`` — Bridge JAX and Julia SciML ecosystems via PythonCall.jl
- ``bayesian-ude-workflow`` — Turing + DiffEq + Lux staged pipeline for Bayesian Universal Differential Equations *(new in v3.1.4)*
- ``memory-variable-dynamics`` — Prony, internal-variable, fractional and hysteron memory models written as first-order ODEs; Kovacs and stiffness checks, identifying protocols
- ``interacting-hysteron-simulation`` — Interacting two-state hysterons: avalanche update, return-point-memory tests, state-transition graph, multi-period cycles
- ``physical-learning-systems`` — Coupled / contrastive Hebbian learning in physical networks, plasticity and memory in disordered materials

Hub: statistical-physics (12 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Statistical mechanics and soft matter: equilibrium and non-equilibrium theory, stochastic dynamics, active matter, aging and physical learning.

Routes to hubs: ``advanced-simulations``, ``science-hub``

- ``stochastic-dynamics`` — Master equations, Fokker-Planck direct PDE methods, Langevin, Green-Kubo, jump-diffusion SDEs *(Fokker-Planck v3.1.5)*
- ``non-equilibrium-theory`` — Fluctuation theorems, entropy production, linear response, BAR/Jarzynski/MBAR with pymbar worked example *(BAR example v3.1.7)*
- ``active-matter`` — Self-propelled particles, flocking, MIPS, bio-inspired materials
- ``correlation-analysis`` — Second-tier hub for correlation functions: math foundations, physical systems, computational methods, experimental data
- ``multiscale-modeling`` — Coarse-graining, DPD
- ``rare-events-sampling`` — Large-deviation theory, cloning / importance splitting, SOC / sandpile / avalanche statistics *(new in v3.1.4)*
- ``extreme-value-statistics`` — GEV/GPD/Hill/Pickands/POT, return levels, non-stationary EVT *(new in v3.1.4)*
- ``glass-and-collective-dynamics`` — Glassy relaxation, jamming, aging, cooperative dynamics, percolation in disordered media
- ``physical-learning-systems`` — Coupled / contrastive Hebbian learning in physical networks, plasticity and memory in disordered materials
- ``stimuli-responsive-autonomous-materials`` — Mechanophores, liquid crystal elastomers, self-oscillating gels, material feedback design
- ``interacting-hysteron-simulation`` — Interacting two-state hysterons: avalanche update, return-point-memory tests, state-transition graph, multi-period cycles
- ``equilibrium-statistical-mechanics`` — Ensembles, partition functions, phase transitions, finite-size scaling, Monte Carlo sampling

Hub: advanced-simulations (8 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

MD setup, ML force fields, multiscale modeling, trajectory analysis, rare-event sampling, and non-equilibrium transport.

Routes to hubs: ``continuum-mechanics-and-rheology``

- ``md-simulation-setup`` — GROMACS/LAMMPS force fields, equilibration protocols
- ``ml-force-fields`` — NequIP, MACE, DeePMD, active learning workflows
- ``multiscale-modeling`` — Coarse-graining, DPD
- ``trajectory-analysis`` — MDAnalysis, RMSD, RDF, free energy, clustering
- ``vitrimer-bond-swap-simulation`` — Choosing the exchange model for bond-swap and exchangeable-bond networks, what LAMMPS bond/swap does, pre-production checks
- ``rare-events-sampling`` — Large-deviation theory, cloning / importance splitting, SOC / sandpile / avalanche statistics *(new in v3.1.4)*
- ``non-equilibrium-theory`` — Fluctuation theorems, entropy production, linear response, BAR/Jarzynski/MBAR with pymbar worked example *(BAR example v3.1.7)*
- ``stochastic-dynamics`` — Master equations, Fokker-Planck direct PDE methods, Langevin, Green-Kubo, jump-diffusion SDEs *(Fokker-Planck v3.1.5)*

Hub: simulation-and-hpc (8 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Meta-orchestrator for simulation, HPC, and computational methods.

Routes to hubs: ``advanced-simulations``, ``statistical-physics``, ``parallel-computing``, ``time-series-analysis``

- ``md-simulation-setup`` — GROMACS/LAMMPS force fields, equilibration protocols
- ``trajectory-analysis`` — MDAnalysis, RMSD, RDF, free energy, clustering
- ``ml-force-fields`` — NequIP, MACE, DeePMD, active learning workflows
- ``gpu-acceleration`` — CUDA, ROCm, JAX pmap, GPU-optimized algorithms
- ``numerical-methods-implementation`` — Finite difference/element, spectral methods, iterative solvers
- ``signal-processing`` — FFT, filtering, spectral estimation, wavelet transforms
- ``advanced-optimization`` — Genetic algorithms, simulated annealing, basin hopping
- ``control-theory`` — PID, LQR, MPC, stability analysis

Hub: parallel-computing (5 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Implement high-performance parallel computing across CPUs and GPUs using Python (CUDA/CuPy) and Julia (CUDA.jl/Distributed.jl).

- ``ecosystem-selection`` — Choosing optimal Julia packages for a domain
- ``gpu-acceleration`` — CUDA, ROCm, JAX pmap, GPU-optimized algorithms
- ``numerical-methods-implementation`` — Finite difference/element, spectral methods, iterative solvers
- ``julia-hpc-distributed`` — Distributed.jl, MPI.jl, SLURM, multi-node parallelism
- ``julia-gpu-kernels`` — CUDA.jl, KernelAbstractions.jl, custom GPU kernels

Hub: continuum-mechanics-and-rheology (9 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Meta-orchestrator for continuum mechanics, FEM/FEA, constitutive modeling, rheology/DMA, transient networks, and nanocomposites.

Routes to hubs: ``statistical-physics``, ``science-hub``

- ``fem-fea`` — Weak-form formulation, mesh strategy, element selection, convergence; FEniCS, scikit-fem, Gridap.jl, Ferrite.jl
- ``graph-theory`` — Spectral graph theory, graph algorithms, network topology metrics
- ``constitutive-equations`` — Linear elasticity, hyperelasticity (Neo-Hookean, Mooney-Rivlin, Ogden), viscoelasticity (Maxwell, Kelvin-Voigt, Prony series)
- ``dma-rheology`` — Storage/loss modulus, tan delta, oscillatory shear, shear vs extensional flow curves
- ``harmonic-response-superposition`` — Complex modulus under sinusoidal loading, WLF equation, time-temperature superposition master curves
- ``transient-networks-and-can`` — Physical gels and covalent adaptable networks (vitrimers): sticky Rouse, Green-Tobolsky, bond-exchange kinetics
- ``nanocomposites-and-adaptive-materials`` — Effective-medium theory (Halpin-Tsai, Mori-Tanaka), percolation-aware property prediction, self-healing composites
- ``polymer-network-synthesis`` — Exchange chemistry, gel point, synthesis routes, characterization
- ``dielectric-spectroscopy`` — Broadband dielectric spectroscopy, Havriliak-Negami analysis

Hub: bayesian-inference (14 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Meta-orchestrator for Bayesian inference and probabilistic programming.

Routes to hubs: ``nonlinear-dynamics``, ``continuum-mechanics-and-rheology``

- ``numpyro-core-mastery`` — NumPyro: NUTS/HMC, SVI, hierarchical models, GPU inference
- ``turing-model-design`` — Turing.jl: probabilistic models, Julia-native Bayesian workflows
- ``consensus-mcmc-pigeons`` — Pigeons.jl non-reversible parallel tempering for multimodal posteriors *(new in v3.1.4)*
- ``consensus-monte-carlo`` — Data-parallel divide-and-conquer NumPyro inference (Scott 2016)
- ``bayesian-ude-workflow`` — Turing + DiffEq + Lux staged pipeline for Bayesian Universal Differential Equations *(new in v3.1.4)*
- ``bayesian-sindy-workflow`` — Horseshoe-prior Bayesian SINDy with 5-stage Lorenz-63 worked example (NumPyro + NUTS + ArviZ PSIS-LOO), prior-sensitivity analysis, and Turing UQ-SINDy sidebar *(new in v3.1.7 — extracted from equation-discovery to resolve 88% budget pressure)*
- ``bayesian-ude-jax`` — Python/JAX counterpart to Bayesian UDE via Diffrax + Equinox + NumPyro *(new in v3.1.4)*
- ``bayesian-pinn`` — BNNODE / BayesianPINN (extracted from neural-pde for budget management) *(new in v3.1.4)*
- ``point-processes`` — Hawkes processes, HSGP, Julia PointProcesses.jl, non-parametric Hawkes EM *(new in v3.1.4)*
- ``variational-inference-patterns`` — ELBO, mean-field, normalizing flows, amortized inference
- ``mcmc-diagnostics`` — R-hat, ESS, BFMI, trace plots, ArviZ convergence diagnostics
- ``relaxation-spectrum-inference`` — Relaxation spectra and kinetic rates from G(t), G*(ω), J(t) or conversion curves: representation, regulariser as prior, mode count, what to report
- ``jax-optimization-pro`` — Optax, custom schedules, Optimistix least squares, convergence diagnostics
- ``parameter-identifiability`` — Profile likelihood, Fisher information and prior contraction: whether the data determine the parameters

Hub: deep-learning (6 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Neural networks: architectures, mathematics, training diagnostics, experiments and distributed training.

Routes to hubs: ``ml-deployment``, ``julia-ml-and-dl``

- ``neural-architecture-patterns`` — CNNs, RNNs, Transformers, diffusion models, normalizing flows
- ``neural-network-mathematics`` — Universal approximation, optimization landscapes, generalization theory
- ``training-diagnostics`` — Loss curves, gradient pathologies, learning rate tuning
- ``model-optimization-deployment`` — Quantization, pruning, ONNX, TensorRT, mobile
- ``deep-learning-experimentation`` — Ablations, HPO, reproducibility, benchmarks
- ``advanced-ml-systems`` — Distributed training, mixed precision, gradient checkpointing

Hub: machine-learning (2 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Comprehensive Classical Machine Learning suite.

Routes to hubs: ``ml-deployment``; to the ``statistical-analysis`` skill

- ``advanced-ml-systems`` — Distributed training, mixed precision, gradient checkpointing
- ``data-wrangling-communication`` — Data cleaning, transformation, stakeholder communication

Hub: ml-and-data-science (7 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Meta-orchestrator for machine learning and data science.

Routes to hubs: ``machine-learning``, ``ml-deployment``; to the ``statistical-analysis`` skill

- ``data-analysis`` — Experimental correlation data (DLS, SAXS/SANS, rheology, microscopy): Green-Kubo relations, Bayesian fits, model validation
- ``data-wrangling-communication`` — Data cleaning, transformation, stakeholder communication
- ``scientific-visualization`` — Matplotlib, seaborn, plotly, domain-specific plots
- ``experiment-tracking`` — MLflow, Weights & Biases, DVC
- ``zarr-cloud-arrays`` — Zarr chunk design, parallel writes, NetCDF/HDF5 migration (Python and Julia)
- ``parameter-identifiability`` — Profile likelihood, Fisher information and prior contraction for fits of relaxation and kinetics data
- ``jax-optimization-pro`` — Optax, custom schedules, Optimistix least squares, convergence diagnostics

Hub: time-series-analysis (2 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Forecasting and analysis of regularly sampled series: ARIMA/SARIMA, GARCH, STL, stationarity tests, change-point and anomaly detection.

- ``point-processes`` — Hawkes processes, HSGP, Julia PointProcesses.jl, non-parametric Hawkes EM *(new in v3.1.4)*
- ``extreme-value-statistics`` — GEV/GPD/Hill/Pickands/POT, return levels, non-stationary EVT *(new in v3.1.4)*

Hub: ml-deployment (6 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Meta-orchestrator for ML model deployment and operations.

Routes to hubs: ``deep-learning``

- ``model-deployment-serving`` — FastAPI, TorchServe, Triton, BentoML, REST/gRPC
- ``model-optimization-deployment`` — Quantization, pruning, ONNX, TensorRT, mobile
- ``ml-engineering-production`` — Type-safe code, testing, data pipelines, monitoring, drift
- ``ml-pipeline-workflow`` — Airflow, Prefect, Metaflow, automated retraining
- ``devops-ml-infrastructure`` — Docker, Kubernetes, GPU provisioning, cloud ML
- ``federated-learning`` — Federated averaging (Flower), differential privacy (Opacus)

Hub: llm-and-ai (5 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Meta-orchestrator for LLM integration into scientific workflows and AI engineering.

- ``llm-application-dev`` — LLM-powered apps: API integration, streaming, tool use, agents
- ``llm-evaluation`` — Benchmarks, LLM-as-judge, human evaluation, quality metrics
- ``langchain-architecture`` — LangChain/LangGraph: chains, agents, memory, tools
- ``rag-implementation`` — Vector stores, chunking, re-ranking, hybrid retrieval
- ``nlp-fundamentals`` — Tokenization, embeddings, NER, text classification

Sub-hub: python-development (under research-and-domains; 5 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Master modern Python systems engineering for scientific computing.

- ``type-driven-design`` — Protocols, Generics, static analysis with pyright/mypy
- ``rust-extensions`` — PyO3/maturin high-performance Python extensions
- ``modern-concurrency`` — asyncio TaskGroups, threading, multiprocessing
- ``robust-testing`` — Property-based, metamorphic, and tolerance-aware testing for scientific code
- ``python-packaging-advanced`` — uv workspaces, monorepos, reproducible builds

Hub: research-and-domains (15 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Specialized scientific domains, scientific Python systems, and AI-research methods not covered by the other hubs.

Routes to sub-hub: ``python-development``. Soft-matter and materials questions go to ``statistical-physics``, ``continuum-mechanics-and-rheology``, ``advanced-simulations`` or ``science-hub``, study design to ``research-hub`` (research-suite)

- ``self-improving-ai`` — Research overview for autonomous self-improvement
- ``dspy-basics`` — Depth-skill companion for DSPy programmatic prompt optimization
- ``rlaif-training`` — Depth-skill companion for Constitutional AI / RLAIF / DPO
- ``python-packaging-advanced`` — uv workspaces, monorepos, reproducible builds
- ``rust-extensions`` — PyO3/maturin high-performance Python extensions
- ``type-driven-design`` — Protocols, Generics, static analysis with pyright/mypy
- ``modern-concurrency`` — asyncio TaskGroups, threading, multiprocessing
- ``pyside6-scientific-gui`` — PySide6 + PyQtGraph front ends for numerical code
- ``robust-testing`` — Property-based, metamorphic, and tolerance-aware testing for scientific code
- ``quantum-computing`` — Qiskit, PennyLane, VQE/QAOA
- ``bioinformatics`` — Genomics, proteomics, BioPython
- ``computer-vision`` — Image processing, detection, Vision Transformers
- ``reinforcement-learning`` — Gymnasium, Stable-Baselines3
- ``symbolic-math`` — SymPy, CAS, algebraic solvers
- ``xas-xes-spectroscopy`` — XANES, EXAFS, XES planning and analysis

Hooks
-----

3 hook events with Python script implementations (``hooks/hooks.json``):

- ``SessionStart`` — Detect whether JAX, an NVIDIA GPU and Julia are present
- ``UserPromptSubmit`` — Hint the matching hub skill when the prompt matches its domain (not on unrelated prompts)
- ``PostToolUse`` — NaN/Inf check on compute job output (numerical integrity)

(``ExecutionError`` was removed in v3.4.0 — not supported by the CC v2.1.126 CLI event schema. ``PreToolUse`` is not wired in ``hooks.json``.)
