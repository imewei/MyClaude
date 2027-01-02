Integration Map
===============

How the 3 MyClaude suites (27 agents, 46 registered skills (hubs and workflow skills) routing to 193 sub-skills) connect to each other and to external tools.

Suite Dependencies
------------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Suite
     - Integrates With
   * - **dev-suite**
     - science-suite (``ml-expert``; ``eng-feature-dev`` dispatches its agents; ``dev-hub`` routes to ``science-hub``) and research-suite (``research-expert`` for statistical rigor; ``dev-hub`` routes to ``research-hub``, ``/paper-implement`` and ``/replicate``). Internal: the 6 original agents hand work to each other through the main session; the 6 ``ecc``-adopted ``/review-pr`` fan-out agents (``code-reviewer``, ``comment-analyzer``, ``pr-test-analyzer``, ``silent-failure-hunter``, ``type-design-analyzer``, ``code-simplifier``) run as that command's parallel passes, not standalone (except ``code-simplifier``, also used by ``/refactor-clean``), and point to the ``code-review`` skill (``code-reviewer`` also to ``quality-specialist``) for general-purpose review.
   * - **research-suite**
     - science-suite (JAX/Julia/MD delegation from research-spark-orchestrator for the optional prototype and theory tracks; ``research-expert`` hands paper implementation to science-suite agents; statistical-physicist, simulation-expert, continuum-mechanics-engineer and other agents review the physics of a ``research-proposal``, two rounds, relayed by the main session; ``statistical-analysis`` computes sample sizes and tests). dev-suite (``eng-feature-dev``, ``/test-generate`` and ``docs`` for a prototype that becomes maintained code). 6 registered skills (``research-spark``, ``research-hub``, ``scientific-review``, ``daily-research-journal``, ``lit-review``, ``research-proposal``) route to 15 sub-skills (the 7 research-spark stage skills, ``research-practice`` + 5 methodology specialists, the ``_research-commons`` resource hub, and ``beamtime-experiment-log``). MCP: see below.
   * - **science-suite**
     - dev-suite (audits, CI, observability), research-suite (``research-expert`` for figures and literature review; in return, research-spark sends its prototype and theory work to science-suite agents). Internal: julia-pro <-> julia-ml-hpc (SciML vs ML/HPC boundary), neural-network-master <-> julia-ml-hpc (theory vs Julia impl). 22 registered skills route to 144 sub-skills.

MCP Server Roles
----------------

No suite ships an MCP server, and the agents' tool lists contain no MCP tools. Two research-suite skills use one that you
install yourself:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Server
     - Needed
     - Used By
   * - **netnewswire-mcp**
     - Required
     - ``daily-research-journal``, to read RSS feeds and, if turned on, mark them as read
   * - **Context7**
     - Optional
     - ``scientific-review``, as an alternative to web search for journal guidelines

Intra-Suite Delegation Patterns
-------------------------------

An agent cannot start another one. It names the next agent in its reply and the main session dispatches it.

**dev-suite** (12 agents): The 6 original agents name each other for hand-off, plus a separate fan-out cluster:

- sre-expert -> software-architect (reliability/infrastructure -> architecture)
- quality-specialist <-> software-architect (validation <-> design)
- automation-engineer <-> sre-expert (CI/CD <-> deployment and monitoring)
- documentation-expert -> software-architect (docs -> interface design)
- app-developer <-> software-architect (frontend <-> API design); app-developer -> quality-specialist (end-to-end tests, security, accessibility)
- ``/review-pr`` -> code-reviewer, comment-analyzer, pr-test-analyzer, silent-failure-hunter, type-design-analyzer, code-simplifier: one-way fan-out dispatch, no cross-delegation between the six; each points to the ``code-review`` skill for the broader review, and code-reviewer also names quality-specialist

**research-suite** (2 agents): Pipeline-gated, with optional hand-offs to science-suite.

- research-spark-orchestrator → research-expert: Off-pipeline methodology questions
- research-spark-orchestrator → jax-pro / julia-pro / simulation-expert (science-suite): optional prototype track (numerical prototype) implementation
- research-spark-orchestrator → nonlinear-dynamics-expert / statistical-physicist (science-suite): optional theory track
- research-expert → research-spark-orchestrator: The user's own rough idea
- research-expert → science-suite agents: Implementation work; a sample size or a test on its own belongs to the ``statistical-analysis`` skill (science-suite)

**science-suite** (13 agents): Hub-and-spoke with domain boundaries.

- julia-pro / julia-ml-hpc -> julia-implementer: modeling and ML code → package lifecycle (tests, docs, exports, release)
- python-pro: Zarr/HDF5 conversion jobs (zarr-cloud-arrays via the ml-and-data-science hub); julia-pro covers Zarr.jl
- julia-pro <-> julia-ml-hpc: SciML/ODE boundary — julia-pro owns UDEs and Lux.jl-for-physics; julia-ml-hpc owns ML training, GPU, and HPC
- neural-network-master → julia-ml-hpc: DL theory → Julia implementation
- ml-expert → julia-ml-hpc: Python ML → Julia ML pipelines
- simulation-expert → julia-ml-hpc: HPC → Julia GPU kernels
- nonlinear-dynamics-expert → julia-pro / jax-pro: Theory → implementation
- statistical-physicist → jax-pro: Theory → JAX implementation
- ``statistical-analysis`` skill → jax-pro / julia-pro / statistical-physicist: Long analyses; the caller passes the path of the skill file, the independent unit and the planned comparison

Skill Coverage
~~~~~~~~~~~~~~

All 46 registered skills (hubs and workflow skills) route to 193 sub-skills:

.. list-table::
   :header-rows: 1
   :widths: 25 15 15 15 30

   * - Suite
     - Agents
     - Registered Skills
     - Sub-Skills
     - Reached Through
   * - dev-suite
     - 12
     - 18
     - 34
     - hubs and workflow skills; 6 domain agents and 6 ``/review-pr`` fan-out agents
   * - research-suite
     - 2
     - 6
     - 15
     - scientific-review, lit-review, research-proposal and daily-research-journal standalone + research-spark pipeline + research-practice (reached via research-hub)
   * - science-suite
     - 13
     - 22
     - 144
     - 19 hubs and 3 workflow skills

Official Plugin Agents
----------------------

18 agents from 8 official plugins complement the 27 MyClaude agents.

Key integration patterns:

- **Build + Review**: MyClaude agents produce code, official plugin agents validate it.
- **Quality Gate Enhancers**: Run ``/review-pr`` for automated pull request review.
- **Agent SDK**: Use agent-sdk-dev verifiers alongside ``@sci-workflow-engineer`` for SDK projects.
