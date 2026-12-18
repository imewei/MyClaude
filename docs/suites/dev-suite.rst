Dev Suite
=========

Full-stack engineering, infrastructure, CI/CD, quality assurance, and debugging. Uses the :term:`Hub Skill` architecture with 26 registered skills routing to 34 sub-skills. Merges engineering, infrastructure, and quality capabilities into a single development powerhouse.

**Version:** 4.1.0 | **12 Agents** | **9 Registered Commands** | **26 Registered Skills → 34 Sub-skills** | **7 Hook Events**

Agents
------

.. agent:: software-architect
   :description: Expert in designing scalable backend systems, microservices, and high-performance APIs (REST/GraphQL/gRPC).
   :model: opus
   :version: 4.1.0

.. agent:: app-developer
   :description: Expert in building high-quality applications for Web, iOS, and Android. Masters React, Next.js, Flutter, and React Native.
   :model: sonnet
   :version: 4.1.0

.. agent:: automation-engineer
   :description: Expert in automating software delivery pipelines and optimizing Git collaboration workflows.
   :model: sonnet
   :version: 4.1.0

.. agent:: quality-specialist
   :description: Expert in ensuring software quality through rigorous code reviews, security audits, and test automation strategies.
   :model: opus
   :version: 4.1.0

.. agent:: sre-expert
   :description: Reliability Consultant expert in system reliability, observability, and incident response.
   :model: sonnet
   :version: 4.1.0

.. agent:: documentation-expert
   :description: Expert in creating clear, comprehensive, and accurate technical documentation and tutorials.
   :model: haiku
   :version: 4.1.0

.. agent:: code-reviewer
   :description: /review-pr fan-out pass — full CRITICAL-to-LOW security/quality checklist over a diff. Not standalone; adopted from ecc.
   :model: sonnet
   :version: 4.1.0

.. agent:: comment-analyzer
   :description: /review-pr fan-out pass — comment accuracy and rot risk. Not standalone; adopted from ecc.
   :model: haiku
   :version: 4.1.0

.. agent:: pr-test-analyzer
   :description: /review-pr fan-out pass — PR test coverage quality and completeness. Not standalone; adopted from ecc.
   :model: sonnet
   :version: 4.1.0

.. agent:: silent-failure-hunter
   :description: /review-pr fan-out pass — swallowed errors, empty catches, dangerous fallbacks. Not standalone; adopted from ecc.
   :model: sonnet
   :version: 4.1.0

.. agent:: type-design-analyzer
   :description: /review-pr fan-out pass — whether types make illegal states harder to represent. Not standalone; adopted from ecc.
   :model: sonnet
   :version: 4.1.0

.. agent:: code-simplifier
   :description: /review-pr fan-out pass, or standalone via /refactor-clean — simplifies code without behavior change. Adopted from ecc.
   :model: sonnet
   :version: 4.1.0

Registered Commands
-------------------

``/docs``, ``/eng-feature-dev`` and ``/fix-commit-errors`` are typed the same way but are workflow skills since
v4.1.0 (a skill directory can carry reference files and scripts). ``/commit`` and ``/fix-commit-errors`` are
user-invoked only.

.. command:: /commit
   :description: Intelligent git commit with automated analysis, quality validation, and atomic commit enforcement.

.. command:: /docs
   :description: Unified documentation management — generate, update, and sync.

.. command:: /double-check
   :description: Multi-dimensional validation with automated testing and security scanning.

.. command:: /eng-feature-dev
   :description: End-to-end feature development with customizable methodologies and deployment strategies.

.. command:: /fix-commit-errors
   :description: Diagnose and fix CI/CD failures by analyzing logs, applying fixes, and rerunning workflows.

.. command:: /modernize
   :description: Legacy code migration using Strangler Fig pattern with incremental modernization.

.. command:: /refactor-clean
   :description: Analyze and refactor code to improve quality, maintainability, and SOLID principles.

.. command:: /review-pr
   :description: Comprehensive multi-agent PR review — 6-agent parallel fan-out, report-only.

.. command:: /run-all-tests
   :description: Iteratively run and fix all tests until zero failures with AI-driven RCA.

.. command:: /smart-debug
   :description: Intelligent debugging with multi-mode execution and automated RCA.

.. command:: /test-generate
   :description: Generate comprehensive test suites with scientific computing support.

.. command:: /workflow-automate
   :description: Automated CI/CD workflow generation for GitHub Actions and GitLab CI.

Hub Skills
----------

Skills use a hub architecture: 26 registered skills (hubs and workflow skills) route to 34 specialized sub-skills.

Hub: dev-hub (top-level router)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Entry-point router for the whole suite. Dispatches to the 12 domain hubs below
(``architecture-and-infra``, ``backend-patterns``, ``ci-cd-pipelines``,
``data-and-security``, ``dev-workflows``, ``observability-and-sre``,
``testing-and-quality``, ``two-brain-tui``, ``two-brain-gui``, ``three-brain-tui``, ``three-brain-gui``,
``three-brain-flow``,
``two-brain-flow``, ``herdr-plan``, ``herdr-build``, ``herdr-review``, ``herdr-tui-plan``,
``herdr-tui-build``, ``herdr-tui-review``, ``jev-skill-router``).

Hub: two-brain-tui (leaf hub)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Two-agent work inside Herdr TUI, including on HPC clusters: Claude implements
and arbitrates while Codex audits the same frozen change read-only, for
review, verification, debugging and cross-analysis. It does not run in the
Herdr GUI. Also reachable from ``dev-workflows``.

Hub: two-brain-gui (leaf hub)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The same four modes inside Herdr GUI on a laptop or desktop: Claude implements
and arbitrates while Codex audits read-only through
``hc``. It does not run under the Herdr TUI and shares no files with
``two-brain-tui``. Also reachable from ``dev-workflows``.

Hub: three-brain-tui (leaf hub)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Three-agent work inside Herdr TUI, including on HPC clusters: Claude implements
and arbitrates while Codex and OMP audit the same frozen change read-only, for
review, verification, debugging and cross-analysis. It does not run in the
Herdr GUI. Also reachable from ``dev-workflows``.

Hub: three-brain-gui (leaf hub)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The same four modes inside Herdr GUI on a laptop or desktop: Claude implements
and arbitrates while Codex and Antigravity (``agy``) audit read-only through
``hc``. It does not run under the Herdr TUI and shares no files with
``three-brain-tui``. Also reachable from ``dev-workflows``.

Hub: three-brain-flow (leaf hub)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Request-to-PR delivery inside Herdr GUI: a cross-model reviewed plan, a build by
the Claude lead in a git worktree, bounded review rounds by Codex plus ``agy`` or
OMP (picked by model family, quota and availability, with one failover per round),
and a draft pull request. ``scripts/flow.sh`` enforces the round caps and the ship
gate. Also reachable from ``dev-workflows``.

Hub: two-brain-flow (leaf hub)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The same request-to-PR delivery inside Herdr GUI with Claude and Codex only: Codex is
the one read-only reviewer of the plan and of the code, covering both review lenses.
There is no ``agy``, no OMP and no failover: a round Codex cannot finish has no review
and is disclosed in the pull request. It has its own ``scripts/flow.sh`` and shares no
run files with ``three-brain-flow``. Also reachable from ``dev-workflows``.

Hub: herdr-plan (leaf hub)
^^^^^^^^^^^^^^^^^^^^^^^^^^
Inside Herdr GUI: turns a task from the prompt into a spec and a plan with
``superpowers:brainstorming`` and ``superpowers:writing-plans`` in a git worktree under
``.claude/worktrees/``, has Codex review them read-only until it calls them ready, saves them in
``docs/superpowers/``, then commits, pushes and opens a pull request or merge request. The default roster is
Claude and Codex; ``agy`` and ``omp`` join only when the prompt names them, each reviewing independently.

Hub: herdr-build (leaf hub)
^^^^^^^^^^^^^^^^^^^^^^^^^^^
Inside Herdr GUI: runs a plan task by task with ``superpowers:subagent-driven-development``. After each task
the reviewers review it and the lead debugs and fixes until every agent confirms the task, then a draft
pull request is opened. ``scripts/herdr-flow.sh`` enforces the round caps and the ship gate.

Hub: herdr-review (leaf hub)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Inside Herdr GUI: review, verification, debugging and cross-analysis of an existing change by Codex, plus
``agy`` or ``omp`` when named. Every reviewer gets the same full lens.

Hubs: herdr-tui-plan, herdr-tui-build, herdr-tui-review (leaf hubs)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
The same three jobs inside Herdr TUI, including on HPC clusters, through the ``herdr`` CLI instead of ``hc``.
They share no run files with the GUI skills. ``herdr-tui-build`` sends heavy tests to the scheduler.

Hub: jev-skill-router (leaf hub)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Advisory skill selection through TypeSafe Jev, a decision model. ``scripts/route.py``
lists the skills the current agent can load, asks Jev to rank them in batches, checks a
short list closely, and returns one of ``ROUTE``, ``NO_SKILL``, ``REVIEW`` or
``UNAVAILABLE``. It needs a ``TYPESAFE_API_KEY``; without one, normal skill selection
continues. Three thresholds were retuned on a 60-intent labelled set for one
111-skill catalogue (``references/design.md``).

Hub: git-branch (leaf hub)
^^^^^^^^^^^^^^^^^^^^^^^^^^

Typed as ``/git-branch``. Full branch lifecycle: ``finish`` (review, commit, push,
merge direct or via PR/MR, sync, cleanup; the default action), ``clean`` (merged or
stale sweep), ``rollback`` (reset or revert) and ``worktree`` (add, list, remove,
prune, migrate). A command until v4.1.0; now a skill that loads one reference file
per action.

Hub: code-review (leaf hub)
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Typed as ``/code-review``. Single-pass review of local changes or a GitHub PR, with
the 6-step review process and checklists. A command until v4.1.0, merged with the
former ``code-review`` sub-skill; loads one reference file per mode. Also reachable
from ``testing-and-quality``.

Hub: backend-patterns (3 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

API design, error handling, and message queue patterns.

- ``api-design-principles`` — REST resource modeling, versioning, pagination, contracts
- ``error-handling-patterns`` — Exception hierarchies, retry, circuit breaker
- ``message-queue-patterns`` — Kafka, RabbitMQ, SQS, dead-letter queues

Hub: architecture-and-infra (7 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Clean Architecture, DDD, microservices, monorepos, containers, cloud, and migration.

- ``architecture-patterns`` — Clean/Hexagonal Architecture, DDD patterns
- ``microservices-patterns`` — Service boundaries, event-driven communication, Saga
- ``monorepo-management`` — Turborepo, Nx, pnpm workspaces
- ``systems-cli-engineering`` — Systems programming and CLI tool design
- ``containerization-patterns`` — Docker, Kubernetes deployments
- ``cloud-provider-patterns`` — AWS, GCP, Azure cloud-native architecture
- ``modernization-migration`` — Legacy migration and dependency upgrades

Hub: testing-and-quality (4 sub-skills + 1 hub)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Test automation, patterns, E2E, validation, and code review.

- ``test-automation`` — Test framework setup, runner configuration
- ``testing-patterns`` — Unit, integration, contract testing with mocks/fixtures
- ``e2e-testing-patterns`` — Playwright, Cypress, Selenium
- ``comprehensive-validation`` — Schema validation, data integrity, runtime assertions
- ``code-review`` (registered hub) — Structured review checklists, PR feedback standards

Hub: ci-cd-pipelines (4 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

GitHub Actions, GitLab CI, deployment strategies, security scanning, error resolution.

- ``github-actions-templates`` — Reusable workflows, composite actions, matrix builds
- ``gitlab-ci-patterns`` — DAG pipelines, runners, artifact management
- ``deployment-pipeline-design`` — Blue/green, canary, rolling deployments
- ``security-ci-template`` — SAST, dependency scanning, SBOM generation

Also linked: the diagnostic reference of ``fix-commit-errors`` (error categories and fix patterns). The
``/fix-commit-errors`` workflow itself is a registered, user-invoked skill, not a sub-skill of this hub.

Hub: observability-and-sre (5 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Monitoring, alerting, tracing, dashboards, and SLO implementation.

- ``observability-sre-practices`` — OpenTelemetry, Prometheus, Grafana, incident management
- ``prometheus-configuration`` — Scrape configs, recording rules, alert rules
- ``grafana-dashboards`` — Panels, variables, alerts, RED/USE methods
- ``distributed-tracing`` — OpenTelemetry, Jaeger, Tempo, context propagation
- ``slo-implementation`` — SLI/SLO definitions, error budgets, burn rate alerting

Hub: data-and-security (6 sub-skills)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Databases, SQL, caching, search, authentication, and secrets.

- ``database-patterns`` — ORM patterns, migrations, connection pooling
- ``sql-optimization-patterns`` — EXPLAIN analysis, indexing, N+1 elimination
- ``caching-patterns`` — Redis, Memcached, CDN, cache invalidation
- ``search-patterns`` — Elasticsearch, OpenSearch, full-text search
- ``auth-implementation-patterns`` — JWT, OAuth2, RBAC, session management
- ``secrets-management`` — Vault, AWS Secrets Manager, Azure Key Vault

Hub: dev-workflows (5 sub-skills + 4 hubs)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Git, documentation, Airflow pipelines, and debugging. Also routes to the
``two-brain-tui``, ``two-brain-gui``, ``three-brain-tui``, ``three-brain-gui``,
``three-brain-flow``, ``two-brain-flow`` and the six ``herdr-*`` hubs.

- ``git-workflow`` — Branch strategies, commit conventions, conflict resolution
- ``documentation-standards`` — README structure, API docs, ADRs
- ``airflow-scientific-workflows`` — DAG design, task dependencies, data pipelines
- ``debugging-toolkit`` — Systematic debugging methodology, profiler-guided diagnosis
- ``config-gc`` — Find and remove redundant, stale or orphaned items in ``~/.claude``, confirming each deletion

Hooks
-----

7 hook events:

- ``SessionStart`` — Auto-detect project stack (language, framework, test runner)
- ``UserPromptSubmit`` — Hint the matching hub skill when the prompt matches its domain (not on unrelated prompts)
- ``PostToolUse`` — Auto-lint after Write/Edit (ruff for Python, eslint for JS/TS)
- ``SubagentStop`` — Collect subagent results for orchestrated workflows
- ``TaskCompleted`` — Trigger validation checks on task completion
- ``SessionEnd`` — Persist structured progress summary for next session
- ``StopFailure`` — Capture context when /stop fails mid-operation

(``ExecutionError`` was removed in v3.4.0 — not supported by the CC v2.1.113 CLI event schema.)
