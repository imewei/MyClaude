Integration Patterns
====================

Patterns for combining agents and :term:`hub skills <Hub Skill>` across multiple suites to solve
cross-cutting concerns.

.. note::

   Since v3.1.0, skills use a two-tier :term:`Hub Skill` architecture (45 registered skills
   routing to 194 sub-skills). Cross-suite workflows invoke hub skills, which
   load the right sub-skill by reading its file. See :doc:`skill-routing`.

Cross-Suite Delegation
-----------------------

Key cross-suite patterns:

- **Performance optimization**: Combines ``@python-pro`` and
  ``@jax-pro`` from science-suite with ``@sre-expert`` from dev-suite.

- **HPC interoperability**: Bridges ``@julia-pro`` and
  ``@python-pro`` from science-suite with ``@software-architect`` from
  dev-suite.

- **Reproducible research**: Connects ``@research-expert`` from
  research-suite with ``@automation-engineer`` from dev-suite.

MCP Server Integration
----------------------

No suite ships an MCP server, and the agents' tool lists contain no MCP tools. Two research-suite skills
can use one you install yourself: ``daily-research-journal`` needs ``netnewswire-mcp``, and
``scientific-review`` can look up journal guidelines through Context7 instead of web search.

Official Plugin Integration
---------------------------

Official plugin agents (feature-dev, plugin-dev) can run alongside MyClaude domain
experts as quality gates; no MyClaude agent calls them. For pull requests, use
``/review-pr``.

The **Quality Gate Enhancers** pattern lets you add review agents to any
existing workflow.

Related
-------

- :doc:`/integration-map` — Suite dependencies, MCP roles, and skill coverage
- :doc:`/suites/dev-suite` — CI/CD and automation (18 registered skills → 34 sub-skills)
- :doc:`/glossary` — Hub Skill, Sub-Skill, and Routing Decision Tree definitions
