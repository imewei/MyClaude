---
name: dev-workflows
description: Use when asked to write docstrings, a README, a runbook or an ADR; to debug NaN/inf values or gradients, JAX tracer errors or Julia type instability; to choose a Git branching, rebase or merge-conflict approach; to design an Airflow DAG; or to audit and prune stale Claude Code skills, hooks, memory, permissions or MCP servers in ~/.claude (config cleanup). Also routes to the Herdr plan, build and review skills. To generate or update doc files for a module or project use /docs.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Open the target the tree selects before looking for inputs or answering.** This hub routes; the method, and which inputs it needs, are in the target. Read each sub-skill by its path; invoke the `herdr-*` skills with the Skill tool.

# Dev Workflows

Orchestrator for day-to-day development workflows and tooling. Routes to the appropriate specialized skill based on the version control, documentation, pipeline orchestration, or debugging need.

## Expert Agent

No dev-suite agent specializes in general debugging directly. For systematic pre-fix
debugging, defer to `superpowers:systematic-debugging` or `mattpocock-skills:diagnosing-bugs`;
for scientific-computing-specific debugging, see [Debugging Toolkit](../debugging-toolkit/SKILL.md).

## Core Skills

### [Git Workflow](../git-workflow/SKILL.md)
Branch strategies, commit conventions, rebase vs merge, and conflict resolution patterns.

### [Documentation Standards](../documentation-standards/SKILL.md)
README structure, API docs, ADRs, and documentation-as-code with automated publishing.

### [Airflow Scientific Workflows](../airflow-scientific-workflows/SKILL.md)
Airflow DAG design, task dependencies, sensor patterns, and data pipeline orchestration. Covers both scientific and general-purpose Airflow workflows.

### [Debugging Toolkit](../debugging-toolkit/SKILL.md)
Scientific-computing debugging: NaN/inf hunting, JAX tracer errors, Julia type instability, reproducibility isolation. General bugs go to `superpowers:systematic-debugging`.

### Herdr skills
Plan, build and review with Codex as the second agent, in the Herdr GUI ([herdr-plan](../herdr-plan/SKILL.md), [herdr-build](../herdr-build/SKILL.md), [herdr-review](../herdr-review/SKILL.md)) or the Herdr TUI ([herdr-tui-plan](../herdr-tui-plan/SKILL.md), [herdr-tui-build](../herdr-tui-build/SKILL.md), [herdr-tui-review](../herdr-tui-review/SKILL.md)).

### [Config GC](../config-gc/SKILL.md)
Human-in-the-loop garbage collection for `~/.claude` itself — stale skills, memory, hooks, permissions, MCP servers, and caches. Periodic maintenance of the Claude Code setup, not the project.

Herdr GUI means `HC_TERMINAL_ID` is set and `HERDR_ENV` is not; Herdr TUI means `HERDR_ENV=1`.

## Routing Decision Tree

```
What is the workflow concern?
|
+-- Branch strategy / commits / rebase or merge / conflicts / tags?
|   --> dev-suite:git-workflow
|
+-- README / docstrings / runbooks / API docs / ADRs / doc-as-code?
|   --> dev-suite:documentation-standards
|
+-- Airflow DAG / task / XCom / sensor / pipeline?
|   --> dev-suite:airflow-scientific-workflows
|
+-- NaN/inf / JAX tracer error / Julia type instability?
|   --> dev-suite:debugging-toolkit
|
+-- Any other bug or failing test (not a CI failure: those go to dev-suite:ci-cd-pipelines)?
|   --> superpowers:systematic-debugging (outside dev-suite; invoke it normally)
|
+-- Second opinion / ask codex / ask omp / ask agy / all three; spec and plan reviewed until ready; plan built task by task with review; review of an existing change?
|   --> dev-suite:herdr-plan, dev-suite:herdr-build, dev-suite:herdr-review (Herdr GUI)
|   --> dev-suite:herdr-tui-plan, dev-suite:herdr-tui-build, dev-suite:herdr-tui-review (Herdr TUI)
|
+-- Clean up / audit ~/.claude itself (skills, hooks, permissions, caches)?
|   --> dev-suite:config-gc
|
+-- None of the above / concern is ambiguous or spans multiple areas?
    --> Delegate to software-architect for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Workflow Commands

For an end-to-end run rather than reference material, use the matching command:

- `/commit`: atomic commit with a quality check. User-invoked only: tell the user to run it.
- `/docs`: generate or sync project documentation
- `/smart-debug`: debug numerical and scientific-computing failures

## Checklist

- [ ] Identify whether the concern is version control, documentation, orchestration, or debugging
- [ ] Confirm Git branching strategy aligns with team size and release cadence
- [ ] Verify documentation is co-located with code and updated in the same PR
- [ ] Check Airflow DAGs have idempotent tasks before scheduling in production
- [ ] Validate debugging sessions start with hypothesis formation, not random changes
- [ ] Ensure debugging findings are documented to prevent regression
- [ ] Route high-risk paths (auth, billing, migrations, infra) or repeated failures via dev-suite:herdr-review (Herdr GUI) or dev-suite:herdr-tui-review (Herdr TUI)
