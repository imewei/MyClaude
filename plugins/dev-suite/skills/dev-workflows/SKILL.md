---
name: dev-workflows
description: Meta-orchestrator for development workflows and tooling. Routes to Git workflow, documentation standards, data pipeline orchestration (Airflow), and systematic debugging skills. Use when managing Git branches and commits, maintaining documentation workflow standards, orchestrating data pipelines with Airflow, systematically debugging runtime issues, or taking a change from plan to draft pull request with cross-model review in Herdr GUI. For writing scientific software docs or tutorials, use documentation-expert or /docs.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` targets below
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them. Load one by
> reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` — Claude Code
> substitutes that variable with this plugin's install directory. A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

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
Systematic debugging methodology, profiler-guided diagnosis, and root cause analysis frameworks.

### [Three-Brain TUI](../three-brain-tui/SKILL.md)
Three-agent work in Herdr TUI: Claude implements and arbitrates, Codex and OMP audit read-only. Covers code review, implementation verification, root-cause debugging and cross-analysis.

### [Three-Brain GUI](../three-brain-gui/SKILL.md)
The same four modes in Herdr GUI on a laptop or desktop: Codex and Antigravity (agy) audit read-only through `hc`.

### [Herdr Flow](../herdr-flow/SKILL.md)
Request-to-PR delivery in Herdr GUI: cross-model reviewed plan, worktree build, bounded review rounds by Codex plus agy or OMP (quota-aware, with failover), draft pull request.

### [Config GC](../config-gc/SKILL.md)
Human-in-the-loop garbage collection for `~/.claude` itself — stale skills, memory, hooks, permissions, MCP servers, and caches. Periodic maintenance of the Claude Code setup, not the project.

## Routing Decision Tree

```
What is the workflow concern?
|
+-- Branch strategy / commits / merge conflicts?
|   --> dev-suite:git-workflow
|
+-- README / API docs / ADRs / doc-as-code?
|   --> dev-suite:documentation-standards
|
+-- Airflow DAG / task / sensor / pipeline?
|   --> dev-suite:airflow-scientific-workflows
|
+-- Bug diagnosis / profiler / root cause?
|   --> dev-suite:debugging-toolkit
|
+-- Second opinion / ask codex / ask omp / three-agent review or debug (Herdr TUI)?
|   --> dev-suite:three-brain-tui
|
+-- Second opinion / ask codex / ask agy / three-agent review or debug (Herdr GUI)?
|   --> dev-suite:three-brain-gui
|
+-- Plan, build, review and open a PR with several agents (Herdr GUI)?
|   --> dev-suite:herdr-flow
|
+-- Clean up / audit ~/.claude itself (skills, hooks, permissions, caches)?
|   --> dev-suite:config-gc
|
+-- None of the above / concern is ambiguous or spans multiple areas?
    --> Delegate to software-architect for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Routing Table

| Trigger                                               | Sub-skill                       |
|-------------------------------------------------------|---------------------------------|
| Git branch, rebase, merge, conflict, tags             | dev-suite:git-workflow                    |
| README, ADR, docstring, Sphinx, MkDocs                | dev-suite:documentation-standards         |
| Airflow, DAG, task, XCom, sensor                      | dev-suite:airflow-scientific-workflows    |
| Debugger, pdb, breakpoint, root cause                 | dev-suite:debugging-toolkit               |
| Codex, OMP, second opinion, cross-check, all three, three-agent review or debug (Herdr TUI) | dev-suite:three-brain-tui |
| Codex, agy, Antigravity, second opinion, cross-check, all three, three-agent review or debug (Herdr GUI) | dev-suite:three-brain-gui |
| Plan-build-review-ship, multi-agent workflow, cross-model plan review, worktree build, draft PR delivery (Herdr GUI) | dev-suite:herdr-flow |

## Checklist

- [ ] Identify whether the concern is version control, documentation, orchestration, or debugging
- [ ] Confirm Git branching strategy aligns with team size and release cadence
- [ ] Verify documentation is co-located with code and updated in the same PR
- [ ] Check Airflow DAGs have idempotent tasks before scheduling in production
- [ ] Validate debugging sessions start with hypothesis formation, not random changes
- [ ] Ensure debugging findings are documented to prevent regression
- [ ] Route high-risk paths (auth, billing, migrations, infra) or repeated failures via dev-suite:three-brain-tui (Herdr TUI) or dev-suite:three-brain-gui (Herdr GUI)
