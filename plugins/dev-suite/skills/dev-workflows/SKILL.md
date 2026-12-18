---
name: dev-workflows
description: Use when asked to write docstrings, a README, a runbook or an ADR; to debug NaN/inf values or gradients, JAX tracer errors or Julia type instability; to choose a Git branching, rebase or merge-conflict approach; to design an Airflow DAG; or to audit and prune stale Claude Code skills, hooks, memory, permissions or MCP servers in ~/.claude (config cleanup). Also routes to the Herdr two-brain, flow, plan, build and review skills. To generate or update doc files for a module or project use /docs.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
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
Scientific-computing debugging: NaN/inf hunting, JAX tracer errors, Julia type instability, reproducibility isolation. General bugs go to `superpowers:systematic-debugging`.

### [Two-Brain TUI](../two-brain-tui/SKILL.md)
Two-agent work in Herdr TUI: Claude implements and arbitrates, Codex audits read-only. Covers code review, implementation verification, root-cause debugging and cross-analysis.

### [Two-Brain GUI](../two-brain-gui/SKILL.md)
The same four modes in Herdr GUI on a laptop or desktop: Codex audits read-only through `hc`.

### [Three-Brain TUI](../three-brain-tui/SKILL.md)
Three-agent work in Herdr TUI: Claude implements and arbitrates, Codex and OMP audit read-only. Same four modes.

### [Three-Brain GUI](../three-brain-gui/SKILL.md)
The same in Herdr GUI on a laptop or desktop: Codex and Antigravity (agy) audit read-only through `hc`.

### [Three-Brain Flow](../three-brain-flow/SKILL.md)
Request-to-PR delivery in Herdr GUI: cross-model reviewed plan, worktree build, bounded review rounds by Codex plus agy or OMP (quota-aware, with failover), draft pull request.

### [Two-Brain Flow](../two-brain-flow/SKILL.md)
The same request-to-PR delivery in Herdr GUI with Claude and Codex only: Codex is the one read-only reviewer, with no agy, OMP or failover.

### [Herdr Plan](../herdr-plan/SKILL.md)
Herdr GUI: a spec and plan written with `superpowers:brainstorming` and `superpowers:writing-plans` in a worktree, reviewed by Codex (plus agy or OMP when the prompt names them) until every agent calls them ready, then committed, pushed and opened as a PR or MR.
### [Herdr Build](../herdr-build/SKILL.md)
Herdr GUI: a plan implemented task by task with `superpowers:subagent-driven-development`; after each task the reviewers review it and the lead debugs and fixes until every agent confirms it, then a draft PR.
### [Herdr Review](../herdr-review/SKILL.md)
Herdr GUI: review, verification, debugging and cross-analysis of an existing change by Codex, plus agy or OMP when named, each reviewing the same frozen change independently.
### [Herdr TUI Plan, Build and Review](../herdr-tui-plan/SKILL.md)
The same three jobs under the Herdr TUI on supercomputers: [herdr-tui-plan](../herdr-tui-plan/SKILL.md), [herdr-tui-build](../herdr-tui-build/SKILL.md) and [herdr-tui-review](../herdr-tui-review/SKILL.md).
### [Config GC](../config-gc/SKILL.md)
Human-in-the-loop garbage collection for `~/.claude` itself — stale skills, memory, hooks, permissions, MCP servers, and caches. Periodic maintenance of the Claude Code setup, not the project.

## Routing Decision Tree

```
What is the workflow concern?
|
+-- Branch strategy / commits / merge conflicts?
|   --> dev-suite:git-workflow
|
+-- README / docstrings / runbooks / API docs / ADRs / doc-as-code?
|   --> dev-suite:documentation-standards
|
+-- Airflow DAG / task / sensor / pipeline?
|   --> dev-suite:airflow-scientific-workflows
|
+-- NaN/inf / JAX tracer error / Julia type instability?
|   --> dev-suite:debugging-toolkit
|
+-- Any other bug or failing test (not a CI failure: those go to dev-suite:ci-cd-pipelines)?
|   --> superpowers:systematic-debugging (outside dev-suite; invoke it normally)
|
+-- Second opinion / ask codex / ask omp / all three (Herdr TUI)?
|   --> dev-suite:three-brain-tui
|
+-- Second opinion / ask codex / ask agy / all three (Herdr GUI)?
|   --> dev-suite:three-brain-gui
|
+-- Codex alone asked for (two-brain, codex only)?
|   --> dev-suite:two-brain-tui (Herdr TUI)
|   --> dev-suite:two-brain-gui (Herdr GUI)
|
+-- Plan, build, review and open a PR with several agents (Herdr GUI)?
|   --> dev-suite:three-brain-flow
|
+-- The same with Claude and Codex only, no agy or OMP (Herdr GUI)?
|   --> dev-suite:two-brain-flow
|
+-- Spec and plan reviewed until ready / plan built task by task with review / review of an existing change, by Codex plus agy or OMP when named?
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

## Routing Table

| Trigger                                               | Sub-skill                       |
|-------------------------------------------------------|---------------------------------|
| Git branch, rebase, merge, conflict, tags             | dev-suite:git-workflow                    |
| README, ADR, docstring, runbook                       | dev-suite:documentation-standards         |
| Airflow, DAG, task, XCom, sensor                      | dev-suite:airflow-scientific-workflows    |
| NaN/inf, JAX tracer error, Julia type instability    | dev-suite:debugging-toolkit               |
| Any other bug or failing test (CI failures and flaky CI tests go to dev-suite:ci-cd-pipelines) | superpowers:systematic-debugging |
| Clean up config, audit ~/.claude, too many skills     | dev-suite:config-gc                       |
| Codex, OMP, second opinion, cross-check, all three, three-agent review or debug (Herdr TUI) | dev-suite:three-brain-tui |
| Codex, agy, Antigravity, second opinion, cross-check, all three, three-agent review or debug (Herdr GUI) | dev-suite:three-brain-gui |
| Two-brain, codex only (Herdr TUI) | dev-suite:two-brain-tui |
| Two-brain, codex only (Herdr GUI) | dev-suite:two-brain-gui |
| Plan-build-review-ship, multi-agent workflow, cross-model plan review, worktree build, draft PR delivery (Herdr GUI) | dev-suite:three-brain-flow |
| Plan-build-review-ship with Claude and Codex only, Codex-reviewed plan and code, draft PR delivery (Herdr GUI) | dev-suite:two-brain-flow |
| Spec and plan with codex review until ready to implement (Herdr GUI / TUI) | dev-suite:herdr-plan / dev-suite:herdr-tui-plan |
| Implement the plan task by task, review after each task (Herdr GUI / TUI) | dev-suite:herdr-build / dev-suite:herdr-tui-build |
| Review, verify or debug an existing change with codex, agy or omp (Herdr GUI / TUI) | dev-suite:herdr-review / dev-suite:herdr-tui-review |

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
- [ ] Route high-risk paths (auth, billing, migrations, infra) or repeated failures via dev-suite:three-brain-tui (Herdr TUI) or dev-suite:three-brain-gui (Herdr GUI); two-brain-* when Codex alone is asked for
