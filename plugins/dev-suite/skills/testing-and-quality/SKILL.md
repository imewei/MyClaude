---
name: testing-and-quality
description: Use when asked to write unit tests or edge-case tests for a function (pytest, jest), plan a test strategy, add E2E tests (Playwright, Cypress), measure coverage, or validate work before release (security scan, coverage, accessibility, deploy readiness).
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Open the target the tree selects before looking for inputs or answering.** This hub routes; the method, and which inputs it needs, are in the target. Read each sub-skill by its path; `code-review` is registered, so invoke it with the Skill tool when a review is wanted.

# Testing and Quality

Orchestrator for testing strategy and code quality across the full development lifecycle. Routes to the appropriate specialized skill based on the test scope, validation type, or review need.

## Expert Agent

- **`quality-specialist`**: Specialist for test architecture, quality gates, and systematic validation.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/quality-specialist.md`
  - *Capabilities*: Test pyramid design, coverage analysis, E2E strategy, and code review standards.

## Core Skills

### [Test Automation](../test-automation/SKILL.md)
Test strategy across the pyramid, page objects, API mocking, and CI quality gates. For CI/CD pipeline YAML and workflow files, see `ci-cd-pipelines`.

### [Testing Patterns](../testing-patterns/SKILL.md)
Framework selection and configuration (pytest, Jest, Vitest), fixtures and mocks, parallel execution.

### [E2E Testing Patterns](../e2e-testing-patterns/SKILL.md)
Playwright and Cypress for end-to-end browser testing.

### [Comprehensive Validation](../comprehensive-validation/SKILL.md)
Pre-release validation: OWASP security scan, coverage targets, WCAG checks, deployment readiness.

### [Code Review](../code-review/SKILL.md)
Structured review checklists, PR feedback standards, and automated linting gates.

## Routing Decision Tree

```text
What is the quality concern?
|
+-- Test strategy / pyramid / page objects / CI quality gates?
|   --> dev-suite:test-automation
|
+-- Writing unit or edge-case tests / framework choice and config (pytest, Jest, Vitest) / fixtures / mocks?
|   --> dev-suite:testing-patterns
|
+-- Browser (Playwright, Cypress) / full-stack / API end-to-end tests?
|   --> dev-suite:e2e-testing-patterns
|
+-- Pre-release validation (security scan, coverage, accessibility, deploy readiness)?
|   --> dev-suite:comprehensive-validation
|
+-- Review a change or a PR?
|   --> dev-suite:code-review (invoke it with the Skill tool, passing the PR number or URL if there is one)
|
+-- Review standards / linting / checklists / how to give feedback?
|   --> dev-suite:code-review (read its SKILL.md for the checklists; run no review)
|
+-- None of the above / concern is ambiguous or spans multiple areas?
    --> Delegate to quality-specialist for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Workflow Commands

For an end-to-end run rather than reference material, use the matching command:

- `/run-all-tests`: run and fix tests until none fail
- `/test-generate`: write scientific test suites
- `/double-check`: validate finished work (tests, security, review)
- `/refactor-clean`: refactor for quality, maintainability, and SOLID
- `/review-pr`: parallel six-agent PR review

## Checklist

- [ ] Identify the test scope (unit / integration / E2E) before selecting a sub-skill
- [ ] Confirm CI automation runs tests on every pull request
- [ ] Verify coverage thresholds are enforced and not just reported
- [ ] Check that E2E tests target realistic user flows, not implementation details
- [ ] Ensure code review standards are documented and applied consistently
