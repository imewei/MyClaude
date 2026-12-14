---
name: testing-and-quality
description: Meta-orchestrator for testing and code quality. Routes to test automation, testing patterns, E2E, validation, and code review skills. Use when writing tests, setting up test automation, implementing E2E testing, analyzing test coverage, designing test pyramids, validating code quality, or conducting code reviews.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` targets below
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them. Load one by
> reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` — Claude Code
> substitutes that variable with this plugin's install directory. A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Testing and Quality

Orchestrator for testing strategy and code quality across the full development lifecycle. Routes to the appropriate specialized skill based on the test scope, validation type, or review need.

## Expert Agent

- **`quality-specialist`**: Specialist for test architecture, quality gates, and systematic validation.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/quality-specialist.md`
  - *Capabilities*: Test pyramid design, coverage analysis, E2E strategy, and code review standards.

## Core Skills

### [Test Automation](../test-automation/SKILL.md)
Test framework setup, test runner configuration, and automation patterns. Focuses on test infrastructure — for CI/CD pipeline YAML and workflow files, see `ci-cd-pipelines`.

### [Testing Patterns](../testing-patterns/SKILL.md)
Unit, integration, and contract testing patterns with mocking and fixture strategies.

### [E2E Testing Patterns](../e2e-testing-patterns/SKILL.md)
Playwright, Cypress, and Selenium for end-to-end browser and API testing.

### [Comprehensive Validation](../comprehensive-validation/SKILL.md)
Schema validation, data integrity checks, and runtime assertion strategies.

### [Code Review](../code-review/SKILL.md)
Structured review checklists, PR feedback standards, and automated linting gates.

## Routing Decision Tree

```
What is the quality concern?
|
+-- Test runner / framework / automation setup?
|   --> dev-suite:test-automation
|
+-- Unit / integration / contract test design?
|   --> dev-suite:testing-patterns
|
+-- Browser / full-stack / API end-to-end tests?
|   --> dev-suite:e2e-testing-patterns
|
+-- Schema / data / runtime validation?
|   --> dev-suite:comprehensive-validation
|
+-- PR review / linting / feedback standards?
|   --> dev-suite:code-review
|
+-- None of the above / concern is ambiguous or spans multiple areas?
    --> Delegate to quality-specialist for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Routing Table

| Trigger                              | Sub-skill                    |
|--------------------------------------|------------------------------|
| Test framework setup, jest, pytest   | dev-suite:test-automation              |
| Mocks, fixtures, contracts, spies    | dev-suite:testing-patterns             |
| Playwright, Cypress, E2E, browser    | dev-suite:e2e-testing-patterns         |
| Pydantic, zod, JSON schema, asserts  | dev-suite:comprehensive-validation     |
| PR review, lint, code standards      | dev-suite:code-review                  |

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
