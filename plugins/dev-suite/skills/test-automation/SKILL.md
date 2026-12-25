---
name: test-automation
disable-model-invocation: true
description: Expert guide for implementing automated testing across the pyramid (Unit, Integration, E2E). Covers test strategy, the pyramid, and E2E patterns (framework configuration is in testing-patterns). Use when designing test strategies, setting up CI quality gates, or building automated test suites.
---

# Test Automation

## Expert Agent

For test strategy design, CI/CD quality gates, and automated test suite architecture, delegate to:

- **`quality-specialist`**: Designs comprehensive test strategies (Unit, Integration, E2E) and enforces quality standards.
  - *Location*: `../../agents/quality-specialist.md`

Comprehensive strategy for building reliable, maintainable automated test suites.

## 1. The Testing Pyramid

- **Unit Tests**: Focus on isolated logic. Aim for >80% coverage.
- **Integration Tests**: Verify interactions between components (e.g., API to DB).
- **E2E Tests**: Validate critical user journeys using Playwright or Cypress.

## 2. E2E Testing Patterns

### Page Object Model (POM)
Encapsulate page-specific logic and selectors to improve test maintainability.
```typescript
// Example: login.page.ts
import type { Page } from '@playwright/test';

export class LoginPage {
  constructor(private page: Page) {}
  async login(user: string, pass: string) {
    await this.page.getByTestId('username').fill(user);
    await this.page.getByTestId('password').fill(pass);
    await this.page.getByRole('button', { name: 'Sign in' }).click();
  }
}
```

### API Mocking
Isolate frontend tests from backend instability by mocking network responses.

## 3. Automation Best Practices

- **Stable Selectors**: Prefer `data-testid` over CSS classes or XPath.
- **No Hard Waits**: Use assertions and signal-based waits (e.g., `await expect(locator).toBeVisible()`).
- **Parallel Execution**: Shard tests across runners to minimize CI time.
- **Flakiness Management**: Identify and fix flaky tests; avoid over-reliance on retries.

## 4. Test Automation Checklist

- [ ] Critical paths covered by E2E tests.
- [ ] Unit test coverage meets the project baseline (e.g., 80%).
- [ ] Tests are isolated and do not share state.
- [ ] CI/CD integration automatically runs tests on every PR.
