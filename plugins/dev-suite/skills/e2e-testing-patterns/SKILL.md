---
name: e2e-testing-patterns
disable-model-invocation: true
description: Build reliable E2E tests with Playwright and Cypress for web testing, browser automation, and CI/CD integration. Use when writing E2E tests, implementing Page Object Model, mocking APIs, visual regression, or accessibility testing.
---

# E2E Testing Patterns

## Expert Agent

For end-to-end test automation, browser testing, and CI/CD integration, delegate to:

- **`quality-specialist`**: Reviews E2E test strategy for Playwright and Cypress, including Page Object patterns (it reviews and flags; the caller writes the tests).
  - *Location*: `../../agents/quality-specialist.md`

Reliable end-to-end testing with Playwright and Cypress.

---

## Framework Comparison

| Feature | Playwright | Cypress |
|---------|------------|---------|
| Multi-browser | Chrome, Firefox, Safari, WebKit | Chrome, Firefox, Edge |
| Parallel execution | Workers and shards | `--workers`, `--shard` (16.7+); Cloud balances by duration |
| API testing | Full support | Limited |
| Mobile testing | Device emulation | Viewport only |
| Language | JS/TS/Python/Java | JS/TS |

- [cypress.md](references/cypress.md): read when choosing Cypress or Playwright, or writing Cypress config, custom commands, `cy.session` login, `cy.intercept`, or fixing flaky Cypress tests (Cypress 16 removed `cy.exec` and `Cypress.env`).
- [cypress-component-ci.md](references/cypress-component-ci.md): read when writing Cypress component tests or running Cypress in CI with artifacts.

---

## Page Object Model (Playwright)

```typescript
// pages/login.page.ts
export class LoginPage {
  readonly emailInput: Locator;
  readonly passwordInput: Locator;
  readonly submitButton: Locator;

  // Initialize in the constructor: with native class fields (ES2022 target) field
  // initializers run before the `private page` parameter property is assigned.
  constructor(private page: Page) {
    this.emailInput = page.getByLabel('Email');
    this.passwordInput = page.getByLabel('Password');
    this.submitButton = page.getByRole('button', { name: 'Sign in' });
  }

  async goto() { await this.page.goto('/login'); }

  async login(email: string, password: string) {
    await this.emailInput.fill(email);
    await this.passwordInput.fill(password);
    await this.submitButton.click();
  }
}

// tests/login.spec.ts
test('successful login', async ({ page }) => {
  const loginPage = new LoginPage(page);
  await loginPage.goto();
  await loginPage.login('user@example.com', 'password');
  await expect(page).toHaveURL('/dashboard');
});
```

---

## API Mocking, Visual Regression, Accessibility

- [playwright-api-mocking.md](references/playwright-api-mocking.md): read when stubbing or patching network calls, or waiting on real requests in Playwright (includes the config and login fixture the two files below use).
- [playwright-visual-regression.md](references/playwright-visual-regression.md): read when adding screenshot assertions or a baseline fails in CI but not locally.
- [playwright-accessibility.md](references/playwright-accessibility.md): read when adding axe scans or keyboard tests.

---

## CI/CD Integration (GitHub Actions)

```yaml
name: E2E Tests
on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: pnpm/action-setup@v6  # reads packageManager from package.json
      - uses: actions/setup-node@v7
        with: { node-version: 24, cache: 'pnpm' }
      - run: pnpm install && pnpm playwright install --with-deps
      - run: pnpm playwright test
      - uses: actions/upload-artifact@v7
        if: failure()
        with: { name: playwright-report, path: playwright-report/ }
```

---

## Debugging

```typescript
// Headed mode: npx playwright test --headed
// Pause for debugging:
await page.pause();

// playwright.config.ts - trace on first retry, HTML report for the CI artifact
export default {
  retries: process.env.CI ? 2 : 0,  // on-first-retry records nothing without retries
  reporter: [['list'], ['html', { open: 'never' }]],
  use: {
    trace: 'on-first-retry',
    video: 'on-first-retry',
    screenshot: 'only-on-failure'
  }
};
```

---

## Best Practices

| Practice | Implementation |
|----------|----------------|
| Stable selectors | Use data-testid over CSS classes |
| Avoid sleeps | Use proper waits and assertions |
| Isolate tests | No shared state between tests |
| Parallel execution | Speed up CI |
| Retry flaky tests | But fix root cause |
| Page objects | Encapsulate selectors |

---

## Checklist

- [ ] Page Object Model for reusability
- [ ] data-testid for stable selectors
- [ ] No hard-coded waits (use assertions)
- [ ] Tests isolated (no dependencies)
- [ ] Parallel execution enabled
- [ ] API mocking for isolation
- [ ] CI/CD integration with artifacts
- [ ] Accessibility testing included

---

**Version**: 1.0.5
