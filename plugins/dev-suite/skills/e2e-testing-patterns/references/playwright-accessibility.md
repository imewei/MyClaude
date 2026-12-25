# Playwright accessibility testing

Tested with `@axe-core/playwright` 4.14 and `@playwright/test` 1.66. Config and `tests/fixtures.ts`:
[playwright-api-mocking.md](playwright-api-mocking.md).

axe finds only what a rule can decide: missing names and labels, contrast, invalid ARIA, duplicate ids. It does not
tell whether the tab order makes sense, whether focus moves into a dialog and back, or whether alt text describes the
image. An empty violations list is not WCAG conformance.

```ts
// tests/a11y.spec.ts
import AxeBuilder from '@axe-core/playwright';
import { test, expect } from './fixtures';

const WCAG = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']; // add 'wcag22aa' when 2.2 is the target

for (const path of ['/login', '/dashboard']) {
  test(`no detectable WCAG A/AA violations on ${path}`, async ({ page }, testInfo) => {
    await page.goto(path);
    // Scan the finished state; a spinner passes every rule.
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
    const results = await new AxeBuilder({ page }).withTags(WCAG).analyze();
    await testInfo.attach('axe', { body: JSON.stringify(results.violations, null, 2), contentType: 'application/json' });
    expect(results.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(' ')).join(', ')}`)).toEqual([]);
  });
}

test('the login form works from the keyboard', async ({ page }) => {
  await page.goto('/login');
  await page.keyboard.press('Tab');
  await expect(page.getByLabel('Email')).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(page.getByLabel('Password')).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(page.getByRole('button', { name: 'Sign in' })).toBeFocused();
});
```

- Without `withTags`, best-practice rules run too and fail builds on items WCAG does not require.
- Scan each state that changes the DOM (open dialog, error message, menu), not only the page load.
- For existing debt use `.disableRules([...])` or `.exclude(selector)` with a ticket in a comment. `exclude` hides the
  whole subtree from every rule, so prefer disabling one rule.
- Locating by role and label (`getByRole`, `getByLabel`) doubles as a check that controls have accessible names.
