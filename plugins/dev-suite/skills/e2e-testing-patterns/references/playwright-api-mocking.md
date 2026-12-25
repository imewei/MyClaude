# Playwright API mocking

Tested with `@playwright/test` 1.66. The example app serves `/dashboard`, which fetches `/api/orders` and lists the
result under `data-testid="orders"`. Login comes from the fixture below, reading `TEST_PASSWORD` from the environment.

```ts
// playwright.config.ts
import { defineConfig, devices } from '@playwright/test';

export default defineConfig({
  testDir: './tests',
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 2 : 0,
  reporter: [['list'], ['html', { open: 'never' }]],
  use: { baseURL: 'http://localhost:3000', trace: 'on-first-retry' },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  webServer: { command: 'node server.mjs', url: 'http://localhost:3000/login', reuseExistingServer: !process.env.CI },
});
```

```ts
// tests/fixtures.ts
import { test as base, expect } from '@playwright/test';

export const test = base.extend({
  page: async ({ page }, use) => {
    // page.request shares cookies with the page, so this logs the browser in.
    const res = await page.request.post('/api/login', {
      data: { email: 'user@example.com', password: process.env.TEST_PASSWORD },
    });
    expect(res.ok()).toBeTruthy();
    await use(page);
  },
});
export { expect };
```

```ts
// tests/mocking.spec.ts
import { test, expect } from './fixtures';

test('stubs the response', async ({ page }) => {
  // Register before goto: a route only sees requests made after it exists.
  await page.route('**/api/orders', (route) => route.fulfill({ json: [{ id: 7, item: 'stubbed widget' }] }));
  await page.goto('/dashboard');
  await expect(page.getByTestId('orders').getByRole('listitem')).toHaveText(['stubbed widget']);
});

test('patches the real response', async ({ page }) => {
  await page.route('**/api/orders', async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    await route.fulfill({ response, json: [...json, { id: 99, item: 'injected' }] });
  });
  await page.goto('/dashboard');
  await expect(page.getByTestId('orders').getByRole('listitem')).toHaveCount(3);
});

test('waits for the real request', async ({ page }) => {
  const orders = page.waitForResponse('**/api/orders'); // no await yet: start listening first
  await page.goto('/dashboard');
  expect((await orders).status()).toBe(200);
  await expect(page.getByTestId('orders').getByRole('listitem')).toHaveCount(2);
});

test('shows an error when the API fails', async ({ page }) => {
  await page.route('**/api/orders', (route) => route.fulfill({ status: 500, json: {} }));
  await page.goto('/dashboard');
  await expect(page.getByRole('alert')).toHaveText('Could not load orders');
});
```

## Traps

- A glob must match the whole URL, so `**/api/orders` misses `/api/orders?page=2`. Use `**/api/orders*` or a regex.
- Requests answered by a service worker (MSW, PWA caches) bypass `page.route`. Set `use: { serviceWorkers: 'block' }`.
- `page.route` covers the browser only. Calls made by a server-side renderer or by `page.request` are not intercepted.
- For many endpoints, record once and replay: `page.routeFromHAR('tests/api.har', { url: '**/api/**', update: true })`,
  then remove `update`. HAR files keep headers and bodies, so record against seeded test data and check them for
  cookies and tokens before committing.
- Keep one unstubbed test per flow; stubs do not notice when the real API changes.
