# Playwright visual regression

Tested with `@playwright/test` 1.66 in `mcr.microsoft.com/playwright:v1.66.1-noble`. Config and `tests/fixtures.ts`:
[playwright-api-mocking.md](playwright-api-mocking.md).

Use it for layout and styling that no assertion on text or roles would catch. Do not use it as the main check of
behavior: every intended restyle then fails the suite.

```ts
// tests/visual.spec.ts
import { test, expect } from './fixtures';

test('dashboard looks the same', async ({ page }) => {
  await page.goto('/dashboard');
  // Wait for data first, or the baseline is a picture of the loading state.
  await expect(page.getByTestId('orders').getByRole('listitem')).toHaveCount(2);
  await expect(page).toHaveScreenshot('dashboard.png', {
    fullPage: true,
    mask: [page.getByTestId('clock')], // anything that changes between runs
    maxDiffPixels: 100,
  });
});
```

## Baselines

The first run has no baseline: it writes one and fails. Look at the image, then commit the `*-snapshots/` directory.
The file name carries project and platform (`dashboard-chromium-linux.png`) because fonts and antialiasing differ
between systems, so a baseline made on macOS does not serve a Linux CI. Generate and compare in the same image:

```bash
docker run --rm --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp -e TEST_PASSWORD \
  -v "$PWD:/work" -w /work mcr.microsoft.com/playwright:v1.66.1-noble \
  npx playwright test tests/visual.spec.ts --update-snapshots
```

Keep the image tag equal to the installed `@playwright/test` version; a mismatch fails to find the browsers, and a
browser upgrade can shift pixels, so update baselines in the upgrade commit.

## Settings

| Option | Default | Note |
|--------|---------|------|
| `animations` | `disabled` | already stops CSS animations; no sleep needed |
| `threshold` | `0.2` | per-pixel color tolerance; a subtle color change can pass, lower it for brand colors |
| `maxDiffPixels`, `maxDiffPixelRatio` | unset | how many pixels may differ; a large value hides a missing button |
| `--update-snapshots` | rewrites only failing or missing ones | `=all` rewrites every one |

Set shared values once under `expect: { toHaveScreenshot: { ... } }` in the config. Read a failure in the HTML report,
which shows expected, actual and diff side by side. Updating baselines to make CI green without opening the diff
removes the test.
