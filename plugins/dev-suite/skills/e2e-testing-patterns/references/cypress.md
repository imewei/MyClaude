# Cypress

Tested with Cypress 16.7 in `cypress/included:16.7.0` (Chrome). Component tests and CI:
[cypress-component-ci.md](cypress-component-ci.md).

## Pick it, or Playwright

Pick Cypress when the repo already has it, when the team wants the interactive time-travel runner while writing tests,
or when component tests and E2E tests should share one runner and command set.

Pick Playwright when a test needs non-experimental WebKit, several tabs or browser contexts (two users at once), or a
language other than JS/TS. Parallelism no longer decides it: Cypress 16.7 added `--workers n` (processes on one machine)
and `--shard i/n` (split across CI machines) without Cypress Cloud; Cloud adds duration-based balancing. Do not migrate
a healthy suite for style reasons.

## What older knowledge gets wrong

| Removed or changed | Now |
|--------------------|-----|
| `cy.exec()` (removed in 16) | `cy.task()` registered in `setupNodeEvents` |
| `Cypress.env()` (removed in 16) | `cy.env(['key'])` for secrets (asynchronous), `Cypress.expose()` for public values |
| Electron as the implicit browser (deprecated in 16) | Set `defaultBrowser` or pass `--browser` |
| `cy.getCookie(s)` read once | Queries that retry their assertions (16) |
| Component tests on Vite 5-7, Next.js 14, Angular 18-20 | Vite 8, Next.js 15.0.4+, Angular 21+ (16) |
| `cy.server()`, `cy.route()` | `cy.intercept()` |
| Parallel runs only with Cypress Cloud | `--workers`, `--shard` (16.7) |

Node 22, 24 or 26+ is required.

## Configuration

```ts
// cypress.config.ts
import { defineConfig } from 'cypress';

export default defineConfig({
  defaultBrowser: 'chrome',
  retries: { runMode: 2, openMode: 0 }, // default is 0; a test that passes only on retry is still broken
  video: false, // the default; turn on only if CI should upload videos
  e2e: { baseUrl: 'http://localhost:3000' },
  component: { devServer: { framework: 'react', bundler: 'vite' } },
});
```

```json
{
  "compilerOptions": {
    "target": "es2022",
    "lib": ["es2022", "dom"],
    "module": "esnext",
    "moduleResolution": "bundler",
    "jsx": "react-jsx",
    "types": ["cypress"],
    "strict": true
  },
  "include": ["cypress", "src", "cypress.config.ts"]
}
```

Save the second block as `tsconfig.json`. Leave `defaultCommandTimeout` (4 s) alone and raise the timeout on the one
slow command instead; a global raise makes every real failure slower to report.

## Custom command with cy.session

`cy.session` runs `setup` once per id, then restores cookies, `localStorage` and `sessionStorage`. Log in through the
API, not the form: one spec covers the form, the rest should not pay for it.

```ts
// cypress/support/commands.ts
declare global {
  namespace Cypress {
    interface Chainable {
      login(email: string): Chainable<void>;
    }
  }
}

Cypress.Commands.add('login', (email: string) => {
  cy.env(['password']).then(({ password }) => {
    cy.session(
      ['login', email], // every input that changes the session belongs in the id
      () => {
        cy.request('POST', '/api/login', { email, password });
      },
      {
        validate() {
          cy.request('/api/me').its('status').should('eq', 200); // a stale session is rebuilt
        },
        cacheAcrossSpecs: true,
      },
    );
  });
});

export {};
```

```ts
// cypress/support/e2e.ts
import './commands';
```

Supply the password as `CYPRESS_password` (or in an untracked `cypress.env.json`). After `cy.session` the page is
blank, so call `cy.visit` next.

## cy.intercept: stub, spy, wait

The example app serves `/dashboard`, which fetches `/api/orders` and lists the result under `data-testid="orders"`.

```ts
// cypress/e2e/orders.cy.ts
describe('orders', () => {
  beforeEach(() => {
    cy.login('user@example.com');
  });

  it('renders a stubbed response', () => {
    cy.intercept('GET', '/api/orders', { body: [{ id: 7, item: 'stubbed widget' }] }).as('orders');
    cy.visit('/dashboard');
    cy.wait('@orders');
    cy.get('[data-testid=orders] li').should('have.length', 1).and('contain', 'stubbed widget');
  });

  it('waits for the real request', () => {
    cy.intercept('GET', '/api/orders').as('orders'); // no response argument: spy only
    cy.visit('/dashboard');
    cy.wait('@orders').its('response.statusCode').should('eq', 200);
    cy.get('[data-testid=orders] li').should('have.length', 2);
  });

  it('shows an error when the API fails', () => {
    cy.intercept('GET', '/api/orders', { statusCode: 500, body: {} });
    cy.visit('/dashboard');
    cy.get('[role=alert]').should('contain', 'Could not load orders');
  });
});
```

- Register the intercept before the visit or click that sends the request. Otherwise `cy.wait` reports that no request
  ever occurred.
- The route defined last matches first, so a test can override a `beforeEach` stub.
- A response served from the browser cache or by a service worker (MSW) never reaches the network, so no route sees it.
- `cy.request` is not intercepted.
- Keep at least one test per flow on the real API. A fully stubbed suite stays green while the contract drifts.

## Retry-ability and flaky tests

Queries (`cy.get`, `cy.contains`, `.find`, `.its`) re-run until the chained assertions pass. Actions (`.click`,
`.type`) and `.then` run once.

| Mistake | Why it flakes | Do instead |
|---------|---------------|------------|
| `cy.wait(2000)` | Too short on CI, wasted locally | `cy.wait('@alias')` or assert on the UI |
| `.then(($el) => expect(...))` | No retry | `.should(...)` |
| `.type('a').type('b').should(...)` | A re-render detaches the subject mid-chain | One action per chain, then query again |
| `const x = cy.get(...)` | Commands are queued and return no value | `.as('x')` or `.then` |
| `if ($body.find('.banner').length)` | Reads the DOM once, before it settles | Control the state (stub or seed), then assert |
| A test that needs the previous one | `testIsolation` clears page and session | Set up state in each test |
| `click({ force: true })` | Hides a real overlay or disabled button | Assert the blocker is gone first |
| `should('not.exist')` right after `visit` | Passes before anything rendered | First assert something that must appear |
