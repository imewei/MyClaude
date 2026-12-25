# Cypress component tests and CI

Config, support commands and intercepts are in [cypress.md](cypress.md). Tested with Cypress 16.7, React 19, Vite 8.

## Component tests

Use them for component states that are expensive to reach through the app. Cypress mounts into its own page, so no
server is needed. It builds with the project's Vite config and fails to start without one. Angular, Vue and Svelte have
their own mount imports.

```ts
// vite.config.ts  (keep the app's own if it has one)
import { defineConfig } from 'vite';

export default defineConfig({});
```

```tsx
// src/Counter.tsx
import { useState } from 'react';

export function Counter({ onChange }: { onChange: (value: number) => void }) {
  const [count, setCount] = useState(0);
  return (
    <>
      <output data-testid="count">{count}</output>
      <button onClick={() => { setCount(count + 1); onChange(count + 1); }}>Add one</button>
    </>
  );
}
```

```ts
// cypress/support/component.ts
import { mount } from 'cypress/react';

declare global {
  namespace Cypress {
    interface Chainable {
      mount: typeof mount;
    }
  }
}

Cypress.Commands.add('mount', mount);
```

```html
<!-- cypress/support/component-index.html -->
<!doctype html>
<html>
  <head><meta charset="utf-8" /><title>Components</title></head>
  <body><div data-cy-root></div></body>
</html>
```

```tsx
// src/Counter.cy.tsx
import { Counter } from './Counter';

it('reports each increment', () => {
  cy.mount(<Counter onChange={cy.stub().as('onChange')} />);
  cy.contains('button', 'Add one').click();
  cy.contains('button', 'Add one').click();
  cy.get('[data-testid=count]').should('have.text', '2');
  cy.get('@onChange').should('have.been.calledTwice').and('have.been.calledWith', 2);
});
```

Run with `cypress run --component`; plain `cypress run` runs only E2E specs.

## CI with artifacts (GitHub Actions)

```yaml
# .github/workflows/cypress.yml
name: cypress
on: [push, pull_request]

jobs:
  cypress:
    runs-on: ubuntu-24.04
    strategy:
      fail-fast: false
      matrix:
        shard: [1, 2]
    env:
      TEST_PASSWORD: ${{ secrets.E2E_PASSWORD }} # read by the app under test
      CYPRESS_password: ${{ secrets.E2E_PASSWORD }}
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-node@v7
        with: { node-version: 24 }
      - uses: cypress-io/github-action@v7 # installs, caches the binary, starts the app
        with:
          start: npm start
          wait-on: 'http://localhost:3000'
          command: npx cypress run --browser chrome --shard ${{ matrix.shard }}/2
      - uses: cypress-io/github-action@v7
        if: matrix.shard == 1
        with:
          install: false
          component: true
          browser: chrome
      - uses: actions/upload-artifact@v7
        if: failure()
        with:
          name: cypress-screenshots-${{ matrix.shard }} # duplicate artifact names fail
          path: cypress/screenshots
          if-no-files-found: ignore
```

Secrets are not passed to workflows from forked pull requests, so login tests fail there; use a throwaway password for
a locally seeded user if forks must pass.
