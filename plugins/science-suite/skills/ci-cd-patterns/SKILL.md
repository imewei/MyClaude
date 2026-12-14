---
name: ci-cd-patterns
disable-model-invocation: true
description: Master GitHub Actions for Julia packages with test matrices, CompatHelper, TagBot, and documentation deployment. Use when setting up CI workflows for Julia packages. Also use when configuring multi-platform test matrices, adding code coverage with Codecov, auto-deploying Documenter.jl docs, or automating release tagging. Use proactively when the user mentions Julia CI, GitHub Actions for Julia, or wants automated testing and dependency updates for a Julia project.
---

# Julia CI/CD Patterns

## Expert Agent

For Julia CI/CD workflows, testing matrices, and documentation deployment, delegate to:

- **`julia-implementer`**: Julia package CI, testing, Documenter docs, and release workflows.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-implementer.md`

GitHub Actions workflows for Julia packages.

---

## Basic CI Workflow

```yaml
# .github/workflows/CI.yml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ${{ matrix.os }}
    strategy:
      matrix:
        julia-version: ['1.6', '1', 'nightly']
        os: [ubuntu-latest, macos-latest, windows-latest]
    steps:
      - uses: actions/checkout@v7
      - uses: julia-actions/setup-julia@v3
        with:
          version: ${{ matrix.julia-version }}
      - uses: julia-actions/julia-buildpkg@v1
      - uses: julia-actions/julia-runtest@v1
      - uses: julia-actions/julia-processcoverage@v1
      - uses: codecov/codecov-action@v7
```

---

## Documentation Deployment

```yaml
name: Documentation
on:
  push:
    branches: [main]
jobs:
  build:
    permissions:
      contents: write   # deploydocs pushes to gh-pages
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: julia-actions/setup-julia@v3
      - run: |
          julia --project=docs/ -e '
            using Pkg
            Pkg.develop(PackageSpec(path=pwd()))
            Pkg.instantiate()
          '
      - run: julia --project=docs/ docs/make.jl
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
```

---

## Automation Tools

| Tool | Purpose |
|------|---------|
| CompatHelper.jl | Auto dependency updates |
| TagBot.jl | Automated release tagging |
| Documenter.jl | Documentation deployment |
| Codecov | Coverage reporting |

---

## Checklist

- [ ] Test matrix covers Julia versions
- [ ] Multi-platform testing (Linux, macOS, Windows)
- [ ] Coverage reporting configured
- [ ] Documentation auto-deploys
- [ ] CompatHelper/TagBot enabled

---

**Version**: 1.0.5
