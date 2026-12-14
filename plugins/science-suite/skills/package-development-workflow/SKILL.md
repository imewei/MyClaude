---
name: package-development-workflow
disable-model-invocation: true
description: Create Julia packages following community standards with proper structure, exports, and PkgTemplates.jl. Use when creating new packages, organizing source code, setting up Project.toml with compat entries, configuring Documenter.jl, registering packages with JuliaRegistrator, or adding TagBot/CompatHelper CI workflows. Also use when scaffolding module exports, writing doc strings, or preparing a Julia package for the General registry, even if the user just says "make a Julia package."
---

# Julia Package Development

Create packages following ecosystem standards.

## Expert Agent

For package structure, CI/CD configuration, and documentation workflows, delegate to the expert agent:

- **`julia-implementer`**: Unified specialist for Julia package development and testing.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-implementer.md`
  - *Capabilities*: PkgTemplates.jl configuration, GitHub Actions setup, and comprehensive test suite generation.

---

## Package Structure

```
MyPackage/
├── Project.toml
├── src/MyPackage.jl
├── test/runtests.jl
├── docs/make.jl
├── README.md
└── LICENSE
```

---

## Module Pattern

```julia
module MyPackage

export public_function, PublicType

function public_function(x)
    internal_helper(x)
end

function internal_helper(x)
    # Not exported
end

end # module
```

---

## PkgTemplates.jl

```julia
using PkgTemplates

tpl = Template(;
    user="username",
    plugins=[
        Git(),
        License(name="MIT"),
        GitHubActions(),
        Documenter{GitHubActions}()
    ]
)

tpl("MyPackage")
```

---

## Project.toml Configuration

```toml
name = "MyPackage"
uuid = "12345678-1234-1234-1234-123456789abc"
authors = ["Author Name <email@example.com>"]
version = "0.1.0"

[deps]
DifferentialEquations = "0c46a032-eb83-5123-abaf-570d42b7caa7"
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"

[compat]
DifferentialEquations = "7"
julia = "1.10"

[extras]
Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
Aqua = "4c88cf16-eb10-579e-8560-4a9242c79595"

[targets]
test = ["Test", "Aqua"]
```

## Documenter.jl Setup

```julia
# docs/make.jl
using Documenter, MyPackage

makedocs(
    sitename = "MyPackage.jl",
    modules = [MyPackage],
    pages = [
        "Home" => "index.md",
        "API Reference" => "api.md",
        "Tutorials" => "tutorials.md"
    ],
    format = Documenter.HTML(prettyurls = get(ENV, "CI", nothing) == "true")
)

deploydocs(
    repo = "github.com/username/MyPackage.jl.git",
    devbranch = "main"
)
```

## CI with TagBot and CompatHelper

```yaml
# .github/workflows/CI.yml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        julia-version: ['1.10', '1.11']
    steps:
      - uses: actions/checkout@v7
      - uses: julia-actions/setup-julia@v3
        with:
          version: ${{ matrix.julia-version }}
      - uses: julia-actions/cache@v3
      - uses: julia-actions/julia-buildpkg@v1
      - uses: julia-actions/julia-runtest@v1
      - uses: julia-actions/julia-processcoverage@v1
      - uses: codecov/codecov-action@v7
```

```yaml
# .github/workflows/TagBot.yml
name: TagBot
on:
  issue_comment:
    types: [created]
jobs:
  TagBot:
    runs-on: ubuntu-latest
    steps:
      - uses: JuliaRegistries/TagBot@v1
        with:
          token: ${{ secrets.GITHUB_TOKEN }}
```

```yaml
# .github/workflows/CompatHelper.yml
name: CompatHelper
on:
  schedule:
    - cron: 0 0 * * *
  workflow_dispatch:
jobs:
  CompatHelper:
    runs-on: ubuntu-latest
    permissions:  # CompatHelper opens PRs; the repo must also allow Actions to create pull requests
      contents: write
      pull-requests: write
    steps:
      - name: Install and run CompatHelper
        run: |
          import Pkg
          Pkg.add(name="CompatHelper", uuid="aa819f21-2bde-4658-8897-bab36330d9b7", version="3")
          import CompatHelper
          CompatHelper.main()
        shell: julia --color=yes {0}
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
```

## Registration Workflow

> Registration is a public, external action. Only post the Registrator comment (step 2) when the user explicitly asks to register or publish the package; creating or scaffolding a package does not imply it.

| Step | Action |
|------|--------|
| 1. Prepare | Ensure all tests pass, docs build, compat entries set |
| 2. Register | Comment `@JuliaRegistrator register` on a commit |
| 3. Wait | Registrator opens PR to General registry (3-day wait for new packages) |
| 4. Tag | TagBot auto-creates GitHub release after merge |
| 5. Maintain | CompatHelper PRs keep dependency bounds current |

## Checklist

- [ ] Project.toml has UUID, version, and `[compat]` for all deps
- [ ] Module exports cover the public API
- [ ] Test suite in `test/` includes Aqua.jl quality checks
- [ ] Documenter.jl configured with `deploydocs` for GitHub Pages
- [ ] CI matrix tests against Julia 1.10+ (LTS and stable)
- [ ] TagBot workflow auto-tags releases on registration
- [ ] CompatHelper workflow keeps dependency bounds updated
- [ ] LICENSE file present (MIT recommended for Julia ecosystem)

---

**Version**: 1.0.6
