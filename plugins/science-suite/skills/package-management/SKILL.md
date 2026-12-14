---
name: package-management
disable-model-invocation: true
description: Master Julia package management with Pkg.jl, Project.toml, and Manifest.toml for reproducible environments. Use when managing dependencies, specifying compatibility bounds, or setting up project environments. Also use when adding/removing packages, pinning versions, creating stacked environments, resolving dependency conflicts, or understanding the difference between Project.toml and Manifest.toml. Use proactively when the user mentions Julia dependency issues, environment setup, or asks how to make Julia projects reproducible.
---

# Julia Package Management

## Expert Agent

For Julia package management, dependency resolution, and reproducible environments, delegate to:

- **`julia-pro`**: Julia ecosystem, Pkg.jl, and environment management.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`

Pkg.jl workflows for reproducible Julia environments.

---

## Project.toml Structure

```toml
name = "MyPackage"
uuid = "12345678-1234-1234-1234-123456789012"
version = "0.1.0"

[deps]
DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"

[compat]
julia = "1.6"
DataFrames = "1.3"

[extras]
Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[targets]
test = ["Test"]
```

---

## Core Pkg.jl Commands

| Command | Purpose |
|---------|---------|
| `Pkg.activate(".")` | Activate current project |
| `Pkg.instantiate()` | Install from Manifest.toml |
| `Pkg.add("Package")` | Add package |
| `Pkg.update()` | Update all packages |
| `Pkg.develop("Pkg")` | Link local package |
| `Pkg.status()` | List installed packages |
| `Pkg.test()` | Run package tests |

---

## Compatibility Bounds

```toml
[compat]
# Caret: bound is the next change of the left-most non-zero component
DataFrames = "^1.2.3"   # >=1.2.3, <2.0.0  (but ^0.2.3 is <0.3.0, ^0.0.3 is <0.0.4)

# Tilde: Allow only patch updates
CSV = "~X.Y.Z"          # >=X.Y.Z, <X.(Y+1).0

# Range
Plots = "A.B - C.D"     # >=A.B.0, <(C.D+1)
```

---

## Environment Workflow

```julia
using Pkg

# Activate project environment
Pkg.activate(".")

# Install exact versions from Manifest
Pkg.instantiate()

# Add packages (these change the environment and download code: run only
# when the user asks to install or change dependencies, not when just
# explaining an environment or diagnosing a conflict)
Pkg.add("DataFrames")
Pkg.add(url="https://github.com/user/Pkg.git")

# Development mode
Pkg.develop(path="path/to/local/pkg")
Pkg.free("Package")  # Back to registry version
```

---

## Best Practices

| Practice | Implementation |
|----------|----------------|
| Always specify [compat] | Prevents breaking updates |
| Commit Project.toml | Required for all projects |
| Commit Manifest.toml | For apps, NOT packages |
| Use instantiate() | For reproducibility |
| Regular updates | `Pkg.update()` frequently |
| Use Revise.jl | For interactive development |

---

## Checklist

- [ ] Project.toml created with deps
- [ ] [compat] bounds specified
- [ ] Environment activated
- [ ] Dependencies installed
- [ ] Test dependencies in [extras]
- [ ] Manifest.toml committed (for apps)

---

**Version**: 1.0.5
