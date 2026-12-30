---
name: refactor-clean
description: Use when asked to refactor or clean up existing code at a path without changing behavior (code smells, long methods, duplication, SOLID violations). For a framework or language migration use /modernize.
argument-hint: "<path-to-code> [--quick|--comprehensive]"
allowed-tools: [Read, Write, Edit, Bash, Grep, Glob, Task]
---

# Refactor and Clean Code

Analyze and refactor code to improve quality, maintainability, and performance.

## Target

$ARGUMENTS

Routes to `code-simplifier` — standalone use on the target path, not the `/review-pr` fan-out pass.

---

## Mode Selection

| Mode | Duration | Scope |
|------|----------|-------|
| `--quick` | 5-10 min | Immediate fixes (rename, constants, dead code) |
| standard (default) | 15-30 min | Full code smell analysis, SOLID violations, method extraction |
| `--comprehensive` | 30-90 min | Deep architectural analysis, design patterns, metrics |

---

## Phase 1: Code Analysis

### Code Smells

| Smell | Threshold |
|-------|-----------|
| Long methods | >20 lines |
| Large classes | >200 lines |
| Duplicate code | Any significant blocks |
| Complex conditionals | Nested >3 levels |
| Magic numbers | Hardcoded values |
| Poor naming | Non-descriptive identifiers |

### SOLID Violations

| Principle | Violation Indicator |
|-----------|---------------------|
| **SRP** | Class/function with multiple responsibilities |
| **OCP** | Modification required to add features |
| **LSP** | Subclasses not substitutable for base |
| **ISP** | Clients depend on unused interfaces |
| **DIP** | High-level modules depend on low-level |

---

## Phase 2: Refactoring Strategy

### Quick Fixes (Quick Mode)

| Fix | Action |
|-----|--------|
| Magic numbers | Extract to named constants |
| Poor naming | Rename to descriptive names |
| Dead code | Delete unused imports and variables; delete a function only after a repository-wide search shows no caller, export or dynamic use |
| Boolean expressions | Simplify `== True` → direct check |

### Method Extraction (Standard Mode)
- Split methods that do more than one thing (length over 20 lines is a prompt to look, not a reason to split)
- Each method should do one thing
- Clear, descriptive method names

```python
# before: loads, filters and reports in one function
def report(path):
    rows = [r for r in load(path) if r["ok"] and r["value"] > 0]
    print(f"{len(rows)} valid, mean {sum(r['value'] for r in rows) / len(rows):.2f}")

# after: the filter has a name and a test of its own; the output is unchanged
def valid_rows(rows):
    return [r for r in rows if r["ok"] and r["value"] > 0]

def report(path):
    rows = valid_rows(load(path))
    print(f"{len(rows)} valid, mean {sum(r['value'] for r in rows) / len(rows):.2f}")
```

### Class Decomposition (Comprehensive Mode)
- Extract responsibilities to separate classes
- Create interfaces for dependencies
- Use dependency injection
- Favor composition over inheritance

---

## Phase 3: Apply SOLID Principles

| Principle | Refactoring Action |
|-----------|-------------------|
| **SRP** | Extract mixed responsibilities → separate classes (e.g., UserManager → UserValidator + UserRepository + EmailService) |
| **OCP** | Replace conditionals with polymorphism, use Strategy pattern |
| **LSP** | Use interfaces over deep inheritance hierarchies |
| **ISP** | Split fat interfaces into focused ones |
| **DIP** | Inject abstractions, not concretions |

---

## Phase 4: Design Patterns (Comprehensive)

| Pattern | Use Case |
|---------|----------|
| Factory | Complex object creation |
| Strategy | Algorithm variants |
| Observer | Event handling |
| Repository | Data access |
| Decorator | Extending behavior |

---

## Phase 5: Verification

### Safety Checklist

**Before:**
- [ ] All tests pass (with no tests on the target, write characterization tests first, or say the change is unverified)
- [ ] Existing uncommitted changes noted, so they are not mixed into the refactor
- [ ] Code behavior understood

**During:**
- [ ] One refactoring at a time
- [ ] Tests after each change
- [ ] Commit after each success only if the user asked for commits; otherwise leave the changes uncommitted

**After:**
- [ ] Full test suite passes
- [ ] No performance regression
- [ ] Documentation updated

Run the project's own test, type-check, lint and build commands (from its CI file, `Makefile`, `package.json` or `pyproject.toml`).

---

## Metrics (Comprehensive Mode)

| Metric | Poor | Target | Excellent |
|--------|------|--------|-----------|
| Cyclomatic Complexity | >20 | <10 | <5 |
| Code Duplication | >10% | <5% | <2% |
| Test Coverage | <60% | >80% | >90% |
| Maintainability Index | <40 | >60 | >80 |

---

## Common Scenarios

| Scenario | Strategy |
|----------|----------|
| **Legacy Monolith (500+ lines)** | Identify responsibilities → Extract classes → Create interfaces → Apply DI |
| **Spaghetti Code (nested if/else)** | Guard clauses → Extract conditions → Replace with polymorphism |
| **God Object** | Apply SRP → Extract Repository, Service, Validator classes |

---

## When NOT to Refactor

- Code about to be deleted/replaced
- Under tight deadline (defer to backlog)
- No test coverage and can't add tests
- Performance-critical hot path (profile first)

---

## Output

1. **Analysis Summary** - Smells, violations, metrics
2. **Refactoring Plan** - Prioritized changes with effort/risk
3. **Refactored Code** - Complete working implementation
4. **Verification Steps** - Commands to validate
