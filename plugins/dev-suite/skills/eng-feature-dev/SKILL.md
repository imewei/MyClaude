---
name: eng-feature-dev
description: Use when asked to plan, build or validate a scientific-computing feature, such as JAX, NumPyro, Diffrax, Julia SciML, a neural ODE or UDE, parameter estimation, Bayesian inference or an MD simulation. Writes a correctness plan (reference solutions, tolerances), then implementation, numerical validation and CI. Actions are plan, build, deploy and full. For general software features use feature-dev:feature-dev.
argument-hint: <action> <feature-name> [options]
allowed-tools: [Bash, Read, Write, Edit, Task, Glob, Grep, ScheduleWakeup]
---

# Scientific Feature Development

> **SEE ALSO:** For general software feature development (web, mobile, microservices), use `feature-dev:feature-dev`
> combined with `superpowers:writing-plans` and `superpowers:executing-plans`.
> This command orchestrates **scientific feature development**: coordinates `science-suite` agents (`jax-pro`,
> `julia-pro`, `ml-expert`, `simulation-expert`, `statistical-physicist`), integrates `research-suite` methodology
> (correctness gates, literature grounding), and handles reproducibility requirements, JAX/Julia deployment constraints,
> and numerical correctness SLOs.

$ARGUMENTS

## Actions

| Action | Runs | Description |
|--------|------|-------------|
| `plan` | Phase 1 | Formulation, architecture, and correctness plan only |
| `build` | Phases 1-3 | Implementation with validation |
| `deploy` | Phase 4 | CI, runs, and documentation for a feature already built |
| `full` | Phases 1-4 | Complete end-to-end workflow (default) |

**Examples:**
```bash
/eng-feature-dev plan neural-ode-parameter-estimation --framework julia --methodology reproducible
/eng-feature-dev build jax-md-active-learning-loop --stack "JAX/JAX-MD/NumPyro"
/eng-feature-dev full bayesian-ude-workflow --mode deep --deployment reproducible
```

## Options

- `--mode <depth>`: the action alone selects the phases; the mode sets depth within them. quick: one reference case, no
  ADRs, no property tests. standard (default): every step as written. deep: adds a convergence-order study in Step 7 and
  a second independent reference in Step 8.
- `--framework <name>`: jax, julia, or python. Narrows the Step 4 table to that framework's rows.
- `--stack <libs>`: the libraries in play, e.g. "JAX/JAX-MD/NumPyro" or "Lux/DifferentialEquations"
- `--methodology <approach>`: traditional, tdd (tests first), reproducible (seeds, lockfile, and run metadata are gates)
- `--deployment <strategy>`: local, hpc (SLURM or multi-node), reproducible (CI reruns the validation suite)

## Agents

Steps name agents from three plugins. `dev-suite:*` agents are always present. If `science-suite` or `research-suite`
is not installed, do that step in this session and say so in the summary.

---

## Phase 1: Discovery & Design

### Step 1: Problem Formulation
**Agent:** research-suite:research-expert

- Governing equations or model, with assumptions and regime of validity
- Literature grounding: the method's source and known failure modes
- Acceptance criteria as numbers: tolerances against a reference solution, analytic limit, or published result

### Step 2: Numerical Architecture
**Agent:** dev-suite:software-architect

- Module boundaries: numerics separate from I/O and any UI
- Data flow and host-device transfers; array shapes and dtypes at each boundary
- Validation at I/O boundaries (shape, dtype, NaN, monotonicity)
- ADRs for solver, discretization, and precision choices

### Step 3: Correctness Plan
**Agent:** dev-suite:quality-specialist

- Reference cases: analytic solutions, conserved quantities, convergence-order checks
- Seeds, precision (float64 where needed), and tolerance for each check
- Failure reporting: non-finite values, failed solves, and non-convergence are surfaced, never masked

---

## Phase 2: Implementation

### Step 4: Core Numerics
Pick the agent by framework, then feature type:

| Framework | Feature | Agent |
|-----------|---------|-------|
| jax | JAX transforms, Diffrax, Optax, NumPyro models | science-suite:jax-pro |
| julia | SciML, DifferentialEquations, ModelingToolkit, Turing | science-suite:julia-pro |
| julia | Lux models, GPU kernels, MPI | science-suite:julia-ml-hpc |
| python | NumPy/SciPy numerics, typed APIs, native extensions | science-suite:python-pro |
| python | Classical ML or MLOps | science-suite:ml-expert |
| any | MD or Monte Carlo simulation | science-suite:simulation-expert |
| any | Stat-mech theory, stochastic dynamics, correlation analysis | science-suite:statistical-physicist |

- Pure, JIT-safe (JAX) or type-stable (Julia) hot paths
- Explicit seeds and PRNG key handling
- Unit tests alongside each function

### Step 5: Data & I/O
**Agent:** science-suite:python-pro (Python) or the Step 4 agent (Julia)

- Loaders and writers with runtime validation
- No silent subsampling or truncation; log any that is enabled
- Typed configuration objects

### Step 6: Inference or Fitting Pipeline (if the feature has one)
**Agent:** the Step 4 agent

- Warm start (NLSQ or optimizer) before sampling
- Convergence diagnostics logged: R-hat, ESS, BFMI, divergences

---

## Phase 3: Validation

### Step 7: Test Suite
Write tests in this session (`/test-generate <implementation path> --scientific`); **dev-suite:quality-specialist** reviews them.

- Reference-case and convergence-order tests from Step 3
- Property-based invariants (symmetries, conservation laws)
- JAX `jit`/`vmap`/`grad` consistency or Julia `@inferred` type-stability

### Step 8: Numerical Validation
**Agent:** dev-suite:quality-specialist

- Results meet the Step 1 tolerances
- Gradients checked against finite differences
- Reproducibility: same seed gives the same result across two runs

### Step 9: Performance
Profile with `/benchmark` (science-suite), or with the framework's own profiler in this session if science-suite is
not installed; the Step 4 agent applies the fixes.

- Measure before optimizing; compare under the same conditions
- JIT compile time reported separately from run time
- No correctness tolerance is loosened to gain speed

---

## Phase 4: Deployment & Operations

### Step 10: CI
**Agent:** dev-suite:automation-engineer

- Lockfile-pinned environment (`uv.lock` or `Manifest.toml`)
- Test and validation suite on every pull request

### Step 11: Runs and Monitoring (`--deployment hpc`)
**Agent:** science-suite:simulation-expert for job scripts; dev-suite:sre-expert for monitoring

- SLURM scripts with checkpoint and resume
- Structured logs for convergence and diagnostics

### Step 12: Documentation
**Agent:** dev-suite:documentation-expert

- Method description with equations and references
- API reference and one runnable example
- Reproduction instructions: seeds, versions, hardware

---

## Success Criteria

| Phase | Criteria |
|-------|----------|
| 1 | Model and acceptance tolerances written down; reference cases chosen |
| 2 | Implementation complete; unit tests pass; I/O validated |
| 3 | Step 1 tolerances met; gradients verified; reruns reproduce |
| 4 | CI green from the lockfile; docs include reproduction instructions |
