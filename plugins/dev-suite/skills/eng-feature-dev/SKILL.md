---
name: eng-feature-dev
description: Use when asked to plan, build or validate a scientific-computing feature, such as JAX, NumPyro, Diffrax, Julia SciML, a neural ODE or UDE, a PINN, parameter estimation, Bayesian inference or MCMC/NUTS sampling, an MD simulation, or any solver that must match a reference solution within a tolerance. Writes a correctness plan (reference solutions, tolerances), then implementation, numerical validation and CI, and resumes from `plan.md` and `validation.md`. Actions are plan, build, deploy and full. For general software features use feature-dev:feature-dev.
argument-hint: "[action] <feature-name> [options]"
allowed-tools: [Bash, Read, Write, Edit, Task, Skill, Glob, Grep]
---

# Scientific Feature Development

> **SEE ALSO:** For general software features (web, mobile, microservices) use `feature-dev:feature-dev` with
> `superpowers:writing-plans` and `superpowers:executing-plans`. This skill coordinates `science-suite` agents and
> `research-suite` methodology for numerical correctness, reproducibility and JAX/Julia deployment constraints.

$ARGUMENTS

## Arguments

Parse `[action] <feature-name> [options]`. If the first word is not an action, the action is `full` and that word is the
feature name. Before editing anything, stop and ask if the feature name is missing, there is an extra positional
argument, an option or its value is unknown, or two options conflict. Defaults: `--mode standard --methodology
traditional --deployment local`. When `--framework` or `--stack` is omitted, read them from the feature's code and
dependencies (`Project.toml` means julia; a Python project that depends on `jax` means jax, otherwise python); if the
repository disagrees with the option, or the feature spans both, ask.

| Action | Runs | What it reads and writes |
|--------|------|--------------------------|
| `plan` | Phase 1 | Writes `plan.md`; an existing one is reconciled as under `build`, never overwritten |
| `build` | Phases 1-3 | Reads `plan.md`, reconciles it with the current options (a saved `quick` plan under `--mode deep` gains the extra checks before Step 4), and runs Phase 1 first only if it is absent. Writes `validation.md` |
| `deploy` | Phase 4 | Needs `plan.md` and a passing `validation.md`. Stops before any edit if either is missing or `python3 <skill-dir>/scripts/validation_inputs.py check <validation.md>` prints a problem (status not `pass`, a recorded file missing or changed, a data file added, removed or changed). Recovery is in `references/artifacts.md` |
| `full` | Phases 1-4 | All of the above (default) |

Both files live in `docs/features/<feature-name>/` (or the repository's existing docs location). `plan.md` holds the
model, the check table and a `progress:` line; `validation.md` holds a `status:` line (`pending` until Step 8 finishes
and every blocking review finding is resolved, then `pass`), the evidence for each check and an `inputs` block. This
session writes them, because some agents below are read-only. `<skill-dir>` is this skill's base directory. Read `references/artifacts.md` before writing either
file. Once Step 4 starts, adding checks is fine; replacing a reference or relaxing a criterion needs the user's approval.

**Examples:**
```bash
/eng-feature-dev plan neural-ode-parameter-estimation --framework julia --methodology reproducible
/eng-feature-dev build jax-md-active-learning-loop --stack "JAX/JAX-MD/NumPyro"
/eng-feature-dev full bayesian-ude-workflow --mode deep --deployment reproducible
```

## Options

- `--mode <depth>`: the action selects the phases; the mode sets depth within them. `quick`: one reference case, no
  ADRs, no property tests. `standard`: every step as written. `deep`: adds a convergence-order study (at least three
  refinement levels, observed order against the expected order) in Step 7 and a second independent reference, planned in Step 3 and run in Step 8.
  Every mode keeps the finiteness, failure and diagnostics gates.
- `--framework <name>`: jax, julia, or python. Narrows the Step 4 table to that framework's rows and the `any` rows.
- `--stack <libs>`: the libraries in play, e.g. "JAX/JAX-MD/NumPyro" or "Lux/DifferentialEquations"
- `--methodology <approach>`: `traditional`; `tdd`: after Step 3, write the Step 7 reference-case tests and confirm they
  fail for the missing behavior (not a collection or fixture error) before Step 4, then reuse them in Step 7;
  `reproducible`: the lockfile is pinned before Step 4 instead of before Step 8, and seeds and run metadata go into
  `validation.md`.
- `--deployment <strategy>`: local, hpc (SLURM or multi-node), reproducible (CI replays the recorded validation entry point)

## Running the steps

Each step names an agent. Call it with the subagent tool (`Task` in this file's `allowed-tools`, shown as `Agent` in
recent Claude Code), using the qualified name as `subagent_type`, and pass the feature name, the step's goal, the paths
of `plan.md` and the files in scope, and what to return. Wait for the result and read it before the next step. After
each step before Step 8, this session saves what it produced into `plan.md`, so the next agent reads it; later results
go in `validation.md`. `dev-suite:quality-specialist` is read-only and runs in the background: it returns criteria and
findings, and this session writes the files and fixes. If an agent cannot run (its plugin is not installed), do that
step in this session and say so in the summary; for the review steps (3, 7, 8), say the check was not independently
reviewed.

**A failed gate stops the workflow** (`deploy`'s check and the lockfile stop are not gates: they end the run). Return to the Step 4 agent with the failing check, at most three attempts per gate,
then stop and ask the user. Loosening a tolerance or changing the scope is the user's decision, never a fix.

## Keeping the run moving

The steps chain without the user: when a step finishes, save its result and start the next one, and do not stop to
report. The only stops are the argument questions above, a failed gate after three attempts, a request to loosen a
tolerance or change scope, a login or permission only the user can give, and the end of the requested action (`plan`
after Phase 1, `build` after Phase 3, `full` after Phase 4). At a stop, send a `PushNotification` with the feature name
and the reason first, or print the reason as the last line if that tool is missing: a silent stop looks like a hang.

- After each step, update `progress:` (in `plan.md` until Step 8 starts, then in `validation.md`: `plan.md` is hashed).
  In a new or compacted session, read both files and continue from the step after `progress:`; a finished step is not
  repeated.
- Run slow work (Step 8's entry point, Step 9, HPC runs) in a background Bash call (`run_in_background`): its exit wakes
  this session, so start it and wait. Never sleep or poll.
- Steps 11 and 12 do not depend on each other: dispatch both in one message. In `--mode quick`, do Steps 1 and 2 in this
  session without agents; Step 3's review stays independent.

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
**Agent:** dev-suite:quality-specialist returns the criteria; this session writes the check table into `plan.md`

- Reference cases from an independent oracle (analytic solution, conserved quantity, published number), never the code
  under test; convergence-order checks where an order is expected, recording the refinement sequence, expected order and
  acceptance band (if no order applies, record why; `deep` then relies on its second reference)
- Per check: norm, dtype, `atol`/`rtol`, seed. Solver controls are written separately from comparison
  tolerances. A numerical reference is trusted only if refining its tolerance, mesh or step changes the compared
  quantity by less than a predeclared fraction (default one tenth) of the comparison tolerance. Runtime dtype is
  asserted (float64 where the tolerance needs it), not assumed
- Non-finite values, failed solves and non-convergence are failures that are surfaced, never masked

---

## Phase 2: Implementation

### Step 4: Core Numerics
Pick the agent by framework, then feature type. If several rows match, the most specific feature row implements (the first listed if tied) and the
framework row reviews JIT-safety or type stability.

| Framework | Feature | Agent |
|-----------|---------|-------|
| jax | JAX transforms, Diffrax, Optax, NumPyro models | science-suite:jax-pro |
| julia | SciML, DifferentialEquations, ModelingToolkit, Turing | science-suite:julia-pro |
| julia | Lux models, GPU kernels, MPI | science-suite:julia-ml-hpc |
| python | NumPy/SciPy numerics, typed APIs, native extensions | science-suite:python-pro |
| python | Classical ML or MLOps | science-suite:ml-expert |
| any | PINNs, neural operators, inverse PDE problems | science-suite:pinn-engineer |
| any | Bifurcation, chaos, SINDy, coupled oscillators | science-suite:nonlinear-dynamics-expert |
| any | FEM, constitutive models, rheology | science-suite:continuum-mechanics-engineer |
| any | Neural architecture choice or training failure | science-suite:neural-network-master |
| any | MD or Monte Carlo simulation | science-suite:simulation-expert |
| any | Stat-mech theory, stochastic dynamics, correlation analysis | science-suite:statistical-physicist |

- Pure, JIT-safe (JAX) or type-stable (Julia) hot paths
- Explicit seeds and PRNG key handling; the splitting scheme is recorded
- Unit tests alongside each function

### Step 5: Data & I/O
**Agent:** science-suite:python-pro (JAX or Python) or the Step 4 agent (Julia)

- Loaders and writers with runtime validation
- No silent subsampling or truncation; log any that is enabled
- Typed configuration objects

### Step 6: Inference or Fitting Pipeline (if the feature has one)
**Agent:** the Step 4 agent

- The gates below go into the Step 3 check table, so Step 8 reruns them
- Sampling: warm start (NLSQ or optimizer) before sampling, and independently seeded chains (default four)
- Multi-chain MCMC gate, computed with ArviZ or MCMCDiagnosticTools.jl after warmup: rank-normalized split R-hat ≤ 1.01
  and bulk and tail ESS ≥ 400 in total for each reported quantity. HMC/NUTS adds BFMI ≥ 0.3 per chain and zero
  divergences: retain the post-warmup Hamiltonian energy and divergence flags per chain and draw (NumPyro `energy`
  and `diverging` extra fields, Turing `hamiltonian_energy` and `numerical_error`) and compute BFMI from the energy
  trace. Other samplers declare their own diagnostics in
  `plan.md`. A missed threshold, or a required diagnostic that is missing, NaN or infinite, fails the gate; it is not
  just logged
- Optimizer-only fits: gate on the solver's status and a convergence criterion declared in `plan.md`; report the final
  residual

---

## Phase 3: Validation

### Step 7: Test Suite
Write tests in this session (`/test-generate <implementation path> --scientific --property-based`, without
`--property-based` in quick mode), with the references and tolerances from `plan.md` rather than the command's defaults,
reusing any `tdd` tests; **dev-suite:quality-specialist** reviews them.

- Reference-case and convergence-order tests from Step 3
- Property-based invariants (symmetries, conservation laws)
- JAX `jit`/`vmap`/`grad` consistency or Julia `@inferred` type-stability

### Step 8: Numerical Validation
**Agent:** this session sets `validation.md` to `pending` before any check runs, runs the checks and saves the evidence;
dev-suite:quality-specialist then reviews it and this session records its verdict

- A lockfile (`uv.lock` or `Manifest.toml`) exists in every methodology and the checks run in that locked environment;
  if the environment cannot be locked, stop before writing a passing `validation.md`
- Every check in `plan.md` is run, inference gates from fresh draws; its observed value, threshold and verdict are recorded
- Any non-finite output or gradient, failed solver status, or non-convergence is a failure
- Gradients: a directional derivative against an analytic gradient, or against centered finite differences in float64
  swept over several step sizes at smooth points; the error must reach the planned tolerance at the best step
- Reproducibility: the entry point runs the workload twice in fresh processes with the same recorded seed and configuration (chain
  seeds derived the same way) and separate output directories, so no cached result is shared (each run gets an empty result-cache location; a JIT compilation cache may be shared), and
  compares the two. Results are bitwise equal on CPU unless `plan.md` justifies a tolerance (GPU or threaded
  reductions); record backend and hardware
- Write the `inputs` block with `<skill-dir>/scripts/validation_inputs.py write` (`references/artifacts.md`); `deploy` rechecks it with `check`

### Step 9: Performance
Profile a jax or julia entry script with `/benchmark --target <entry script> --backend <jax|julia> --profile both`
(science-suite). For other Python features, a library with no runnable entry script, or if science-suite is not installed, profile a representative workload
with the framework's own profiler in this session and record the command; the Step 4 agent applies the fixes.

- Measure before optimizing; compare under the same conditions
- JIT compile time reported separately from run time
- No correctness tolerance is loosened to gain speed. After any change made here, rerun Steps 7 and 8 and rewrite
  `validation.md`

---

## Phase 4: Deployment & Operations

Start only from a passing `validation.md` whose inputs still match (see `deploy` above).

### Step 10: CI
**Agent:** dev-suite:automation-engineer

- Lockfile-pinned environment (`uv.lock` or `Manifest.toml`)
- Test suite on every pull request; `--deployment reproducible` adds a CI job that provisions and verifies the recorded fixtures and data (not the source: that is the pull
  request's own, and a changed source needs a fresh passing `validation.md`), then runs the entry point recorded in
  `validation.md`; if an input cannot be provisioned, report the replay as blocked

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
| 1 | `plan.md` holds the model, the check table and the chosen reference cases |
| 2 | Implementation complete; unit tests pass; I/O validated; inference gates met |
| 3 | Every check in `validation.md` passes; gradients verified; fresh-process reruns reproduce |
| 4 | CI green from the lockfile; docs include reproduction instructions |

End with a summary: what ran, what failed or was skipped, which steps ran without an independent reviewer, and what
was not verified.
