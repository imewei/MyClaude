---
name: numerical-prototype
disable-model-invocation: true
description: Optional track of the research-spark pipeline, called from Stage 8 (minimum viable evidence) as the pilot or simulation that 08_evidence.md `## Pilot` names. It is not a numbered stage and never appears in `stages_completed`. Converts the theory track's T2_formalism.tex into a running numerical prototype (JAX or Julia, chosen per physical system) and produces a concrete predicted observable matching a metric row in 08_evidence.md, after passing three required validation passes (analytic-limit recovery, synthetic benchmark, convergence study). Triggers when the user has a formalized theory and wants to turn it into code, or on phrases like "prototype the model", "build a JAX or Julia simulation of the theory", "produce the predicted observable", "validate the solver against analytic limits", "do the convergence study", "implement the formalism", "prototype a relaxation fit", "simple memory model", "simulate the scattering", "Siegert benchmark", or when Stage 8 names a simulation as the pilot. Catches pathologies the analytics hide (stiffness, IC sensitivity, narrow validity) by running the math instead of just staring at it. Produces artifacts/T3_prototype.md plus code/.
---

# numerical-prototype

Optional track, called from Stage 8. Converts the formalism into a running solver, runs three validation passes, and emits the predicted observable that the evidence plan and the review can use. The core never requires it; it is recorded only as `tracks: {prototype: pending | done | skipped (reason)}` in `_state.yaml`.

## Why this is a separate track from the theory track

A derived equation and a running solver reveal different failure modes. The derivation says what the equation claims; the prototype says whether it integrates stably, converges under refinement, and gives a physically interpretable output. Prototyping routinely catches:

- Stiffness the analytics do not flag
- Initial-condition sensitivity that ensemble averages suppress
- Regime narrowing (the theory formally holds for all parameters; the solver is sensible only in a subset)
- Sign and coefficient errors that survived the limit checks

It also gives Stage 8 a clean interface: the predicted observable file, read as-is without understanding the simulation.

## Prerequisites

- Stage 8 is in progress and `08_evidence.md` `## Pilot` names this prototype. The user opts in; the track is never entered automatically.
- `artifacts/T2_formalism.tex` exists and compiles, with labeled equations (the reconciliation check reads labels). `T1_theory.md` is its prose companion.
- If theory was skipped or `T2_formalism.tex` is missing, stop and offer the theory track first (`theory-scaffold`). Without a formalism there are no analytic limits to validate the solver against.

## Workflow

### 1. Load inputs and choose the language

Read `T1_theory.md` and `T2_formalism.tex`. Read `08_evidence.md`: the design table and claim-to-evidence matrix. Pull out the equations to solve, state variables, parameters with physical ranges (usually from the dimensionless-groups section), and boundary and initial conditions.

The predicted observable must be a quantity in the `08_evidence.md` metric rows (dependent variable, how it is measured, expected effect size), so Stage 8 can compare it directly with what the study measures. If the formalism cannot yield that quantity, record the gap in `T3_prototype.md` instead of substituting a more convenient observable.

**Choose JAX or Julia**, and record the choice with a one-line rationale in `T3_prototype.md`. Prefer **Julia** (`@sciml` environment unless noted) when any of these fire:

- `T1_theory.md` carries a gray-box spec (the theory track's SciML boundary, filled from its `graybox_boundary.md` template)
- The governing equations are stiff ODEs, DAEs, or PDEs
- The claim involves bifurcation, chaos, or pattern formation (DynamicalSystems.jl)
- The claim requires equation discovery (SINDy) rather than a fixed governing equation
- The primary uncertainty quantification needs NUTS, Consensus MC, or NRPT (`@bayes`, Turing + Pigeons) rather than NumPyro
- The theory is naturally posed as a PDE solved by a physics-informed neural net (`@pinn`, NeuralPDE)

**Default to JAX** otherwise: general stochastic or particle simulations, GPU-batched Monte Carlo (vmap/pmap), or continuity with an existing JAX-based lab pipeline (homodyne, heterodyne, RheoJax). If no Julia trigger fires, JAX is the default, not an open choice to re-litigate each time.

Before writing any code, load the matching code architecture rules in full:
- **JAX:** `../_research-commons/code_architecture/jax_first_rules.md`, `env_conventions.md`, `testing_conventions.md`, `repo_layout.md`.
- **Julia:** `../_research-commons/code_architecture/julia_first_rules.md` (env choice, type stability, Project.toml/Manifest.toml, `@testset`, package layout, the juliacall bridge to the Python validation scripts).

Load only the set matching the choice, not both. Code that ignores these conventions fragments the ecosystem.

### 2. Build the minimal implementation

**JAX:** `templates/prototype_skeleton.py`. In order:

- **State.** A registered-pytree dataclass holding state variables. Dtype consistent per module policy.
- **Params.** Separate from state. Physical parameters that do not vary during integration.
- **Forward operator.** `step(state, key, params) -> new_state`. Pure, jit-able, no Python loops. `jax.vmap` for batching, `jax.lax.scan` for time integration.
- **Observable extractor.** `extract_observable(trajectory, params) -> Observable` in the format Stage 8 expects (see `templates/predicted_observable.md`).

**Julia:** `templates/prototype_skeleton.jl`. Same shape: a `Params` struct, a `State` struct, a type-stable `step!` that mutates state in place, an `integrate!` loop (swap in `OrdinaryDiffEq.jl`'s `ODEProblem`/`SDEProblem` if the equation is stiff), and an `extract_observable` returning the identity/values subset of the schema in `templates/predicted_observable.md` (combine with uncertainty and units via `observable_extractor.py` before the write-up).

Keep it minimal either way. Adaptive timestepping, multi-device parallelism, exotic boundary conditions: all deferred. The goal is to run the theory and produce an observable. Code goes in `code/`.

### 3. Run the three validation passes

None can be skipped. Each catches a different failure mode. Both scripts are language-agnostic: they call a Python callable and compare array-likes. For a Julia prototype, write a thin `juliacall` shim exposing `run()`/`sim()`/`ref()` functions that call into the Julia module and return the result (juliacall arrays convert to NumPy automatically).

**Pass 1: analytic-limit recovery.** Switch off the new physics (set the new-physics parameter to zero, or take a known limit) and verify the solver reproduces the analytic reference within documented tolerance. `python3 ${CLAUDE_PLUGIN_ROOT}/skills/numerical-prototype/scripts/limit_recovery_check.py <module.py>`. Common tolerance: 1e-3 for stochastic solvers, 1e-6 for deterministic. A constant ratio between result and reference usually means a factor-of-2 or pi error; timestep-dependent deviation usually means a sign error that cancels in steady state but grows in transient. Do not proceed if this fails: the error is in the derivation, the implementation, or an unstated assumption, and hunting it down is the work.

**Pass 2: synthetic benchmark.** A problem with a known analytic answer that exercises the *new* physics, not just the limiting case. Examples: Ornstein-Uhlenbeck for stochastic solvers; a simple reversible reaction for bond-exchange work; a sphere form factor for scattering solvers. Same tolerance discipline. Soft-matter limits (stretched exponential, Maxwell moduli, hysteron memory, Siegert speckle) are in `references/soft-matter-prototypes.md`.

**Pass 3: convergence study.** Vary timestep, grid, or particle count across at least three resolutions. `python3 ${CLAUDE_PLUGIN_ROOT}/skills/numerical-prototype/scripts/convergence_study.py <module.py> --values <v1> <v2> <v3> --param-name <arg of run()> --expected-order <p>` does Richardson extrapolation and reports the extrapolated value, the empirical convergence order and each resolution's relative error. The values must be a resolution scale that shrinks with refinement (dt, h; for particle count pass 1/N and have `run()` convert), at a constant ratio between successive values, and `--param-name` (default `dt`) must name the keyword `run()` accepts. For this script `run()` must return a scalar: reduce a field to one number (the predicted observable; an arbitrary norm can converge while the prediction does not) first. The script gives no uncertainty interval, and an order mismatch with `--expected-order` is only printed in `message` (the exit code follows the 5% relative-error test alone), so read the message: when the runs converge at the expected order, use the gap between the finest-resolution value and the extrapolated value as the discretization-error indicator (with no extrapolated value, report that there is none), and the empirical order should match the integrator's expected order.

### 4. Emit the predicted observable

Follow `templates/predicted_observable.md`: observable values with units; uncertainty decomposed into numerical (convergence), parametric (parameter ranges), and statistical (stochastic ensembles); temporal and spatial structure; noise model for the eventual measurement; expected SNR at typical conditions. An observable without uncertainty bounds is not actionable; Stage 8 cannot build a capability map against it.

### 5. Reconcile code against formalism

**JAX:** `python3 ${CLAUDE_PLUGIN_ROOT}/skills/_research-commons/scripts/formalism_code_reconcile.py <workspace>/artifacts/T2_formalism.tex <workspace>/code` compares symbols in `T2_formalism.tex` against symbols in the code. It flags LaTeX symbols missing from code (forgot to implement) and the reverse (implemented but not documented). Resolve mismatches before finalizing.

**Julia:** the script parses Python via `ast` and does not read `.jl` files. Reconcile manually: read the labeled equations in `T2_formalism.tex`, check each symbol appears in the Julia source (function arguments, struct fields, named constants), and record mismatches in the reconciliation section of `T3_prototype.md`.

### 6. Write `T3_prototype.md`, feed back, lint

Structure: what was implemented; validation results for all three passes (with plots, `templates/validation_report.md`); predicted observable summary and path; reconciliation; known limitations; open questions for Stage 8; and the `## Weakest assumption` block from `../_research-commons/scripts/uncertainty.py`.

Feed back without renumbering: add a short note under `## Pilot` in `08_evidence.md` (what ran, which passes held, the predicted observable and its uncertainty) and update the effect-size estimate in the design table's metric rows. Style-lint with `python3 ${CLAUDE_PLUGIN_ROOT}/skills/_research-commons/scripts/style_lint.py --strict <workspace>/artifacts/T3_prototype.md`. Set `tracks.prototype: done` in `_state.yaml` (not in `stages_completed`) and update `idea_canvas.md` sections E (pilot) and G (feasibility, uncertainties).

## Failure modes worth naming

- **Skipping validation because "the code looks right."** Visual inspection misses sign errors and dropped terms consistently.
- **Running the convergence study at one resolution and declaring convergence.** Richardson needs three; a single run says nothing about numerical artifacts.
- **Emitting a scalar predicted observable with no uncertainty.** Stage 8 has nothing to plan against. "Large and hard to quantify" is still more informative than silence.
- **Python loops in the jit-compiled physics core (JAX), or type-unstable hot loops (Julia).** If vmap and scan cannot express the computation, or `@code_warntype` shows `Any`/`Union` in the step function, redesign the state representation, not the integrator.
- **Defaulting to JAX or Julia out of habit rather than the step 1 criteria.** The wrong language for a stiff system or a gray-box UDE costs more than the prototype itself.

## Templates and scripts

- `templates/prototype_skeleton.py`: JAX scaffold
- `templates/prototype_skeleton.jl`: Julia scaffold
- `templates/validation_report.md`: structure for the three passes
- `templates/predicted_observable.md`: standardized handoff format for Stage 8
- `scripts/convergence_study.py`: Richardson-extrapolation driver (language-agnostic; bridge Julia via juliacall)
- `scripts/limit_recovery_check.py`: limit-recovery runner (language-agnostic)
- `scripts/observable_extractor.py`: pulls observables from a trajectory in canonical format
- Shared: `../_research-commons/code_architecture/` (JAX quartet plus `julia_first_rules.md`)

## Worked domain notes: relaxation, memory and scattering

Use JAX with float64, Optimistix least-squares warm starts and NumPyro with ArviZ diagnostics (or Julia SciML and Turing), one stored root seed and a known limit for every model. Report `tau` and `alpha` jointly with specimen-level uncertainty, and say whether a relaxation time belongs to `g1` or `g2 - 1`. `references/soft-matter-prototypes.md` has the limit table, a tested check script (numpy and scipy) and a NumPyro sketch (illustrative, not run). Technical depth: `science-suite:statistical-physics-hub`, `science-suite:continuum-mechanics-and-rheology`, `science-suite:bayesian-inference`.

## Fan-out (Claude Code multi-agent)

Forward simulation, limit-recovery pass, synthetic-benchmark pass, convergence study, and reconciliation can each run as sub-agents. A synthesis sub-agent merges the validation results into the report.

## Handoff

Return to [experiment-designer](../experiment-designer/SKILL.md) (Stage 8), which reads the `## Pilot` note and, in `## Detailed plan` mode, the predicted observable file as the target signal; Stage 9 ([premortem-critique](../premortem-critique/SKILL.md)) reads `T3_prototype.md` if it exists. If the observable has structure at 10 ms, the capability map must show an instrument with temporal resolution meaningfully below 10 ms, or the plan flags high risk and requires a mitigation. That comparison is mechanical because the observable file is standardized.
