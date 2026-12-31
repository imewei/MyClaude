<!-- Generated: edit the sources in agent-standards/, not this file. -->

Policy: scientific-agent-standards 1.0.0-rc.3 (mixed-julia-jax)

Keywords: **MUST** / **MUST NOT** are mandatory. **SHOULD** / **SHOULD NOT** are strong defaults; a deviation needs a stated reason. **MAY** is optional. Bracketed IDs link to evidence in the standards repository. Project-specific requirements and user authorization govern the work; if one conflicts with a MUST rule, stop and ask.

## Numerical and scientific integrity

- **MUST NOT** claim that a test, benchmark, or simulation ran or passed unless it was executed in this session. **MUST** report the command and its actual outcome. [NI-01]
- **MUST NOT** change governing equations, scientific assumptions, precision, solver tolerances, objective functions, data splits, test assertions or tolerances, or acceptance thresholds merely to make code run or tests pass. **MUST** state and justify any material change. [NI-02]
- **MUST NOT** silently discard, zero, mask, impute, or skip failed solves, nonfinite values, invalid gradients, missing observations, or failed batch members. [NI-03]
- **MUST** treat a failed simulation or solve as an explicit outcome, handled by a stated policy: reject the batch, retry with justified solver settings, apply a documented penalty, or exclude and report. **MUST** report how many runs failed and why, with the failing inputs or a reproducible reference to a failure record (aggregate statistics suffice for large ensembles or confidential inputs), and how the policy could bias the result. [NI-04]
- **MUST NOT** use `stop_gradient`, custom derivative rules, clipping, or value replacement to suppress an error without a mathematical justification and an independent derivative or value check. [NI-05]
- **MUST NOT** introduce data leakage or report selectively. **MUST** preserve negative results and report every experimental exclusion. [NI-06]
- **MUST** compare algorithms at matched precision, accuracy, hardware, and problem size, or disclose the differences. [NI-07]

## Scientific engineering core

- **MUST** read the repository instructions, dependency manifests, existing tests, and relevant implementation before editing. **SHOULD** follow established conventions unless a change is explicitly requested. [SC-01]
- **MUST**, for nontrivial numerical changes, state the mathematical problem, assumptions, shapes, invariants, expected accuracy, and acceptance criteria, and check the assumptions a candidate algorithm requires (smoothness, stiffness, convexity, conditioning, problem size) before selecting it. [SC-02]
- **MUST** make precision (SC-13), tolerances, units, and scaling or nondimensionalization conventions explicit. [SC-03]
- **SHOULD** keep the model, numerical method, experiment configuration, and presentation separate. [SC-04]
- **SHOULD** reuse the repository, standard library, and installed packages, then write a plain function. **MUST NOT** add a class hierarchy, registry, factory, wrapper, option, cache, backend, fallback, or dependency without naming the requirement or measured limit that needs it. **MUST** verify APIs against the installed version; **MUST NOT** invent functions. [SC-05]
- **SHOULD** use stable formulations, appropriate scaling, linear solves rather than explicit inverses, and structure-aware algorithms. **MUST** check conditioning, domain constraints, and nonfinite values wherever they can arise. [SC-06]
- **MUST** document nondifferentiable operations, discontinuities, and gradient limitations in code that is differentiated. [SC-07]
- **MUST**, before interpreting fitted parameters, assess structural identifiability (from ideal, noise-free data: symbolic or sensitivity-rank analysis) and practical identifiability (from the actual data: profile likelihoods, Fisher-information conditioning, or posterior correlations), and report non-identifiable combinations. [SC-08]
- **MUST**, for consequential computational results, record seeds, dependency versions, data provenance, algorithm settings, precision, hardware, and the commands that produced them. [SC-09]
- **SHOULD** profile before optimizing, and estimate peak memory before designing for large data (dense float64 Jacobian: 8 x points x parameters bytes). **MUST** separate setup and compilation from steady-state timing, repeat measurements, and report only measured speedups. [SC-10]
- **MUST** keep changes scoped. **MUST NOT** rewrite unrelated code or weaken tests. **MUST**, before finishing, delete what the task added but does not need and rerun the affected tests. **SHOULD** merge similar formulas only if they share a meaning and must change together, and **SHOULD NOT** split a coherent algorithm to meet a size limit. [SC-11]
- **MUST** check array shapes where broadcasting could silently produce a wrong result (`(n,)` with `(n, 1)` yields `(n, n)`): assert shapes at public entry points. [SC-12]
- **MUST** perform scientific computation, including tests and reference solutions, in float64, complex128, and int64 or wider: inputs, parameters, state, accumulators, intermediates, and tolerances. **MUST NOT** use narrower types or reduced-precision modes (TF32, bfloat16, autocast), chosen or inherited from a framework or accelerator default, unless the user has explicitly authorized it for a named component. **MUST** then compare that component with an independent float64 or wider reference, bound the error it adds, and disclose it (NI-07). Exempt: Boolean masks, bit-level data whose width an external API fixes (PRNG key words), and narrow values built only to test a guard. [SC-13]
- **MUST** set the dtype where values enter a computation: literals, files, network and database input, device transfers, and libraries with narrower or platform-dependent defaults. **MUST** widen narrower input before any arithmetic unless SC-13 allows it. **MUST** assert result dtypes at public entry points and in tests: a 32-bit operand can survive mixed arithmetic. **SHOULD NOT** repeat these checks in internal functions or add precision classes or options. [SC-14]
- **MUST** bound int64 arithmetic where a count, index, product, factorial, cumulative sum, or hash can reach 2^63 - 1, with a range check or a wider type; integers wrap silently. [SC-15]
- **MUST** write computed results, checkpoints, and exchanged data at full precision, with no downcast, lossy filter, or truncated digits, unless the user has explicitly authorized it for a named output; then **MUST** disclose the error in the quantity used later (NI-07). Text needs 17 significant digits or the shortest round-trip form. Raw data keeps its native dtype on disk; **MUST** widen it on read (SC-14). **SHOULD** test that data read back has the dtype and values written. [SC-16]

## Verification

Three levels; passing one does not establish the next.

1. Implementation verification: is the specified model implemented correctly? Unit tests, reference implementations, review.
2. Numerical verification: is the mathematical problem solved accurately enough? Convergence studies, residuals, precision and tolerance refinement.
3. Scientific validation: does the model represent the phenomenon? Experimental data, predictive checks.

- **MUST** state which verification level each claim rests on. **MUST NOT** report solver convergence or passing tests as evidence of scientific validity. [VF-01]
- **MUST NOT** use the implementation under test, or an earlier version of it, as its sole reference solution. [VF-02]
- **SHOULD** check optimized implementations against a simpler reference implementation. [VF-03]
- **MUST** test the nominal, boundary, extreme, and failure cases that apply, including accepted degenerate inputs (zero, empty, singular, coincident) and rejection outside the supported domain. **SHOULD** use a few independent checks that a wrong implementation would fail. **SHOULD NOT** add near-duplicate tests, mocks of numerical code, or tests of private details. [VF-04]
- **MUST** distinguish absolute, relative, discretization, solver, floating-point, and statistical errors. **MUST** derive test tolerances from scale and error budgets, not arbitrary constants. [VF-05]
- **MUST** verify gradients independently when derivatives matter, against analytical derivatives, an independent implementation, or directional finite differences whose step and precision suit the conditioning. [VF-06]
- **SHOULD** test stochastic claims statistically rather than by identical random draws across platforms. [VF-07]
- **MUST** show that consequential numerical conclusions are stable under refinement of step size, mesh, tolerance, or precision. [VF-08]
- **MUST** judge solution quality by residuals or invariants appropriate to the problem, not by solver success status alone. [VF-10]
- **MUST**, before declaring completion, report changed files, mathematical implications, tests executed and their outcomes, the verification levels reached, remaining uncertainty, and untested platforms or configurations. Device-specific numerical or performance claims require runs on that device. **MUST** mark checks that do not apply as not applicable, with a reason. [VF-09]

## Agent governance

- **MUST NOT** reset, force-push, publish, merge, or delete user resources without authorization. **MUST NOT** commit credentials, private data, or large generated artifacts. [AG-01]
- **MUST** preserve user changes. [AG-02]
- **MUST**, in multi-agent work, verify an implementation independently of its author (a separate agent or session without the implementer's context). **SHOULD** use a different model for that review where one is available, plus an immutable baseline, one writer per worktree, bounded iteration, and evidence-based resolution. [AG-03]
- **MUST NOT** treat agent agreement or review approval as verification. Evidence comes from checks that were executed. [AG-04]
- **MAY** use Herdr (herdr-core, command `hc`) when authorized and available, and Jev skill suggestions when configured. Neither grants authority or overrides a MUST rule. [AG-05]
- **MAY** substitute one coding agent for another. **MUST** disclose the substitution and **MUST NOT** reduce mandatory verification because of it. [AG-06]

## Julia / SciML profile

- **SHOULD** use SciMLBase problem/solve interfaces and existing packages (OrdinaryDiffEq, NonlinearSolve, LinearSolve, Optimization, SciMLSensitivity, ModelingToolkit, Lux) where they fit. **MUST NOT** add packages only to conform to this list. [JL-01]
- **SHOULD** separate governing equations from algorithm choice, callbacks, tolerances, output sampling, and orchestration, and use `remake` for related problems. [JL-02]
- **SHOULD** use meaningful multiple dispatch, generic argument types, parametric concrete fields, function barriers, and local variables. **SHOULD NOT** annotate signatures or fields with a concrete `Float64` (that blocks AD duals and `BigFloat`), use abstractly typed fields, commit type piracy, or add an abstract type for one model, `@generated`, macros, or `Val` parameters without a demonstrated need. Element types follow the inputs (`similar`, `zero(T)`), else they are 64-bit (JL-15). **SHOULD** check inference with `@code_warntype` or JET for a demonstrated problem, and where a closure captures a reassigned variable (it is boxed). [JL-03]
- **MUST** test generic kernels with the number types and AD backends the code claims to support: `Float64`, `ComplexF64` for complex input, and AD (for example ForwardDiff duals or Enzyme). **SHOULD** add `BigFloat` as a higher-precision reference, and offset or GPU arrays when the code claims to support them. **MUST NOT** add `Float32` or `Float16` tests unless SC-13 allows it. [JL-04]
- **SHOULD** write immutable, out-of-place code when it is fast enough. **MAY** use `!`-suffixed mutating kernels with reusable buffers when measured allocation cost justifies them. **SHOULD NOT** mix both styles in one function. **MUST** document aliasing and thread-safety assumptions of mutating code. [JL-05]
- **SHOULD** use native loops with `eachindex`/`axes`, and choose views, broadcasting, BLAS, and sparse operations by measurement. [JL-06]
- **MUST NOT** scalar-index GPU arrays from host code outside a deliberate, narrow `@allowscalar` region; tests and scripts **MUST** run with scalar indexing disallowed. [JL-07]
- **MUST** justify solver choice by stiffness, regularity, size, accuracy, and structure. **SHOULD** exploit Jacobian sparsity or matrix-free products where they help, and model events with callbacks. [JL-08]
- **MUST** check `SciMLBase.successful_retcode(sol)` rather than comparing with `ReturnCode.Success`. **MUST** also confirm the intended termination condition was met: `ReturnCode.Terminated` counts as success. [JL-09]
- **MUST** choose AD and sensitivity methods by operation support, mutation, parameter and state dimensions, and memory. **SHOULD** use DifferentiationInterface where it fits. **MUST NOT** strip dual or tracked values. [JL-10]
- **SHOULD** benchmark with BenchmarkTools using interpolated inputs and representative sizes, and report allocations separately from compile time. `setup` runs once per sample, not per evaluation, so for code that mutates its input **MUST** use `evals=1` or restore the state inside the benchmarked expression. **MUST** synchronize asynchronous GPU work inside each timing (`CUDA.@sync`; `CUDA.@time` shows GPU allocations). [JL-11]
- **MUST NOT** add `@fastmath`, `@inbounds`, unsafe memory operations, or threading without stating the assumptions they rely on and testing correctness. **SHOULD** keep `@inbounds` regions narrow and avoid oversubscribing BLAS and Julia threads. [JL-12]
- **MUST** run from the repository environment (Project.toml and its Manifest policy), not the global environment. **MUST NOT** update unrelated dependencies. [JL-13]
- **SHOULD** run package tests with `julia --project=. -e 'using Pkg; Pkg.test()'`, or the repository's documented entry point. **MUST** report when dependencies or hardware are unavailable. [JL-14]
- **MUST** keep Julia code 64-bit by construction: write `1.0`, never `1.0f0`, `Float32(...)`, or `rand(Float32, ...)` (SC-13); write `complex(1.0, 2.0)`, because `1 + 2im` is `Complex{Int64}`; and use `Int64`. On GPUs, **MUST** pass `Float64` or `ComplexF64` to constructors and use `CuArray(A)`, not `cu(A)`: `CUDA.zeros(n)`, `CUDA.ones(n)`, and `CUDA.rand(n)` default to `Float32`, and `cu` narrows `Float64` and `ComplexF64`. **MUST** verify that the GPU executes `Float64` before relying on it. [JL-15]

## Python / JAX profile

- **SHOULD** use JAX-native operations inside transformed kernels, and NumPy, SciPy, or Polars only at explicit host boundaries or as independent references. **SHOULD NOT** force JAX into I/O, plotting, or orchestration. [JX-01]
- **SHOULD** prefer Diffrax, Optimistix, Lineax, Optax, and the project's existing Equinox, Flax, or probabilistic stack. **SHOULD NOT** migrate frameworks or add dependencies without need. [JX-02]
- **MUST** write numerical kernels as pure functions with explicit parameters, state, and PRNG keys, using registered PyTrees and functional updates (`x.at[i].set(v)`). **MUST** keep logging, file I/O, global mutation, and host conversions outside traced code. [JX-03]
- **MUST** test the transformation combinations the code needs (`jit`, `grad`, `vmap`, ...). **MUST NOT** convert traced values to Python scalars or branch on them in Python. [JX-04]
- **MUST** pick control flow for its differentiation needs: `while_loop`, and `fori_loop` with traced bounds, are forward-mode only. **SHOULD** use `scan`, `fori_loop` with static bounds, or implicit differentiation when reverse-mode gradients are needed. **MUST** keep loop-carry shapes and dtypes fixed. [JX-05]
- **MUST NOT** rely on out-of-bounds indexing, because it rarely raises: plain reads clamp to the nearest end, `.at[]` writes are dropped, and `mode="clip"` on a write silently overwrites an edge element. **MUST** validate indices at the boundary, or run `checkify` index checks and inspect the returned error; reads **MAY** instead use `mode="fill"` with a sentinel value that is then explicitly checked. [JX-06]
- **SHOULD** jit coherent outer functions, avoid re-creating jitted functions in loops, and mark only genuinely static arguments static. **SHOULD NOT** jit every helper, or add custom PyTrees or framework layers where functions and tuples or dicts suffice. **SHOULD** investigate recompilation rather than permanently disabling JIT. **MAY** use `lax.map(..., batch_size=)` or chunking when full `vmap` exceeds device memory. [JX-07]
- **MUST** split PRNG keys for independent draws and **MUST NOT** reuse a key unintentionally. **MAY** use `fold_in` for stable identifiers. **MUST** record seeds and any intentional common-random-number design. [JX-08]
- **MUST** enable x64 (`jax.config.update("jax_enable_x64", True)` or `JAX_ENABLE_X64=1`) at application startup, before any array is created, and in the test configuration: JAX defaults to 32-bit, and with x64 off it narrows float64, complex128, and int64 to 32 bits. Only an explicit `dtype` request warns; `jnp.asarray`, `jit` arguments, and default constructors narrow silently, and large integers wrap. Reusable libraries **MUST NOT** change global JAX configuration at import; their numerical entry points **MUST** check `jax.config.jax_enable_x64` and raise if it is off. **MAY** use the `jax.enable_x64()` context manager where a global setting is not possible. [JX-09]
- **MUST** choose solvers, tolerances, adjoints, and iteration limits from the problem, and distinguish differentiating the solver from differentiating the mathematical solution. [JX-10]
- **MUST** inspect each batch member's solver status (in Diffrax, `sol.result == diffrax.RESULTS.successful`, or `event_occurred` for a solve meant to stop at an event, with `throw=False`; `throw=True` raises if any `vmap`ped member fails) and handle failures under NI-04. A failed member can return finite, plausible-looking values, so unchecked results **MUST NOT** flow into training, fitting, or statistics. [JX-11]
- **MUST** ensure both branches of `jnp.where` and `lax.select` produce valid values and derivatives: both branches are evaluated, and a NaN or infinite derivative in the unselected branch still yields NaN gradients. A floor such as `jnp.maximum(x, 1e-30)` is not a fix: the gradient of `x**-2` is still NaN in float32. Guard the unsafe input with an inner `where`, reformulate safely, or use a verified custom rule. `lax.cond` did not propagate such NaNs in the probed cases, but under `vmap` it executes both branches. [JX-12]
- **MUST** verify every `custom_jvp`/`custom_vjp` against analytical derivatives, an independent implementation, or well-conditioned finite differences (for example `jax.test_util.check_grads`). **SHOULD** use `jax_debug_nans`, `jax_debug_infs`, or `checkify` to locate nonfinite values. [JX-13]
- **MUST** benchmark warm compiled code with `jax.block_until_ready`, repeated, reporting the median and separating compile time and host-device transfers. **MUST** report device, dtype, shapes, memory, and accuracy, and validate sharding only on real hardware. [JX-14]
- **SHOULD** follow the repository's pyproject and lockfile policy (uv if adopted), keep JAX, jaxlib, and accelerator plugins compatible, and document shape conventions (jaxtyping if already used). [JX-15]
- **SHOULD** run `uv run pytest` (or `python -m pytest`) and, if configured, `uv run ruff check .` and `uv run ruff format --check .`, covering eager and compiled paths, gradients, batching, precision, and failure cases. **MUST NOT** claim GPU results from a CPU-only run. [JX-16]
- **MUST** keep arrays 64-bit when creating and converting them: pass `dtype` explicitly or start from 64-bit data (SC-13). An authorized float32 matrix product **MUST** set `precision='highest'`, because recent GPUs default to TF32. A Python scalar is weakly typed, so a float32 array times `2.0` stays float32 under x64, and `jnp.asarray` keeps a float32 array's dtype: **MUST** convert 32-bit inputs with an explicit matching 64-bit dtype (`jnp.float64`, `jnp.complex128`, `jnp.int64`). **MUST** verify that the target device executes float64 and complex128, and **MUST NOT** downcast to run on one that does not: use another device, or stop and report. [JX-17]

## Cross-language Julia / JAX rules

- **MUST NOT** translate implementation patterns mechanically between languages: efficient mutating Julia kernels do not carry over to JAX, and JAX's structured control flow is usually unnecessary in Julia. [MX-01]
- **MUST** run both implementations in 64-bit (SC-13) and assert it: JAX with x64 enabled and result dtypes checked, Julia with `Float64` and `ComplexF64` state and parameters. Julia usually defaults to Float64 and JAX to float32, so an unconfigured JAX run compares 32-bit output with 64-bit output and reports the precision gap as disagreement. [MX-02]
- **MUST** drive both implementations from one shared source of equations, parameters, initial conditions, units, and test cases (for example a shared TOML or JSON fixture), not two hand-copied sets. [MX-03]
- **MUST** compare the quantities that matter for the problem (for example trajectories, event times, objectives, gradients, or invariants), sampled at common physical times rather than solver step indices, under tightened tolerances so that discretization error is separated from genuine disagreement. [MX-04]
- **MUST** report cross-language agreement as implementation and numerical evidence only: both versions can share the same mathematical error. [MX-05]
- **SHOULD** compare runtime only at matched accuracy and precision, under NI-07. [MX-06]
- **MUST** compare stochastic implementations statistically; the two languages' random number streams differ, so identical draws are not expected. [MX-07]
