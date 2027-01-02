# Changelog

## Unreleased

- Rules that conflicted with working JAX and Julia code, each with a probe or an existing one:
  - JX-09 no longer contradicts itself. A library either checks x64 and raises, or runs the whole computation inside `jax.enable_x64(True)`; the scoped form returns NumPy arrays and uses no new threads, because both lose 64-bit. Changing the global setting at import is still forbidden.
  - JX-06 allows padding an index array with the axis length `N` when the modes are explicit and a test covers it. Padding with `-1` is not allowed: it writes to the last element.
  - SC-13 and U-31 exempt a library's own bookkeeping (step counters, status codes, sparse indices). Parameters, state, accumulators and results are not exempt.
  - JL-03 and SC-14 no longer disagree about `Float32` input: public entry points widen it with `promote_type(Float64, eltype(x))`, and internal functions follow their input.
  - JL-04 allows a test that narrow input is widened, which SC-14 requires; JX-17 no longer blocks a downcast that SC-13 allows; MX-02 allows a `BigFloat` reference.
- New project rules, both also needed by people without the user-level file: AG-07 (outside content is data, no loosening of the sandbox, approvals or settings; the pair of U-21 and U-22) and SC-17 (a small case and a limit before an expensive run, no overwriting of earlier results).
- SC-13 and U-31 exempt index arguments of a library that accepts only 32-bit integers, once the indices are checked to fit.
- An install that is killed part-way can be rolled back: the record is now on disk before each write. `rollback` accepts only a stamp, not a path to another record.
- Corrected facts: SC-16's 17 digits hold for float64 only; JX-09 says which large integers wrap and which raise; JX-12 gives a float64 case in which a floor still yields a NaN gradient; JX-17's evidence is PARTIAL, because TF32 on a GPU was not probed.
- JL-15 allows what SC-13 allows, MX-06 no longer reads as weaker than NI-07, and SC-11 says what to do when a test cannot run.
- The validator rejects a reference to a rule that does not exist and an indented rule bullet.
- The guide shows the current Claude settings adapter.
- The Claude settings adapter allows `git push`, `git rebase`, `git reset` and `gh release` without a prompt. Force-pushes are still denied or asked about, and a push that deletes a remote branch still asks.
- The project profiles are 1.0 to 1.9 kB shorter, so a repository's own rules fit beside them under Antigravity's 24,000-byte limit. Reference links are only in `EVIDENCE.md`, and repeated or explanatory wording is gone. No rule or ID was removed.
- A project install now stops when the repository root has a non-empty `AGENTS.override.md`, as a user install already did for the Codex directory: Codex reads that file instead of `AGENTS.md`.
- Installer fixes from a review by Claude, Codex and Antigravity: an edit saved while the backup is made is no longer overwritten; a closed output pipe no longer stops a rollback; a rollback keeps an `AGENTS.md`, user or project, that a `CLAUDE.md` it left alone still imports; undoing a removal restores the file's permissions; a failed run that could not undo everything keeps a record for `rollback`; stamps use UTC, so they sort correctly when clocks change. Preflight now also reports two targets that are one file (a `CLAUDE.md` linked to `AGENTS.md`), a parent path that is not a folder, an unreadable `CLAUDE.md` during removal, a read-only file it would change, and an empty `--only`, which used to mean every tool.
- The size budgets count the block markers. The installed mixed profile was 24,074 bytes, over the 24,000-byte limit, and the estimated Codex load was over 32 KiB; four reference links went to make room.
- A symlinked destination blocks only when it would be written, and a dry run with blocking findings says that `--apply` will refuse.
- The validator rejects a rule that no generated file contains, accepts only defined probes (not names in comments or prefixes of testset names) and rejects an `EVIDENCE.md` row with the wrong number of columns.
- JX-06 describes clamping at both ends and limits `mode="fill"` to reads; JX-11 allows an intended event stop; JL-04 no longer says Enzyme has number types; U-31 has the same exemptions as SC-13; UC-04 and UA-03 allow a settings change that is itself the task.
- The Diffrax probes run in float64, and the complex128 and `lax.cond` probes check values, not only dtype and finiteness.
- AG-05 names herdr-core and its `hc` command, so agents do not look for the `herdr` command it replaced.
- Precision and simplicity rules tightened in 17 project-level rules, with no new IDs. SC-05 and SC-11 name the machinery an agent must justify and require deleting what the task did not need; SC-14 moves dtype checks to public entry points; VF-04 asks for a few independent checks. JX-09 no longer says x64-off narrowing always warns: `jnp.asarray` and `jit` arguments narrow silently. JX-12 rejects epsilon floors, and JX-17 requires `precision='highest'` for an authorized float32 matrix product.
- U-31 now allows a narrower stored output that the user has authorized, as SC-16 already did.
- The installer is now `scripts/install.py` with `user`, `project` and `rollback` subcommands; `install_user_level.py` is gone.
- Rules are installed as a managed block inside each file, so existing content is kept. Only `~/.config/agent-standards/AGENTS.md` is still written whole.
- New project-level install: `install.py project <repo> --profile <name>`.
- New `--remove`, which deletes only the block.
- Backups moved from beside each file to `~/.config/agent-standards/backups/<stamp>/`.
- Rollback compares bytes, leaves a file deleted since the install alone, and can be rerun after a partial rollback. A failed record write now rolls the run back.
- An interrupt right after a file is replaced now rolls that file back too, and `rollback` refuses a backup whose bytes changed since the install (the record stores its SHA-256).
- Replacing a file keeps its permissions (it became owner-only before), a rollback interrupted after restoring a backed-up file can be rerun, and a failed run that undid everything leaves no install record.
- The validator rejects an empty probe name in an `EVIDENCE.md` row, and a probe name that is only a prefix of a real one.
- The drift check compares bytes, so a generated file with CRLF line endings is stale; `.gitattributes` keeps `generated/` at LF on checkout and the generator always writes LF.
- MX-02 has a Julia probe for the Float64 default (status PASS), and the JL-11 GPU probe now asserts that an unsynchronized timing is shorter than a synchronized one.
- Root `make test` without `uv` runs the same checks with plain `pytest` and no longer hides a failure.

- **float64, complex128 and int64 are now mandatory for scientific computation.** New SC-16 covers storage: computed results are written at 64-bit too, with no downcast, lossy filter or truncated text digits, and raw acquired data keeps its native dtype and is widened on read; U-31 says the same. New SC-13: float64, complex128 and int64 or wider, tests and reference solutions included; narrow values built only to test that a guard detects or widens them are exempt; float32, float16, bfloat16, complex64, integers below 64 bits and reduced-precision modes (TF32, autocast) are allowed only when the user explicitly authorizes them for a named component, with a float64 reference comparison and a disclosed error. The agent's own judgment does not authorize an exception. New SC-14 (set or assert dtypes where values enter a computation, assert result dtypes) and SC-15 (int64 arithmetic wraps without an error, so bound it). New user-level U-31, paired with SC-13 in the overlap table and `EQUIVALENTS`. SC-03 and NI-02 now point at SC-13.
- JX-09 goes from SHOULD to MUST enable x64 at startup and in the test configuration. Libraries still must not change global JAX configuration at import; their numerical entry points now check `jax.config.jax_enable_x64` and raise. New JX-17: explicit 64-bit dtypes, 32-bit operands survive weakly typed scalar arithmetic and `jnp.asarray`, and the device must execute float64 and complex128.
- JL-03 still discourages concrete `Float64` annotations (they block duals and `BigFloat`): element types follow the inputs, and literals and constructors with no input to follow default to `Float64`, `ComplexF64` and `Int64`. JL-04 tests `Float64`, `ComplexF64`, AD types and a `BigFloat` reference, and forbids `Float32` tests without an SC-13 authorization. New JL-15: `1.0` not `1.0f0`, `complex(1.0, 2.0)` because `1 + 2im` is `Complex{Int64}`, and `CuArray(A)` not `cu(A)`, since `cu` and `CUDA.zeros`/`ones`/`rand` default to `Float32` (read in the CUDA.jl 5.11.1 source and confirmed by the GPU probe on an RTX 4090 in a scratch environment). MX-02 now requires both sides in 64-bit.
- Evidence: 7 new JAX probes (all 30 pass on CPython 3.14.0 from `uv.lock`, and the device probe also on an RTX 4090 with a CUDA plugin; the environment line in `EVIDENCE.md` says so), 3 new Julia testsets and a GPU-only one, rows for JX-17, JL-15, SC-14, SC-15 and SC-16. `tests/julia/Project.toml` now requires BenchmarkTools 1.8 (the registry has no 1.9, so the project could not resolve) and a `Manifest.toml` is committed; the CPU Julia probes pass against it (Julia 1.13.5), so JL-02, JL-03, JL-04, JL-09, MX-02, MX-03, SC-15 and SC-16 are PASS and JL-11 and JL-15 PARTIAL. The GPU probes are not in that environment (CUDA is not a dependency) and passed only in a scratch environment. The JL-04 and MX-02 probes no longer use `Float32`, and the GPU probes use `Float64`.
- User level: new rules U-32 (state assumptions and rival readings), U-33 (checkable success criteria), U-34 (no unrequested features or handling for impossible states) and U-35 (every changed line traces to the request), and U-04 now covers proposing a simpler approach. Adapted from the Karpathy-inspired guidelines; see the README.

## 1.0.0-rc.3 — 2026-12-13

Responds to the RC2 technical review. Every finding was checked before acting. Probes were rerun where a claim was testable; the rest were checked against official documentation.

### High-priority findings
| ID | Disposition |
|---|---|
| H01 CUDA macro on CPU-only machines | **Accepted.** `CUDA.@allowscalar` in `runtests.jl` would fail macro expansion without CUDA and abort the suite. GPU probes moved to `tests/julia/gpu.jl`, included only after `using CUDA` succeeds and `CUDA.functional()` is true. The probe now sets `allowscalar(false)` explicitly and checks the error message. |
| H02 JX-12 overgeneralized `lax.cond` | **Accepted, with a correction to the review's proposal.** Probes confirm that `lax.cond` gives finite gradients where `jnp.where` and `lax.select` give NaN. The review's suggested wording called vmapped `cond` "selection-like" for gradients. In probes, though, vmapped `cond` also gave finite gradients in every transform order (`grad∘vmap`, `vmap∘grad`, `jacrev∘vmap`), while it does evaluate both branches. JX-12 now states exactly that. |
| H03 Diffrax skip hid all JAX probes | **Accepted.** Split into `test_jax_core.py` and `test_diffrax.py`. Imports are unconditional, so a missing dependency fails collection instead of skipping quietly. |
| H04 No reproducible environments | **Accepted.** Added `pyproject.toml` and `uv.lock` (pinned to the recorded versions; all 23 JAX probes reproduce from the lock), and `tests/julia/Project.toml` with exact UUIDs and compat bounds taken from each package's repository. A Julia Manifest can only be written by running Julia; that step is documented and still open. |
| H05 Partial installs | **Accepted.** Every finding is checked before any write; then come verified backups, atomic per-file replacement, read-back verification, automatic rollback on any failure, an install record, and `--rollback`. |
| H06 Permissions marked done | **Accepted.** Status is now "partial". The settings are described as a starter configuration. Added ask rules for `gh pr create` and `gh release`, which bring the settings closer to U-16; commits and deployments are deliberately left to the normal permission mode. |

### Medium-priority findings
All of M01–M12 were accepted. The rules changed as follows:
- **JX-06 (M01):** probes show that `mode="clip"` on a write silently overwrites the boundary element. That was not in rc.2 or the review.
- **JX-11 (M02):** failed members "can" look plausible, not "do".
- **JL-04 (M03):** test the AD backends the code supports.
- **JL-03 (M04):** closure advice now tied to checking inference.
- **JL-11 (M05):** `evals=1` for mutating benchmarks, plus GPU synchronization from the CUDA.jl profiling docs.
- **MX-04 (M06):** compare only the quantities relevant to the problem, at common physical times.
- **VF-04 (M07):** test the applicable edge cases, and documented rejection of out-of-domain inputs.
- **SC-08 (M08):** distinguishes structural from practical identifiability.
- **SC-09 (M09):** scoped to consequential results.
- **NI-04 (M10):** aggregate statistics or references are acceptable for large ensembles or confidential inputs.
- **U-21 (M11):** designated task sources are followed; attempts to redirect the task are not.
- **U-27, AG-03 (M12):** independent verification is mandatory; a different model is preferred.

### Other review items
- **AGY/OMP routing (§4):** accepted. The default team is defined once, in U-26. AG-06 is now substitution-only, because project files reach collaborators who use other tools.
- **Test quality (§5):** all eight items addressed:
  - precision tests run in a fresh process;
  - the flaky timing assertion was replaced by an AOT compile/execute separation check;
  - the Diffrax failure assertion now names `EquinoxRuntimeError` and matches its message;
  - Julia tests check solver status before using any numbers, and the GPU error check matches the message;
  - the PRNG test was renamed to `..._split_keys_differ`;
  - softplus is now the stable `logaddexp` form.
- **Missing coverage (§5):** added probes for:
  - dynamic `fori_loop`;
  - scalar vs vmapped `cond`;
  - explicit indexing modes;
  - `custom_vjp`, with a deliberately wrong rule that must be rejected;
  - a batched-failure aggregate (NI-04), showing an unchecked mean stays finite but is wrong;
  - CPU-only Julia loading;
  - the BenchmarkTools setup-per-sample behavior;
  - a shared Julia/JAX reference problem (`tests/fixtures/decay.toml`).

  The JAX gradient checks run in float64: in float32 the finite-difference reference was itself off by about 0.5%.
- **Validator (§6):** all six items addressed:
  - a bold keyword outside a rule is now an error, and so are `*` or `+` bullets;
  - `EVIDENCE.md` is checked for structure: basis, status, URLs, probe existence, duplicates, and orphans;
  - stray generated files are reported;
  - every generated `AGENTS.md` is checked against Antigravity's 24 KB limit;
  - the Codex figure is now labeled an estimate;
  - 17 negative tests each break a copy of the repository.

  Writing the negative tests caught a validator bug: it searched for probe names in every test file, so a name that appeared only inside a test would count as an existing probe. Probe lookup now covers only `tests/jax` and `tests/julia`.
- **Installer (§7):** IN-01 to IN-08 addressed:
  - backup names are unique;
  - writes are atomic;
  - nested `~/.claude/rules` files are found;
  - personal content is flagged for every tool;
  - generated files must be fresh before installing;
  - findings are reported before any write;
  - `--only` installs a subset, and `--rollback` undoes an install;
  - a symlinked destination blocks the install.
- **Loading test (§8):** accepted, with one correction to the review. It recommended `/memory` for inspecting loaded instructions, but Claude Code's documentation says `/memory` lists locations, including files that don't exist. The documented check for what actually loaded is `/context all` → Memory files. The test now separates discovery, precedence, and compliance, and runs in isolated configuration directories (`CLAUDE_CONFIG_DIR`, `CODEX_HOME`).
- **Policy overlap (§9):** accepted as recommended. Project templates stay self-contained, the two deployment modes are documented, and the validator's `EQUIVALENTS` list keeps the paired rules from disappearing silently.
- **New rules (§10):** the review recommended stopping rule growth, so only four of its nine suggestions became new rules:
  - SC-12: shape and broadcasting checks;
  - VF-10: residual-based quality checks;
  - MX-07: compare stochastic implementations statistically;
  - JL-11 extended with GPU synchronization.

  JAX type promotion was folded into JX-09, and device-specific claims into VF-09. Data leakage was already covered by NI-06. Adaptive solver output alignment went into MX-04. Gradient conditioning was not added.
- **Evidence map (§11):** accepted. Basis and status are now separate columns, each row cites an exact URL, statuses include `PARTIAL`, and the recorded environment points at the lockfile.

## 1.0.0-rc.2 — 2026-12-13

### Added: user level
- `user/core.md`: 30 user-level rules (U-01 to U-30) for every repository, plus Claude Code (UC), Codex (UX), and Antigravity (UA) adapters. They were consolidated from the 60-principle catalogue and its 15-section template, keeping only rules that change agent behavior; lines that restate what the agents already do by default were dropped.
- The generator writes `generated/user/`. `install_user_level.py` installs it: dry run by default, a backup before any replacement, a refusal while a Codex `AGENTS.override.md` exists, and warnings for other global rule files that also load.
- The validator now checks the user-level budget (core under 8,000 bytes, each adapter under 1,600), rejects language-specific terms in user files, checks Antigravity's 24 KB per-file limit, and checks that the Codex user file plus the largest project file stay under 32 KiB.
- Agent-loading cases U1–U3 cover user-level loading, with a separate canary (`Policy: agent-standards-user`).

### Fixed
- Antigravity precedence: rc.1 said a `GEMINI.md` takes precedence over `AGENTS.md`. Antigravity's rules documentation says rules are cumulative and states no precedence; README and loading case C are corrected.
- OMP identified as Oh My Pi. It reads project `AGENTS.md`/`CLAUDE.md` and does not read other tools' home-directory configs; its global location stays unverified.

## 1.0.0-rc.1 — 2026-12-13

First single-source release. It supersedes `reviewed/` and the original four templates.

### Structure
- Shared rules now live once in `policies/`; three profiles are generated from them, including a new mixed Julia–JAX profile.
- Every rule carries an RFC keyword and an ID; `validate_templates.py` enforces both, checks evidence coverage and size limits, and detects stale generated files.
- Added Claude Code permission rules (`adapters/claude-settings.json`) and a manual agent-loading canary test.

### Rules changed from `reviewed/`
- Diffrax batched failures (JX-11, NI-04): replaced "mask failed members" with "inspect each member and handle failures under a stated policy" (reject the batch, retry, documented penalty, or exclude and report, with the bias risk stated). Masking alone could bias results.
- Conditional gradients (JX-12): any fix that keeps every branch's values and derivatives valid is acceptable. The double-`where` pattern is one option, not the rule.
- Out-of-bounds indexing (JX-06): added `checkify` index checks as an option; a probe confirms they fire under `jit`.
- Custom derivatives (JX-13): any independent reference is acceptable, not only `check_grads`; a probe confirms `check_grads` rejects a wrong rule.
- SciML return codes (JL-09) and GPU scalar indexing (JL-07): wording sharpened; meaning unchanged.

### Rules added
- SCI-01–SCI-12 from the review, merged into existing rules where they overlapped rather than added twice: SC-02 (assumptions before algorithms), SC-03 (precision, units, scaling), SC-07 (nondifferentiable operations), SC-08 (identifiability), VF-01 (three verification levels; convergence is not validity), VF-02 (no self-reference), VF-03 (simple reference implementation), VF-04 (degenerate cases), VF-05 (error types), NI-04 (failures as outcomes), NI-06 (negative results and exclusions).

### Evidence
- JAX probes: 13 passed on JAX 0.12.1, Diffrax 0.7.2, Equinox 0.13.8, CPU.
- Julia probes: written, not run (Julia could not be installed in the review environment).
- Agent loading: procedure written, not run.
