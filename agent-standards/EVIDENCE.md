# Evidence map

Each language-specific rule has one row. `validate_templates.py` enforces this table's structure: every JL, JX, and MX rule has exactly one row, every row names an existing rule, the values come from the lists below, documentation-based rows cite a URL, and every named probe exists in `tests/`.

**Basis** (why the rule exists): `docs` = documented by the project concerned · `observed` = behavior reproduced by a probe but not explicitly documented · `convention` = established engineering practice · `policy` = a deliberate preference of this standard · `inference` = reasoned from other verified properties.

**Status** (what has been executed): `PASS` = all listed probes passed in the recorded environment · `PARTIAL` = some listed probes passed, the rest have not run · `FAIL` = a listed probe failed · `UNRUN` = probes exist but have never run · `DOC_ONLY` = documentation only, no probe practical · `NOT_APPLICABLE` = a probe would not test anything meaningful.

**Environments.** JAX/Diffrax: `pyproject.toml` + `uv.lock` (JAX 0.12.1, jaxlib 0.12.1, Diffrax 0.7.2, Equinox 0.13.8, pytest 9.1.1, CPython 3.13, Linux x86-64 CPU), run 2026-12-13. Julia: `tests/julia/Project.toml` (OrdinaryDiffEq 7.8, SciMLBase 3.59, ForwardDiff 1.5, BenchmarkTools 1.9); never run, no Manifest yet.

| Rule | Basis | Reference | Probe | Status |
|---|---|---|---|---|
| JL-01 | convention | https://docs.sciml.ai/SciMLStyle/ | — | NOT_APPLICABLE |
| JL-02 | docs | https://docs.sciml.ai/SciMLBase/stable/ | JL-03/JL-04 generic, type-stable, AD-compatible | UNRUN |
| JL-03 | docs | https://docs.julialang.org/en/v1/manual/performance-tips/ | JL-03/JL-04 generic, type-stable, AD-compatible | UNRUN |
| JL-04 | docs | https://docs.sciml.ai/SciMLStyle/ | JL-03/JL-04 generic, type-stable, AD-compatible | UNRUN |
| JL-05 | convention | https://docs.sciml.ai/SciMLStyle/ | — | NOT_APPLICABLE |
| JL-06 | docs | https://docs.julialang.org/en/v1/manual/performance-tips/ | — | DOC_ONLY |
| JL-07 | docs | https://cuda.juliagpu.org/stable/usage/workflow/ | JL-07 host scalar indexing of GPU arrays | UNRUN |
| JL-08 | convention | https://docs.sciml.ai/DiffEqDocs/stable/solvers/ode_solve/ | — | NOT_APPLICABLE |
| JL-09 | docs | https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/ | JL-09 callback termination counts as success; JL-09 solver failure is not success | UNRUN |
| JL-10 | docs | https://docs.sciml.ai/SciMLSensitivity/stable/ | — | DOC_ONLY |
| JL-11 | docs | https://juliaci.github.io/BenchmarkTools.jl/stable/manual/ · https://cuda.juliagpu.org/stable/development/profiling/ | JL-11 setup runs per sample, not per evaluation; JL-11 GPU timing needs synchronization | UNRUN |
| JL-12 | convention | https://docs.sciml.ai/SciMLStyle/ | — | NOT_APPLICABLE |
| JL-13 | convention | https://pkgdocs.julialang.org/v1/environments/ | — | NOT_APPLICABLE |
| JL-14 | policy | — | — | NOT_APPLICABLE |
| JX-01 | docs | https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html | — | DOC_ONLY |
| JX-02 | policy | — | — | NOT_APPLICABLE |
| JX-03 | docs | https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html | — | DOC_ONLY |
| JX-04 | docs | https://docs.jax.dev/en/latest/201/control-flow.html | — | DOC_ONLY |
| JX-05 | docs | https://docs.jax.dev/en/latest/201/control-flow.html | test_JX05_while_loop_is_forward_only; test_JX05_fori_loop_static_bounds_is_reverse_differentiable; test_JX05_fori_loop_traced_bounds_is_forward_only | PASS |
| JX-06 | docs | https://docs.jax.dev/en/latest/_autosummary/jax.numpy.ndarray.at.html | test_JX06_default_out_of_bounds_is_silent; test_JX06_explicit_modes_do_not_raise_and_clip_corrupts; test_JX06_checkify_index_checks_catch_it | PASS |
| JX-07 | docs | https://docs.jax.dev/en/latest/_autosummary/jax.lax.map.html | test_JX07_lax_map_batch_size | PASS |
| JX-08 | docs | https://docs.jax.dev/en/latest/random-numbers.html | test_JX08_key_reuse_reproduces_and_split_keys_differ | PASS |
| JX-09 | docs | https://docs.jax.dev/en/latest/101/default_dtypes.html · https://docs.jax.dev/en/latest/type_promotion.html | test_JX09_default_precision_is_float32_and_float64_request_is_truncated; test_JX09_scoped_x64_context_manager; test_JX09_python_scalars_are_weakly_typed | PASS |
| JX-10 | convention | https://docs.kidger.site/diffrax/api/adjoints/ | — | NOT_APPLICABLE |
| JX-11 | docs | https://docs.kidger.site/diffrax/api/diffeqsolve/ | test_JX11_throw_true_fails_the_whole_vmapped_batch; test_JX11_failed_member_can_look_plausible_unless_status_is_checked | PASS |
| JX-12 | observed | https://docs.jax.dev/en/latest/_autosummary/jax.lax.cond.html | test_JX12_where_and_select_unselected_branch_poisons_gradient; test_JX12_lax_cond_gradient_is_finite_scalar_and_vmapped; test_JX12_vmapped_cond_evaluates_both_branches | PASS |
| JX-13 | docs | https://docs.jax.dev/en/latest/_autosummary/jax.test_util.check_grads.html | test_JX13_check_grads_accepts_correct_custom_rules; test_JX13_check_grads_rejects_a_wrong_custom_vjp | PASS |
| JX-14 | docs | https://docs.jax.dev/en/latest/benchmarking.html · https://docs.jax.dev/en/latest/aot.html | test_JX14_compilation_is_separable_and_pytrees_block | PASS |
| JX-15 | policy | — | — | NOT_APPLICABLE |
| JX-16 | policy | — | — | NOT_APPLICABLE |
| MX-01 | convention | — | — | NOT_APPLICABLE |
| MX-02 | docs | https://docs.jax.dev/en/latest/101/default_dtypes.html | test_JX09_default_precision_is_float32_and_float64_request_is_truncated; MX-02 Julia defaults to Float64 | PARTIAL |
| MX-03 | convention | — | test_MX03_shared_fixture_analytic_end_state; MX-03 shared fixture: analytic end state | PARTIAL |
| MX-04 | convention | — | — | NOT_APPLICABLE |
| MX-05 | inference | — | — | NOT_APPLICABLE |
| MX-06 | convention | — | — | NOT_APPLICABLE |
| MX-07 | inference | — | — | NOT_APPLICABLE |
| NI-04 | observed | https://docs.kidger.site/diffrax/api/diffeqsolve/ | test_NI04_unchecked_aggregate_silently_includes_the_failure | PASS |

Agent loading, permissions, Jev, and Herdr: see `tests/agent-loading/README.md`. Status: not yet run.
