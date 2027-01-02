# Evidence map

Each language-specific rule has one row. `validate_templates.py` enforces this table's structure: every JL, JX, and MX rule has exactly one row, every row names an existing rule, the values come from the lists below, documentation-based rows cite a URL, and every named probe is defined in `tests/`.

**Basis** (why the rule exists): `docs` = documented by the project concerned · `observed` = behavior reproduced by a probe but not explicitly documented · `convention` = established engineering practice · `policy` = a deliberate preference of this standard · `inference` = reasoned from other verified properties.

**Status** (what has been executed): `PASS` = all listed probes passed in the recorded environment · `PARTIAL` = some listed probes passed, the rest have not run · `FAIL` = a listed probe failed · `UNRUN` = probes exist but have not run in the recorded environment · `DOC_ONLY` = documentation only, no probe practical · `NOT_APPLICABLE` = a probe would not test anything meaningful.

**Environments.** JAX/Diffrax: `pyproject.toml` + `uv.lock` (JAX 0.12.1, jaxlib 0.12.1, Diffrax 0.7.2, Equinox 0.13.8, pytest 9.1.1, CPython 3.14.0, Linux x86-64 CPU), 30 probes run 2026-12-20 and all 33 on 2026-12-30 (CPython 3.15.3); the first 23 also passed on CPython 3.13 on 2026-12-13. The JX-17 device probe also ran on an RTX 4090 Laptop GPU in a scratch venv (JAX 0.12.1 with the CUDA 13 plugin, CPython 3.13), outside this lock. Julia: `tests/julia/Project.toml` and `Manifest.toml` (Julia 1.13.5, OrdinaryDiffEq 7.8.2, SciMLBase 3.63.0, ForwardDiff 1.5.1, BenchmarkTools 1.8.0, Linux x86-64 CPU), every CPU testset run 2026-12-21 and passed, and again on 2026-12-30 with Julia 1.13.6. CUDA is not a dependency of that project, so the GPU testsets (`gpu.jl`) did not run there; they passed on 2026-12-20 in a scratch environment with CUDA.jl 5.11.1 on an RTX 4090 Laptop GPU (CUDA runtime 13.2, driver 13.5), and the current `gpu.jl` passed on the same GPU on 2026-12-30 with CUDA.jl 6.6.0 (runtime 13.5, Julia 1.13.6). Rows with a GPU probe stay UNRUN or PARTIAL for that reason.

| Rule | Basis | Reference | Probe | Status |
|---|---|---|---|---|
| JL-01 | convention | https://docs.sciml.ai/SciMLStyle/ | — | NOT_APPLICABLE |
| JL-02 | docs | https://docs.sciml.ai/SciMLBase/stable/ | JL-03/JL-04 generic, type-stable, AD-compatible | PASS |
| JL-03 | docs | https://docs.julialang.org/en/v1/manual/performance-tips/ | JL-03/JL-04 generic, type-stable, AD-compatible; JL-03 promotion widens narrow input and keeps duals and BigFloat | PASS |
| JL-04 | docs | https://docs.sciml.ai/SciMLStyle/ | JL-03/JL-04 generic, type-stable, AD-compatible | PASS |
| JL-05 | convention | https://docs.sciml.ai/SciMLStyle/ | — | NOT_APPLICABLE |
| JL-06 | docs | https://docs.julialang.org/en/v1/manual/performance-tips/ | — | DOC_ONLY |
| JL-07 | docs | https://cuda.juliagpu.org/stable/usage/workflow/ | JL-07 host scalar indexing of GPU arrays | UNRUN |
| JL-08 | convention | https://docs.sciml.ai/DiffEqDocs/stable/solvers/ode_solve/ | — | NOT_APPLICABLE |
| JL-09 | docs | https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/ | JL-09 callback termination counts as success; JL-09 solver failure is not success | PASS |
| JL-10 | docs | https://docs.sciml.ai/SciMLSensitivity/stable/ | — | DOC_ONLY |
| JL-11 | docs | https://juliaci.github.io/BenchmarkTools.jl/stable/manual/ · https://cuda.juliagpu.org/stable/development/profiling/ | JL-11 setup runs per sample, not per evaluation; JL-11 GPU timing needs synchronization | PARTIAL |
| JL-12 | convention | https://docs.sciml.ai/SciMLStyle/ | — | NOT_APPLICABLE |
| JL-13 | convention | https://pkgdocs.julialang.org/v1/environments/ | — | NOT_APPLICABLE |
| JL-14 | policy | — | — | NOT_APPLICABLE |
| JL-15 | docs | https://cuda.juliagpu.org/stable/usage/array/ (rand and randn default `T=Float32`) · https://github.com/JuliaGPU/CUDA.jl/blob/v5.11.1/src/array.jl (`cu` docstring, `zeros` and `ones` default to Float32) | JL-15 literals and constructors stay 64-bit; JL-15 CUDA defaults and cu narrow Float64 | PARTIAL |
| JX-01 | docs | https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html | — | DOC_ONLY |
| JX-02 | policy | — | — | NOT_APPLICABLE |
| JX-03 | docs | https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html | — | DOC_ONLY |
| JX-04 | docs | https://docs.jax.dev/en/latest/201/control-flow.html | — | DOC_ONLY |
| JX-05 | docs | https://docs.jax.dev/en/latest/201/control-flow.html | test_JX05_while_loop_is_forward_only; test_JX05_fori_loop_static_bounds_is_reverse_differentiable; test_JX05_fori_loop_traced_bounds_is_forward_only | PASS |
| JX-06 | docs | https://docs.jax.dev/en/latest/_autosummary/jax.numpy.ndarray.at.html | test_JX06_default_out_of_bounds_is_silent; test_JX06_explicit_modes_do_not_raise_and_clip_corrupts; test_JX06_checkify_index_checks_catch_it; test_JX06_padding_with_the_axis_length_is_dropped_but_minus_one_is_not | PASS |
| JX-07 | docs | https://docs.jax.dev/en/latest/_autosummary/jax.lax.map.html | test_JX07_lax_map_batch_size | PASS |
| JX-08 | docs | https://docs.jax.dev/en/latest/random-numbers.html | test_JX08_key_reuse_reproduces_and_split_keys_differ | PASS |
| JX-09 | docs | https://docs.jax.dev/en/latest/101/default_dtypes.html · https://docs.jax.dev/en/latest/type_promotion.html | test_JX09_default_precision_is_float32_and_float64_request_is_truncated; test_JX09_scoped_x64_context_manager; test_JX09_x64_off_truncates_complex_and_int_requests; test_JX09_x64_off_narrows_silently_without_an_explicit_dtype; test_JX09_x64_on_gives_64_bit_defaults_by_env_var_and_by_config; test_JX09_x64_flag_is_readable_so_a_library_can_refuse_to_run_without_it; test_JX09_scoped_result_loses_64_bit_outside_and_in_a_new_thread | PASS |
| JX-10 | convention | https://docs.kidger.site/diffrax/api/adjoints/ | — | NOT_APPLICABLE |
| JX-11 | docs | https://docs.kidger.site/diffrax/api/diffeqsolve/ | test_JX11_throw_true_fails_the_whole_vmapped_batch; test_JX11_failed_member_can_look_plausible_unless_status_is_checked; test_JX11_intended_event_stop_has_its_own_status | PASS |
| JX-12 | observed | https://docs.jax.dev/en/latest/_autosummary/jax.lax.cond.html | test_JX12_where_and_select_unselected_branch_poisons_gradient; test_JX12_epsilon_floor_still_gives_a_nan_gradient; test_JX12_lax_cond_gradient_is_finite_scalar_and_vmapped; test_JX12_vmapped_cond_evaluates_both_branches | PASS |
| JX-13 | docs | https://docs.jax.dev/en/latest/_autosummary/jax.test_util.check_grads.html | test_JX13_check_grads_accepts_correct_custom_rules; test_JX13_check_grads_rejects_a_wrong_custom_vjp | PASS |
| JX-14 | docs | https://docs.jax.dev/en/latest/benchmarking.html · https://docs.jax.dev/en/latest/aot.html | test_JX14_compilation_is_separable_and_pytrees_block | PASS |
| JX-15 | policy | — | — | NOT_APPLICABLE |
| JX-16 | policy | — | — | NOT_APPLICABLE |
| JX-17 | docs | https://docs.jax.dev/en/latest/101/default_dtypes.html · https://docs.jax.dev/en/latest/type_promotion.html · https://docs.jax.dev/en/latest/jax.lax.html#jax.lax.Precision (TF32 default on GPU; not probed) | test_JX17_python_scalars_are_weakly_typed; test_JX17_32_bit_operand_survives_x64_scalar_arithmetic; test_JX17_default_device_executes_float64_complex128_and_int64 | PARTIAL |
| MX-01 | convention | — | — | NOT_APPLICABLE |
| MX-02 | docs | https://docs.jax.dev/en/latest/101/default_dtypes.html | test_JX09_default_precision_is_float32_and_float64_request_is_truncated; MX-02 Julia defaults to Float64; test_JX09_x64_on_gives_64_bit_defaults_by_env_var_and_by_config | PASS |
| MX-03 | convention | — | test_MX03_shared_fixture_analytic_end_state; MX-03 shared fixture: analytic end state | PASS |
| MX-04 | convention | — | — | NOT_APPLICABLE |
| MX-05 | inference | — | — | NOT_APPLICABLE |
| MX-06 | convention | — | — | NOT_APPLICABLE |
| MX-07 | inference | — | — | NOT_APPLICABLE |
| NI-04 | observed | https://docs.kidger.site/diffrax/api/diffeqsolve/ | test_NI04_unchecked_aggregate_silently_includes_the_failure | PASS |
| SC-13 | observed | — | test_SC13_library_bookkeeping_and_boolean_mean_are_32_bit_under_x64 | PASS |
| SC-14 | observed | — | test_JX17_32_bit_operand_survives_x64_scalar_arithmetic | PASS |
| SC-15 | observed | — | test_SC15_int64_arithmetic_wraps_silently; SC-15 Int64 arithmetic wraps silently | PASS |
| SC-16 | observed | — | test_SC16_text_needs_17_digits_and_binary_formats_keep_the_dtype; SC-16 text needs 17 digits | PASS |

Agent loading, permissions, Jev, and Herdr: see `tests/agent-loading/README.md`. Status: not yet run.
