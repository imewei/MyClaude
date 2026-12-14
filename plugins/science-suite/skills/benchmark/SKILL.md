---
name: benchmark
description: Profile JAX/Julia/HPC code — wall time, memory, GPU utilization, JIT compilation overhead — and suggest optimizations.
argument-hint: "[--target path/to/script] [--backend jax|julia|cuda] [--profile memory|time|both]"
allowed-tools: ["Read", "Bash", "Glob"]
---

# /benchmark — Scientific Code Benchmarking

Routes to `jax-pro` for JAX-on-GPU profiling, `julia-pro` / `julia-ml-hpc` for Julia or CUDA.jl profiling, and
`python-pro` for raw CUDA/C/Fortran/HPC binaries driven through Python extensions, based on `--backend`.

**Arguments:** $ARGUMENTS

## Usage

```bash
/benchmark --target src/train.py --backend jax --profile both
/benchmark --target scripts/simulate.jl --backend julia --profile time
/benchmark --target src/md_kernel.cu --backend cuda --profile memory
```

## What This Does

1. Reads `--target` file and identifies hot paths
2. Runs profiling appropriate for `--backend`
3. Reports wall time, peak memory, and (for JAX) JIT compile overhead vs runtime
4. Suggests targeted optimizations (vmap, pmap, type stability, allocation reduction)

## Backend Routing

| `--backend` | Routes To | Tool |
|---|---|---|
| `jax` | jax-pro | `jax.profiler`, `jax.make_jaxpr`, nvtx |
| `julia` | julia-pro (julia-ml-hpc for CUDA.jl) | `@btime`, `@profile`, `Cthulhu.jl` |
| `cuda` | python-pro | `nvprof`, `Nsight Compute` |

## Reference

Omitting `--profile` uses `time`. Profiling detail lives in slash-only sub-skills, which the Skill tool will not load.
Read the one matching `--backend`: `${CLAUDE_PLUGIN_ROOT}/skills/jax-optimization-pro/SKILL.md` (`jax`),
`${CLAUDE_PLUGIN_ROOT}/skills/profiling-julia-performance/SKILL.md` (`julia`), or
`${CLAUDE_PLUGIN_ROOT}/skills/gpu-acceleration/SKILL.md` (`cuda`). Use the sub-skill as a profiling reference only; the
agent stays the one in the Backend Routing table.
