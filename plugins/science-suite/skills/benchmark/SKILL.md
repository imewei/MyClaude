---
name: benchmark
description: Profile a JAX, Julia or HPC script and report wall time, memory, GPU utilization (GPU runs) and JIT compilation overhead (JAX), then suggest optimizations. Use when asked to benchmark or profile a specific target or to find where the time or memory goes, e.g. "profile train.py" or "why is the first call slow". For parallelization strategy (MPI, OpenMP, SLURM, GPU kernels) use parallel-computing.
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
/benchmark --target build/md_kernel --backend cuda --profile memory   # built executable; build a .cu source first
```

## What This Does

1. Reads `--target` file and identifies hot paths
2. Runs profiling appropriate for `--backend`
3. Reports wall time, peak memory, (for JAX) JIT compile overhead vs runtime, and (for GPU runs) GPU utilization from a profiler that supports the detected device (on NVIDIA, `nvidia-smi dmon -s u` during the run or an Nsight Systems trace); report when utilization cannot be measured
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
