---
name: parallel-computing
description: Implement high-performance parallel computing across CPUs and GPUs using Python (CUDA/CuPy) and Julia (CUDA.jl/Distributed.jl). Design parallel strategies with MPI (distributed memory), OpenMP (shared memory), hybrid MPI+OpenMP, SLURM scheduling, Dask/Dagger.jl workflows, and load balancing. Master multi-threading, distributed systems, and kernel optimization. Use when the user needs to speed up scientific code, submit HPC cluster jobs, write CUDA kernels, parallelize loops, or scale computations across multiple nodes, even if they just say "this is too slow" or "how do I use the GPU." To measure where the time goes first use benchmark; for JIT or vmap speedups use jax-computing; for Julia type-stability or allocation fixes use julia-language.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Parallel Computing Suite

Comprehensive guide for scaling scientific computations across multiple cores, machines, and GPUs.

## Expert Agent

For high-performance computing, GPU optimization, and distributed systems, delegate to the expert agent:

- **`jax-pro`** (for Python/JAX):
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/jax-pro.md`
  - *Capabilities*: Multi-device parallelism (`pmap`), sharding, and TPU optimization.
- **`julia-pro`** (for Julia):
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`
  - *Capabilities*: Native GPU arrays (`CUDA.jl`), distributed computing (`Distributed.jl`), and multi-threading.
- **`simulation-expert`**: For HPC scaling, MPI/OpenMP strategies, and job scheduling.
- **`julia-ml-hpc`** (for Julia ML/HPC):
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-ml-hpc.md`
  - *Capabilities*: Julia GPU kernels (CUDA.jl/KernelAbstractions.jl), MPI.jl, SLURM.
  - *Julia skills*: See `julia-hpc-distributed` and `julia-gpu-kernels`.

## Core Skills

### [Ecosystem Selection](../ecosystem-selection/SKILL.md)
Selection criteria for parallel computing frameworks (Python vs Julia).

### [GPU Acceleration](../gpu-acceleration/SKILL.md)
Native GPU computing using CUDA, CuPy, and CUDA.jl.

### [Numerical Methods Implementation](../numerical-methods-implementation/SKILL.md)
High-performance solvers for ODEs, PDEs, and linear systems.

## Routing Decision Tree

```
What is the primary parallel computing concern?
|
+-- Choosing the right framework or language (Python vs Julia)?
|   --> science-suite:ecosystem-selection
|
+-- Julia multi-node (Distributed.jl / MPI.jl)?
|   --> science-suite:julia-hpc-distributed
|
+-- Julia custom GPU kernels (CUDA.jl / KernelAbstractions.jl)?
|   --> science-suite:julia-gpu-kernels
|
+-- GPU acceleration with CUDA, CuPy, or CUDA.jl?
|   --> science-suite:gpu-acceleration
|
+-- High-performance ODE / PDE / linear-system solvers?
|   --> science-suite:numerical-methods-implementation
|
+-- MPI / OpenMP / hybrid / SLURM / Dask / load balancing?
|   --> stay in this skill (sections below)
|
+-- None of the above / concern is ambiguous or spans multiple areas?
    --> Delegate to jax-pro (Python/JAX), julia-pro (Julia), or
        simulation-expert (HPC/MPI) for open-ended triage, or clarify
        the primary concern and re-enter the routing decision tree.
```

## 1. Parallelism Types

| Type | Best For |
|------|----------|
| Data | Same operation, different data |
| Task | Independent operations |
| Pipeline | Sequential stages on different data |

## 2. GPU Acceleration (Cross-Platform)

### Framework Selection

| Framework | Language | Primary Use Case |
|-----------|----------|------------------|
| **CuPy** | Python | NumPy-like GPU arrays & linear algebra |
| **CUDA.jl** | Julia | Native GPU arrays with high-level syntax |
| **Numba CUDA**| Python | Custom kernels for specialized logic |
| **DiffEqGPU** | Julia | Parallelized ODE/PDE solving on GPUs |

### Implementation Examples

#### Python (CuPy & Numba)
```python
import cupy as cp
from numba import cuda

# High-level array operations
x_gpu = cp.random.random((10000, 10000))
y_gpu = cp.matmul(x_gpu, x_gpu.T)

# Custom CUDA Kernel
@cuda.jit
def add_kernel(x, y, out):
    idx = cuda.grid(1)
    if idx < out.size:
        out[idx] = x[idx] + y[idx]
```

#### Julia (CUDA.jl)
```julia
using CUDA, DiffEqGPU, OrdinaryDiffEq

# Native GPU arrays (without the type, CUDA.rand gives Float32)
x_gpu = CUDA.rand(Float64, 10000, 10000)
y_gpu = x_gpu * x_gpu'

# Parallel ODE Solving. prob_gpu is your EnsembleProblem, with Float64 u0, p and tspan
sol_gpu = solve(prob_gpu, Tsit5(), EnsembleGPUArray(CUDA.CUDABackend()), trajectories=10000)
```

## 3. MPI (Distributed Memory)

```python
from mpi4py import MPI
comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
lo, hi = rank * N // size, (rank + 1) * N // size  # covers every index once, even if N % size != 0
local_result = np.sum(np.arange(lo, hi, dtype=np.float64) ** 2)
total = comm.reduce(local_result, op=MPI.SUM, root=0)
```

**Patterns**: `send/recv`, `broadcast`, `scatter`, `gather`, `reduce`, `allreduce`, `isend/irecv`

## 4. OpenMP (Shared Memory)

```c
#include <omp.h>
double sum = 0.0;
#pragma omp parallel for reduction(+:sum)
for (int i = 0; i < 1000000; i++) sum += (double)i * i;  // widen first: int i * i overflows

#pragma omp parallel
{
    #pragma omp single
    {
        #pragma omp task
        { /* Task 1 */ }
        #pragma omp taskwait
    }
}
```

**Clauses**: `private/shared`, `reduction`, `schedule(dynamic)`, `num_threads`

## 5. Hybrid MPI+OpenMP

```c
MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
#pragma omp parallel for
for (int i = 0; i < 1000; i++) { /* Computation */ }
MPI_Finalize();
```

## 6. Multi-Threading & Distributed Computing

### Shared Memory (Multi-Threading)
- **Python**: Use `concurrent.futures`, `multiprocessing`, or Numba's `@njit(parallel=True)`.
- **Julia**: Use `Threads.@threads` or `EnsembleThreads()` in SciML. Ensure `JULIA_NUM_THREADS` is set.

### Distributed Memory (Multi-Machine)
- **Python**: Use `Dask`, `Ray`, or `mpi4py`.
- **Julia**: Use `Distributed.jl`. Add processes via `addprocs(n)` and use `@everywhere` for loading dependencies.

## 7. SLURM Job Scheduling

```bash
#!/bin/bash
#SBATCH --nodes=4 --ntasks-per-node=32 --cpus-per-task=1
#SBATCH --time=24:00:00 --mem=64GB
module load gcc openmpi
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
srun python simulation.py
```

**Array jobs**:
```bash
#SBATCH --array=1-100
PARAM=$(awk "NR==$SLURM_ARRAY_TASK_ID" parameters.txt)
```

## 8. Load Balancing

```python
# Master-worker pattern
assert size > 1, "master-worker needs at least one worker rank (mpiexec -n 2 or more)"
status = MPI.Status()
if rank == 0:  # Master distributes tasks, collects every result, then stops each worker
    task_idx, outstanding, results = 0, 0, []
    for worker in range(1, size):
        if task_idx < len(tasks):
            comm.send(tasks[task_idx], dest=worker); task_idx += 1; outstanding += 1
        else:
            comm.send(None, dest=worker)  # no work for this worker: stop it
    while outstanding:
        results.append(comm.recv(source=MPI.ANY_SOURCE, status=status))
        if isinstance(results[-1], Exception): print(results[-1], flush=True); comm.Abort(1)  # worker failed
        worker = status.Get_source()
        if task_idx < len(tasks):
            comm.send(tasks[task_idx], dest=worker); task_idx += 1
        else:
            comm.send(None, dest=worker); outstanding -= 1  # stop sentinel: tasks must never be None (a None task would stop its worker unanswered; use a separate stop tag to allow None tasks)
else:  # Worker processes tasks
    while True:
        task = comm.recv(source=0)
        if task is None: break
        try: comm.send(process_task(task), dest=0)
        except Exception as exc: comm.send(RuntimeError(repr(exc)), dest=0)  # picklable error reply (the raw exception may not pickle)
```

## 9. Dask (Python Distributed)

```python
from dask.distributed import Client
client = Client(n_workers=4)
x = da.random.random((100000, 100000), chunks=(10000, 10000))
result = ((x + x.T) / 2).sum().compute()
```

## Parallelization Best Practices

| Strategy | Goal | Technique |
|----------|------|-----------|
| **Domain Decomposition** | Scale memory | Split spatial grid (Ghost cells) |
| **Task Parallelism** | Scale throughput | Dynamic load balancing (Work stealing) |
| **Hybrid** | Maximize hardware | MPI (Inter-node) + OpenMP (Intra-node) |
| **Vectorization** | CPU utilization | SIMD instructions (AVX-512) |

## Scaling Laws

- **Strong**: Fixed problem, increase processors. Goal: Speedup = T₁/Tₙ
- **Weak**: Problem scales with processors. Goal: Constant runtime
- **Amdahl's Law**: Speedup = 1 / (s + (1-s)/n), s = serial fraction

## Checklist

- [ ] **Memory Management**: Minimize host-to-device transfers. Use pinned memory for faster I/O.
- [ ] **Coalescing**: Ensure threads access contiguous memory locations.
- [ ] **Occupancy**: Optimize threads/block (typically 128-512) to maximize hardware utilization.
- [ ] **Streams**: Use asynchronous streams to overlap computation with data transfers.

## Profiling Tools

- **NSight Systems**: `nsys profile --stats=true python/julia script.py`
- **NSight Compute**: `ncu --set full ...` for detailed kernel analysis.
- **Julia Profiler**: Use `Profile` and `PProf.jl` for CPU/Memory profiling.
