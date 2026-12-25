# Memory profiling: Julia

Tested with Julia 1.13.5. The CUDA section follows the CUDA.jl 6 documentation and source and was not run on a GPU.

Two different problems: **churn** (much allocation, high GC time, memory returns) and **retention** (memory that stays).
Churn is found with the allocation tools, retention with live bytes and heap snapshots.

## Count allocations

```julia
# allocations.jl
step_alloc(x) = sum(x .* 2 .+ 1)           # builds a temporary array
step_free(x) = sum(v -> 2v + 1, x)         # same result, no temporary

function measure(f, x)
    f(x)                                   # first call compiles; do not count it
    return @allocated f(x)
end

x = rand(Float64, 10_000)
println("temporary: ", measure(step_alloc, x), " bytes")
println("reduction: ", measure(step_free, x), " bytes")
@assert measure(step_free, x) == 0
```

Measure inside a function. At global scope, untyped globals add allocations that the real code does not have;
`@btime f($x)` from BenchmarkTools handles the same problem by interpolation. `@allocations` gives the count, and
`@time` also prints GC and compilation shares. A large count of small objects usually means type instability: check with
`@code_warntype` before preallocating anything.

## Find the line: allocation profiler

```julia
# alloc_profile.jl
using Profile

kernel(x) = sum(x .* 2 .+ 1)
function run_loop(x)
    s = 0.0
    for _ in 1:100
        s += kernel(x)
    end
    return s
end

x = rand(Float64, 10_000)
run_loop(x)                                    # compile first
Profile.Allocs.clear()
Profile.Allocs.@profile sample_rate = 1.0 run_loop(x)

sites = Dict{String,Int}()
for a in Profile.Allocs.fetch().allocs
    i = findfirst(f -> !f.from_c && occursin("alloc_profile.jl", string(f.file)), a.stacktrace)
    site = i === nothing ? "elsewhere" : "$(a.stacktrace[i].func):$(a.stacktrace[i].line)"
    sites[site] = get(sites, site, 0) + a.size
end
foreach(println, first(sort(collect(sites); by = last, rev = true), 5))
```

`sample_rate = 1.0` records everything and is slow; for millions of allocations use `0.001` and aim for a few thousand
samples. Samples are per allocation, not per byte, so rare large arrays can be missed at low rates.
`PProf.Allocs.pprof()` gives a graph view if PProf.jl is installed (use a temporary environment).

## Line-by-line: --track-allocation

```bash
julia --project=. --track-allocation=user script.jl   # writes script.jl.<pid>.mem next to each source file
```

Counts include compilation unless the script runs the code once, calls `Profile.clear_malloc_data()`, then runs it
again. The files are written when Julia exits. Delete `*.mem` afterwards.

## Retention: what stays alive

```julia
# retention.jl
using Profile

const CACHE = Vector{Vector{Float64}}()
simulate!() = push!(CACHE, rand(Float64, 1_000_000))   # leak: a global keeps every result

live() = (GC.gc(); Base.gc_live_bytes())

simulate!()
before = live()
for _ in 1:5
    simulate!()
end
println("grew by ", round((live() - before) / 1e6; digits = 1), " MB over 5 steps")

path = Profile.take_heap_snapshot("leak.heapsnapshot")
println("snapshot: ", path, " (", filesize(path) ÷ 1_000_000, " MB)")

empty!(CACHE)
println("after release: ", round((live() - before) / 1e6; digits = 1), " MB")
```

Open the snapshot in Chrome DevTools (Memory tab, Load) and sort by retained size; the retainer chain names the global
or closure that holds the object. Take two and use the Comparison view to see only what is new. Writing a snapshot needs
extra memory; near the limit pass `streaming = true` and assemble the parts later with
`Profile.HeapSnapshot.assemble_snapshot`. `redact_data = true` is the default; keep it if the file will be shared.

Usual holders: global containers and memo caches, closures capturing large arrays, views that keep a whole parent array
(`copy` the slice to release it), and finished `Task`s still referenced.

`Sys.maxrss()` is the process peak and never falls. RSS above live bytes is not by itself a leak, because freed memory
is not always returned to the OS. Under a container or SLURM limit, set `--heap-size-hint=8G` (below the limit) so the
GC collects harder instead of being killed.

## CUDA

```julia
using CUDA
CUDA.pool_status()                        # device usage, pool used and reserved (was memory_status)
CUDA.@time step!(model, batch)            # GPU allocations separate from CPU ones
bytes = CUDA.@allocated step!(model, batch)
GC.gc(true); CUDA.reclaim()               # hand cached pool memory back to the driver
```

`nvidia-smi` shows memory the pool is caching, so use `pool_status` to tell reserved from used. GPU arrays are freed
when Julia's GC finds them, and the GC sees only the small wrapper: in tight loops call `CUDA.unsafe_free!(tmp)` on
temporaries or preallocate and use in-place forms. Cap usage with `JULIA_CUDA_HARD_MEMORY_LIMIT` (for example `8GiB`),
set before loading CUDA.jl; `JULIA_CUDA_MEMORY_POOL=none` disables the pool to test whether caching explains a figure.
