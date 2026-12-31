---
name: performance-tuning
disable-model-invocation: true
description: Profile and optimize Julia code with @code_warntype, @profview, and BenchmarkTools.jl. Use when debugging slow code, reducing allocations, or improving execution speed. Also use when hunting type instabilities, preallocating arrays, applying @inbounds/@simd, switching to StaticArrays, or interpreting flame graphs. Use proactively when the user says Julia code is slow, mentions high memory usage, or asks "why is my function allocating so much," even without mentioning profiling tools.
---

# Julia Performance Tuning

## Expert Agent

For Julia performance profiling, type stability, and allocation optimization, delegate to:

- **`julia-pro`**: Julia performance optimization, profiling, and benchmarking.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`

Profiling and optimizing Julia code for maximum performance.

---

## Profiling Tools

```julia
using BenchmarkTools, ProfileView

# Benchmark
@benchmark my_function($args)  # $: without it the global lookup is timed too

# Profile (flame graph)
@profview my_function(large_input)

# Type stability (red = bad)
@code_warntype my_function(args)

# Allocations
@time my_function(args)
```

---

## Optimization Workflow

1. **Identify**: Profile to find bottlenecks
2. **Type stability**: Check @code_warntype
3. **Reduce allocations**: Preallocate, avoid temporaries
4. **Optimize loops**: @inbounds, @simd
5. **Parallelize**: If still slow

---

## Common Fixes

| Problem | Solution |
|---------|----------|
| Red types in @code_warntype | Fix the cause (unstable control flow, abstract fields, untyped globals; see `profiling-julia-performance`); annotations alone rarely help |
| High allocations | Preallocate arrays |
| Slow loops | @inbounds, @simd |
| Small arrays | Use StaticArrays |

---

## Checklist

- [ ] Profiled with @profview
- [ ] Type stability checked
- [ ] Allocations minimized
- [ ] @inbounds used in safe loops
- [ ] Benchmarked improvements
