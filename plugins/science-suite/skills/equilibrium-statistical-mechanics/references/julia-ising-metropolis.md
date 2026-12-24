# Julia Metropolis sweep for the 2D Ising model

Moved out of `SKILL.md` to keep it lean. Template for a research-prototype Metropolis chain with `StaticArrays.jl`
idioms and `OnlineStats.jl` accumulators; illustrative, not run in this environment (Julia is not installed here).
Seed the `Xoshiro` generator explicitly, as below.

```julia
using StaticArrays, Random, OnlineStats, Distributed

# Energy on a square-lattice Ising model
@inline function ΔE(spins, i, j, L, J=1.0)
    s = spins[i, j]
    nn = spins[mod1(i+1, L), j] + spins[mod1(i-1, L), j] +
         spins[i, mod1(j+1, L)] + spins[i, mod1(j-1, L)]
    return 2 * J * s * nn
end

function metropolis_sweep!(spins, β, rng)
    L = size(spins, 1)
    for _ in 1:L^2
        i, j = rand(rng, 1:L), rand(rng, 1:L)
        δE  = ΔE(spins, i, j, L)
        if δE ≤ 0 || rand(rng) < exp(-β * δE)
            spins[i, j] = -spins[i, j]
        end
    end
end

function run_chain(L, β, n_sweeps; thermalize=1000, seed=0)
    rng   = Xoshiro(seed)
    spins = rand(rng, (-1, 1), L, L)
    for _ in 1:thermalize
        metropolis_sweep!(spins, β, rng)
    end
    mag = Series(Mean(), Variance())        # OnlineStats accumulators
    for _ in 1:n_sweeps
        metropolis_sweep!(spins, β, rng)
        fit!(mag, sum(spins) / L^2)
    end
    return value(mag)                        # (mean, variance) of magnetization
end
```

## Python versus Julia for MC

**Why Python dominates production MC**: LAMMPS and HOOMD-blue ship optimized C++/CUDA implementations of every canonical update rule plus replica-exchange orchestration at MPI scale. Julia has no equivalent production package — for ensemble sampling on >10⁶ spins or >10⁴ atoms, the honest path is to drive Python from Julia via `PyCall.jl` / `PythonCall.jl`, or stage the MC run as a separate HOOMD-blue / LAMMPS job.

**Why Julia is idiomatic for research prototyping**: the Metropolis inner loop is ~20 lines of Julia using stdlib + `StaticArrays.jl`, runs at C-equivalent speed thanks to the type system, and integrates naturally with `OnlineStats.jl` (verified active) for streaming observable accumulation and `Distributed.jl` for embarrassingly-parallel replica ensembles.
