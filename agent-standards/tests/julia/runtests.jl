# Regression probes for the JL rules. Run from the repository root:
#   julia --project=tests/julia -e 'using Pkg; Pkg.instantiate()'
#   julia --project=tests/julia tests/julia/runtests.jl
# The committed Manifest.toml pins the reference environment (Julia 1.13.5); CUDA is not a
# dependency of it, so gpu.jl runs only where CUDA is installed in the load path.
# CPU-only machines run everything except gpu.jl, which loads only when CUDA works.
using Test, TOML, Printf, OrdinaryDiffEq, SciMLBase, ForwardDiff, BenchmarkTools

const FX = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "decay.toml"))
decay(u, p, t) = -p.rate .* u
const PROB = ODEProblem(decay, [FX["u0"]], (0.0, FX["t_end"]), (; rate = FX["rate"]))
const TIGHT = (; abstol = 1e-10, reltol = 1e-10)
energy(x::AbstractVector) = sum(abs2, x)

@testset "JL-03/JL-04 generic, type-stable, AD-compatible" begin
    @test @inferred(energy([1.0, 2.0])) isa Float64
    @test @inferred(energy([1.0 + 2.0im, 3.0])) isa Float64   # ComplexF64 in, Float64 energy out
    @test @inferred(energy(BigFloat[1, 2])) isa BigFloat      # higher-precision reference
    solc = solve(remake(PROB; u0 = ComplexF64[1]), Tsit5())
    @test SciMLBase.successful_retcode(solc)           # status first, then the numbers
    @test eltype(solc.u[end]) == ComplexF64
    function u_end(r)                                  # d/dr exp(-r t) at t_end: duals must survive
        sol = solve(remake(PROB; p = (; rate = r)), Tsit5(); TIGHT...)
        SciMLBase.successful_retcode(sol) || error("solve failed: $(sol.retcode)")
        return sol.u[end][1]
    end
    @test isapprox(ForwardDiff.derivative(u_end, FX["rate"]),
                   -FX["t_end"] * FX["analytic_u_end"]; rtol = 1e-6)
end

@testset "MX-03 shared fixture: analytic end state" begin
    sol = solve(PROB, Tsit5(); TIGHT...)
    @test SciMLBase.successful_retcode(sol)
    @test isapprox(sol.u[end][1], FX["analytic_u_end"]; rtol = 1e-8)
end

@testset "MX-02 Julia defaults to Float64" begin      # the JAX side is test_JX09_default_precision_...
    @test 1.0 isa Float64 && eltype(rand(2)) == Float64
    @test complex(1.0, 2.0) isa ComplexF64 && 1 isa Int64   # the 64-bit defaults the JAX side must match
end

@testset "JL-15 literals and constructors stay 64-bit" begin
    @test 1.0 isa Float64 && 1.0f0 isa Float32          # the `f0` suffix is what makes a Float32 literal
    @test (1 + 2im) isa Complex{Int64}                  # an integer literal gives Complex{Int64}, not ComplexF64
    @test complex(1.0, 2.0) isa ComplexF64
    @test Int === Int64                                 # on a 64-bit platform
    @test eltype(zeros(2)) == Float64 && eltype(ones(2)) == Float64 && eltype(rand(2)) == Float64
end

@testset "SC-15 Int64 arithmetic wraps silently" begin
    @test typemax(Int64) + 1 == typemin(Int64)          # no error, no warning
    @test Int64(2)^62 * 4 == 0
end

@testset "SC-16 text needs 17 digits" begin
    x = 0.1 + 0.2
    @test parse(Float64, string(x)) == x                # Julia prints the shortest round-trip form
    @test parse(Float64, @sprintf("%.17g", x)) == x
    @test parse(Float64, @sprintf("%.15g", x)) != x
    @test Float64(Float32(x)) != x                      # a Float32 write loses digits
end

@testset "JL-03 promotion widens narrow input and keeps duals and BigFloat" begin
    widened(x) = promote_type(Float64, eltype(x))
    @test widened(Float32[1]) == widened([1]) == Float64
    @test widened(ComplexF32[1]) == ComplexF64
    @test widened(big.([1.0])) == BigFloat
    entry(x) = sum(abs2, convert(AbstractVector{widened(x)}, x))
    @test ForwardDiff.gradient(entry, [1.0, 2.0]) == [2.0, 4.0]
end

@testset "JL-09 callback termination counts as success" begin
    cb = ContinuousCallback((u, t, integ) -> u[1] - FX["event_threshold"], terminate!)
    sol = solve(PROB, Tsit5(); callback = cb, TIGHT...)
    @test sol.retcode == SciMLBase.ReturnCode.Terminated
    @test SciMLBase.successful_retcode(sol)
    # Success alone does not say WHY it stopped: check the intended condition
    @test isapprox(sol.t[end], FX["analytic_event_time"]; rtol = 1e-6)
end

@testset "JL-09 solver failure is not success" begin
    sol = solve(PROB, Tsit5(); maxiters = 3)
    @test sol.retcode == SciMLBase.ReturnCode.MaxIters
    @test !SciMLBase.successful_retcode(sol)
end

# Records, per evaluation, whether the input was still unsorted when the benchmark ran.
const SAW_UNSORTED = Bool[]
record_sort!(x) = (push!(SAW_UNSORTED, !issorted(x)); sort!(x))

@testset "JL-11 setup runs per sample, not per evaluation" begin
    empty!(SAW_UNSORTED)
    run(@benchmarkable record_sort!(x) setup = (x = rand(100)) evals = 4 samples = 3)
    @test !all(SAW_UNSORTED)        # evaluations 2-4 of each sample sorted an already-sorted array
    empty!(SAW_UNSORTED)
    run(@benchmarkable record_sort!(x) setup = (x = rand(100)) evals = 1 samples = 3)
    @test all(SAW_UNSORTED)         # evals=1: every evaluation sees fresh input
end

# JL-07 lives in its own file: a CUDA macro in this file would fail macro expansion on
# machines without CUDA, taking the whole suite down instead of skipping one test.
if Base.find_package("CUDA") !== nothing
    using CUDA
    if CUDA.functional()
        include("gpu.jl")
    else
        @testset "JL-07 GPU probes" begin
            @test_skip "CUDA installed but no functional device"
        end
    end
else
    @testset "JL-07 GPU probes" begin
        @test_skip "CUDA not installed"
    end
end
