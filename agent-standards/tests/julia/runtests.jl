# Regression probes for the JL rules. NOT YET RUN: written against the documented APIs of
# OrdinaryDiffEq 7.8, SciMLBase 3.59, ForwardDiff 1.5, and BenchmarkTools 1.9; Julia could not
# be installed in the review environment. First run, from the repository root:
#   julia --project=tests/julia -e 'using Pkg; Pkg.instantiate()'
#   julia --project=tests/julia tests/julia/runtests.jl
# then commit the Manifest.toml that instantiate writes: it pins the reference environment.
# CPU-only machines run everything except gpu.jl, which loads only when CUDA works.
using Test, TOML, OrdinaryDiffEq, SciMLBase, ForwardDiff, BenchmarkTools

const FX = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "decay.toml"))
decay(u, p, t) = -p.rate .* u
const PROB = ODEProblem(decay, [FX["u0"]], (0.0, FX["t_end"]), (; rate = FX["rate"]))
const TIGHT = (; abstol = 1e-10, reltol = 1e-10)
energy(x::AbstractVector) = sum(abs2, x)

@testset "JL-03/JL-04 generic, type-stable, AD-compatible" begin
    @test @inferred(energy(Float32[1, 2])) isa Float32
    @test @inferred(energy([1.0, 2.0])) isa Float64
    p32 = remake(PROB; u0 = Float32[1], tspan = (0.0f0, 10.0f0), p = (; rate = 0.5f0))
    sol32 = solve(p32, Tsit5())
    @test SciMLBase.successful_retcode(sol32)          # status first, then the numbers
    @test eltype(sol32.u[end]) == Float32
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
    @test eltype(Float32[1, 2] .* 2.0) == Float64      # one unmarked literal widens Float32 data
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
