# Included by runtests.jl only after `using CUDA` succeeded and CUDA.functional() is true.
@testset "JL-07 host scalar indexing of GPU arrays" begin
    CUDA.allowscalar(false)                      # explicit, not reliant on session defaults
    a = CUDA.zeros(Float64, 3)
    err = try
        a[1]
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("calar", sprint(showerror, err))   # the scalar-indexing error, not another GPU failure
    @test CUDA.@allowscalar(a[1]) == 0.0              # explicit, narrow opt-in
end

@testset "JL-15 CUDA defaults and cu narrow Float64" begin
    @test eltype(CUDA.zeros(2)) == Float32 && eltype(CUDA.ones(2)) == Float32   # no eltype given: Float32
    @test eltype(CUDA.rand(2)) == Float32
    @test eltype(cu(rand(2))) == Float32 && eltype(cu(rand(ComplexF64, 2))) == ComplexF32
    @test eltype(CuArray(rand(2))) == Float64 && eltype(CUDA.zeros(Float64, 2)) == Float64
end

@testset "JL-11 GPU timing needs synchronization" begin
    a = CUDA.rand(Float64, 50_000_000)
    work(x) = sin.(x) .+ cos.(x)
    CUDA.@sync work(a)                               # compile before timing
    unsynced = minimum(1:5) do _
        t = @elapsed work(a)                         # returns once the kernel is queued
        CUDA.synchronize()                           # drain, so the next sample starts idle
        t
    end
    synced = minimum(@elapsed(CUDA.@sync work(a)) for _ in 1:5)
    @test unsynced < synced                          # without the sync, the GPU work is left out of the figure
end
