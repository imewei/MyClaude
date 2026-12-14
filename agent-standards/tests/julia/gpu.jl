# Included by runtests.jl only after `using CUDA` succeeded and CUDA.functional() is true.
@testset "JL-07 host scalar indexing of GPU arrays" begin
    CUDA.allowscalar(false)                      # explicit, not reliant on session defaults
    a = CUDA.zeros(Float32, 3)
    err = try
        a[1]
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("calar", sprint(showerror, err))   # the scalar-indexing error, not another GPU failure
    @test CUDA.@allowscalar(a[1]) == 0.0f0            # explicit, narrow opt-in
end

@testset "JL-11 GPU timing needs synchronization" begin
    a = CUDA.rand(Float32, 1_000_000)
    t = @elapsed CUDA.@sync sin.(a)
    @test t > 0
end
