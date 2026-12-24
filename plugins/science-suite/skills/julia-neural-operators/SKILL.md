---
name: julia-neural-operators
description: Train neural operators in Julia with NeuralOperators.jl and Lux.jl, covering the Fourier neural operator (FNO) and DeepONet, array layouts, Float64 setup, training loops, and evaluation on unseen functions and a held-out resolution. Use when learning a map between functions, such as a PDE solution operator or a surrogate across grids, in Julia.
disable-model-invocation: true
---

# Julia Neural Operators

## Expert Agent

- **`pinn-engineer`**: Physics-informed and operator-learning specialist.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/pinn-engineer.md`
  - *Capabilities*: FNO and DeepONet design, training, validation against reference solutions.

For physics-informed losses on a single PDE instance, see [Neural PDE](../neural-pde/SKILL.md).

## Setup

Add NeuralOperators, Lux, Optimisers, Zygote and `FFTW` to your project, and load `FFTW`: NeuralOperators calls the generic AbstractFFTs interface, and without a backend an FNO fails with a `StackOverflowError`.

| | FNO | DeepONet |
|--|-----|----------|
| Input | `(grid..., channels, batch)` | tuple `(u, y)`: `u` is `(sensors, batch)`, `y` is `(coords, points)` |
| Output | `(grid..., channels, batch)` | `(points, batch)` |
| Free at inference | grid resolution | query points `y` |
| Fixed by training | retained modes, domain length | sensor locations of `u` |
| Grid | uniform (FFT) | any |

## Float64

`Lux.setup` creates `Float32` and `ComplexF32` parameters; the spectral layers built by `FourierNeuralOperator` are hard-coded to `ComplexF32` at initialization. `f64` widens both. `Float64` data with unwidened parameters still returns `Float64` output, so checking the output type alone does not catch it.

```julia
using NeuralOperators, Lux, FFTW, Random

model = FourierNeuralOperator((8,), 1, 1, 16; positional_embedding = :none)
ps, st = f64(Lux.setup(Xoshiro(0), model))

leaf_types = unique(eltype.(Lux.Functors.fleaves(ps)))
@assert issetequal(leaf_types, [Float64, ComplexF64])

x = randn(Xoshiro(1), 64, 1, 3)
y, _ = model(x, ps, st)
@assert size(y) == (64, 1, 3) && eltype(y) == Float64
```

## FNO: train on one grid, test on others

The operator here is the periodic heat equation: `u(x, 0) -> u(x, T)`, exact in Fourier space. Training uses 64 points; the test uses unseen functions at 64 and 256 points.

```julia
using NeuralOperators, Lux, Optimisers, Zygote, FFTW, Random, Statistics, LinearAlgebra

# same seed -> same functions on any grid
function heat_data(rng, n, samples; K = 5, νT = 0.002)
    x = (0:n-1) ./ n
    u, v = zeros(n, 1, samples), zeros(n, 1, samples)
    for s in 1:samples, k in 1:K
        a, b = randn(rng) / k, randn(rng) / k
        mode = a .* sin.(2π * k .* x) .+ b .* cos.(2π * k .* x)
        u[:, 1, s] .+= mode
        v[:, 1, s] .+= exp(-νT * (2π * k)^2) .* mode
    end
    return u, v
end
rel_l2(ŷ, y) = mean(norm.(eachslice(ŷ .- y; dims = 3)) ./ norm.(eachslice(y; dims = 3)))

function train(model, ps, st, u, v; rng, epochs = 20, batch = 32, lr = 5e-3)
    ts = Training.TrainState(model, ps, st, Adam(lr))
    for epoch in 1:epochs
        epoch == 3epochs ÷ 4 && Optimisers.adjust!(ts, lr / 10)
        for i in Iterators.partition(randperm(rng, size(u, 3)), batch)
            _, _, _, ts = Training.single_train_step!(AutoZygote(), MSELoss(),
                                                      (u[:, :, i], v[:, :, i]), ts)
        end
    end
    return ts.parameters, Lux.testmode(ts.states)
end

model = FourierNeuralOperator((8,), 1, 1, 32; positional_embedding = :none)
ps, st = f64(Lux.setup(Xoshiro(0), model))
u, v = heat_data(Xoshiro(1), 64, 512)
ps, st = train(model, ps, st, u, v; rng = Xoshiro(2))
@assert issetequal(unique(eltype.(Lux.Functors.fleaves(ps))), [Float64, ComplexF64])

errors = map((64, 256)) do n
    ut, vt = heat_data(Xoshiro(3), n, 100)          # unseen functions
    ŷ, _ = model(ut, ps, st)
    @assert eltype(ŷ) == Float64
    rel_l2(ŷ, vt)
end
@assert all(<(0.03), errors)                        # about 0.011 at both
@assert isapprox(errors[1], errors[2]; rtol = 0.05)
```

### FNO pitfalls

- `modes` are counted per dimension. In 1D, `(8,)` keeps wavenumbers 0 to 7 and needs a grid with `n ÷ 2 + 1 >= 8`; a coarser one throws `BoundsError`.
- The default `positional_embedding = :grid` adds one channel per spatial dimension, so `in_channels` must include them (`2` for one field in 1D).
- That grid is `range(0, 1; length = n)`, endpoints included. On periodic data the coordinates then depend on `n`, which adds a resolution-dependent error. Use `:none`, or append your own coordinate channels.
- In 2D, the spectral branch keeps only non-negative wavenumbers along the second axis: a mode like `(1, -1)` passes only through the pointwise paths. `shift = true` is no fix: a `SpectralConv` with it also zeroed `(1, 1)`.
- Resolution transfer holds for band-limited functions on the same domain. It does not extrapolate to new domain lengths or finer physics.

## DeepONet

The operator is the antiderivative `u -> ∫0^y u`. `u` is sampled at 64 fixed sensors; the test queries 333 points never used in training. The trunk gets periodic features because this target is periodic.

```julia
using NeuralOperators, Lux, Optimisers, Zygote, Random, Statistics, LinearAlgebra

function antiderivative_data(rng, sensors, y, samples; K = 3)
    x = (0:sensors-1) ./ sensors
    u, g = zeros(sensors, samples), zeros(length(y), samples)
    for s in 1:samples, k in 1:K
        a, b, w = randn(rng) / k, randn(rng) / k, 2π * k
        u[:, s] .+= a .* sin.(w .* x) .+ b .* cos.(w .* x)
        g[:, s] .+= (a .* (1 .- cos.(w .* y)) .+ b .* sin.(w .* y)) ./ w
    end
    return u, g
end
features(y) = vcat(sin.(2π .* y'), cos.(2π .* y'))

function train(model, ps, st, u, trunk, g; rng, epochs = 100, batch = 50, lr = 3e-3)
    ts = Training.TrainState(model, ps, st, Adam(lr))
    for epoch in 1:epochs
        epoch == 3epochs ÷ 4 && Optimisers.adjust!(ts, lr / 10)
        for i in Iterators.partition(randperm(rng, size(u, 2)), batch)
            _, _, _, ts = Training.single_train_step!(AutoZygote(), MSELoss(),
                                                      ((u[:, i], trunk), g[:, i]), ts)
        end
    end
    return ts.parameters, Lux.testmode(ts.states)
end

# the last widths of branch and trunk must match; their last layers are linear
model = DeepONet(; branch = (64, 64, 64, 32), trunk = (2, 64, 64, 32),
                 trunk_activation = tanh)
ps, st = f64(Lux.setup(Xoshiro(0), model))
y = range(0.0, 1.0; length = 50)
u, g = antiderivative_data(Xoshiro(1), 64, y, 1000)
ps, st = train(model, ps, st, u, features(y), g; rng = Xoshiro(2))
@assert unique(eltype.(Lux.Functors.fleaves(ps))) == [Float64]

ynew = range(0.0, 1.0; length = 333)
ut, gt = antiderivative_data(Xoshiro(3), 64, ynew, 100)
ĝ, _ = model((ut, features(ynew)), ps, st)
err = mean(norm.(eachcol(ĝ .- gt)) ./ norm.(eachcol(gt)))

@assert size(ĝ) == (333, 100) && eltype(ĝ) == Float64
@assert err < 0.08                      # about 0.03
```

A branch activation is only needed for a nonlinear operator. Input functions sampled at other sensor locations must be interpolated onto the training sensors first.

## GPU

Plain `gpu_device()` and `cu` narrow to `Float32` on CUDA. Pass the element type.

Not run (no GPU was available):

```julia
using Lux, CUDA, cuDNN, FFTW
dev = gpu_device(Float64; force = true)
ps, st, x = dev((ps, st, x))        # model, ps, st, x from the CPU setup above
```

Check `eltype` of the parameters and of one output on the device before training.

## Evaluation checklist

- [ ] Parameters are `Float64` / `ComplexF64` (check the parameters, not just the output)
- [ ] Test set uses functions never seen in training, with its own seed
- [ ] Relative L2 error reported per sample, at the training resolution and a held-out one
- [ ] Reference data is converged (or exact) at every test resolution
- [ ] Errors compared across a few seeds and against a simple baseline
- [ ] Sharp fronts and long time rollouts tested separately; a smooth-data error does not cover them

Tested on CPU with NeuralOperators 0.6.5, Lux 1.31.4, Optimisers 0.4.7, Zygote 0.7.12 and FFTW 1.10.0 on Julia 1.13.5 (environment resolved for 1.12).
