# Bayesian PINN with Pigeons parallel tempering

NeuralPDE's samplers return the chain, the samples and the sampler statistics, not the log-density. Write the
log-density directly with Lux and hand that to Pigeons. The example needs no NeuralPDE and runs where Pigeons, Lux,
ComponentArrays, Distributions, ForwardDiff, LogDensityProblems and MCMCChains are installed.

Start Julia with threads (`julia -t auto`): this run took about 2 minutes on 20 threads.

```julia
using Pigeons, LogDensityProblems, Lux, ComponentArrays, Distributions, ForwardDiff, MCMCChains, Random, Statistics

# Inverse problem: u' = -k u, u(0) = 1, k unknown. The data are generated here (true k = 1.5).
rng = Xoshiro(1)
t_obs = collect(range(0.0, 2.0, 15))
u_obs = exp.(-1.5 .* t_obs) .+ 0.02 .* randn(rng, length(t_obs))
t_col = collect(range(0.0, 2.0, 30))                 # collocation points for the residual

net = Chain(Dense(1 => 6, tanh), Dense(6 => 1))
ps0, st = f64(Lux.setup(rng, net))                   # Lux initializes in Float32; widen
ax = getaxes(ComponentArray(ps0))
n_weights = Lux.parameterlength(net)
dim = n_weights + 1                                  # all weights, then k

# Trial solution: satisfies u(0) = 1 exactly
u(t, w) = 1.0 .+ t .* vec(first(net(t', ComponentArray(w, ax), st)))

# Target and reference are densities over the SAME vector θ = [w; k]
function logprior(θ)
    sum(x -> logpdf(Normal(0.0, 2.0), x), @view(θ[1:n_weights])) + logpdf(Normal(1.0, 2.0), θ[end])
end

function logposterior(θ)
    w, k = θ[1:n_weights], θ[end]
    du = ForwardDiff.derivative(s -> u(t_col .+ s, w), 0.0)
    residual = du .+ k .* u(t_col, w)
    logprior(θ) + sum(r -> logpdf(Normal(0.0, 0.05), r), residual) +
        sum(logpdf.(Normal.(u(t_obs, w), 0.02), u_obs))
end

struct BPINNTarget{F}
    logπ::F
    dim::Int
end
(p::BPINNTarget)(θ) = p.logπ(θ)                      # Pigeons calls the target directly
LogDensityProblems.logdensity(p::BPINNTarget, θ) = p.logπ(θ)
LogDensityProblems.dimension(p::BPINNTarget) = p.dim
LogDensityProblems.capabilities(::Type{<:BPINNTarget}) = LogDensityProblems.LogDensityOrder{0}()
Pigeons.initialization(p::BPINNTarget, rng::AbstractRNG, ::Int) = 0.1 .* randn(rng, p.dim)

pt = pigeons(
    target        = BPINNTarget(logposterior, dim),
    reference     = BPINNTarget(logprior, dim),      # keep this leg: see below
    n_chains      = 30,
    n_rounds      = 10,
    seed          = 1,
    multithreaded = true,
    record        = [traces; round_trip; record_default()],
)

# No round trip means nothing travelled from the prior to the posterior: tempering did not help
@assert Pigeons.n_round_trips(pt) > 0 "no round trips: increase n_chains (above the barrier Λ) or n_rounds"

chains = Chains(pt)                                  # columns in θ order, then log_density
k_draws = vec(Array(chains)[:, dim])
println("k = ", mean(k_draws), " ± ", std(k_draws), " | round trips ", Pigeons.n_round_trips(pt))
```

Tested result: 16 round trips, barrier Λ ≈ 9, k = 1.478 ± 0.037. A grid posterior built from the exact solution
`exp(-k t)` gives 1.480 ± 0.028 for the same data. Seeds 2 and 3 gave 7 and 17 round trips and the same k.
Tested on Julia 1.13.5 with a development checkout of Pigeons 0.4.10.

**Relation to `BNNODE`.** The terms play the roles of `priorsNNw = (0.0, 2.0)`, `param = [Normal(1.0, 2.0)]`,
`phystd = [0.05]` and `l2std = [0.02]`. This is not NeuralPDE's density term for term.

**Reference.** `variational = GaussianReference()` on its own replaces the prior, and here it gave no round trips.
Added as a second leg beside the fixed prior, it gave 26 and 28 round trips (seeds 1 and 2) in about twice the time:

```julia
    n_chains             = 30,                       # leg with the fixed prior
    n_chains_variational = 30,                       # leg with the learned Gaussian
    variational          = GaussianReference(),
```

**Limits.** Round trips show that the chains communicate, not that every mode was visited. This network has 20
parameters; larger ones raise Λ and need more chains and rounds, which was not tested. For a PDE, write its residual
in `logposterior` the same way.
