# Julia Sidebar — Turing UQ-SINDy

Reference for **bayesian-sindy-workflow**. The Julia equivalent of Stage 3 is an explicit-regression horseshoe model in `Turing.@model` (`dXdt` conditioned on `Theta * Xi`, one state equation at a time). `DataDrivenDiffEq.jl`'s `ImplicitOptimizer` is for implicit SINDy and is not used here. Minimal sketch (illustrative, not run):

```julia
using Turing, LinearAlgebra, Random
Random.seed!(0)   # explicit seed for reproducibility

@model function bayesian_sindy_turing(Theta, dXdt)
    n_feat = size(Theta, 2)
    tau ~ truncated(Cauchy(0, 0.1); lower=0)
    lam ~ filldist(truncated(Cauchy(0, 1); lower=0), n_feat)
    Xi  ~ MvNormal(zeros(n_feat), Diagonal((tau .* lam) .^ 2))   # covariance matrix; the std-dev-vector form is deprecated in recent Distributions.jl [verify version]
    sigma ~ truncated(Cauchy(0, 1); lower=0)
    dXdt ~ MvNormal(Theta * Xi, sigma^2 * I)
end

chain = sample(bayesian_sindy_turing(Theta, dXdt), NUTS(0.9), 2000)
```

`truncated(d; lower=0)` is the Distributions.jl keyword form; the positional `truncated(d, 0, Inf)` also works. Related skills: `turing-model-design` (Turing workflow), `consensus-mcmc-pigeons` (multimodal posteriors, possible with highly correlated library terms), `bayesian-ude-workflow` (combined Bayesian UDE + Bayesian SINDy, neural corrections interpreted back into symbolic terms).
