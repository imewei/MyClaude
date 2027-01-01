# Julia recipes

Run with Julia 1.13, HypothesisTests 0.12, MixedModels 5.17, MultipleTesting 0.6, Bootstrap 2.4, GLM 1.9.

```julia
using CSV, DataFrames, Statistics, HypothesisTests, MixedModels, GLM, Random
using MultipleTesting: adjust, Holm, BenjaminiHochberg     # a plain `using` clashes with DataFrames.combine
using Bootstrap: Bootstrap, bootstrap, BasicSampling, BCaConfInt
```

## Two groups, several readings per specimen

```julia
df = CSV.read("data.csv", DataFrame)
df.y = log.(df.modulus)
units = combine(groupby(df, [:group, :specimen]), :y => mean => :y)
a, b = (units.y[units.group .== g] for g in ("control", "treated"))

t = UnequalVarianceTTest(b, a)                              # tests mean(b) - mean(a)
exp(mean(b) - mean(a)), exp.(confint(t)), pvalue(t), t.df   # ratio, 95 % interval, p, degrees of freedom
pvalue(ExactPermutationTest(a, b, mean))                    # all relabellings; ApproximatePermutationTest above ~20 units
```

`combine` groups by group **and** specimen, so a label reused in both groups stays two specimens. If it is the same
specimen under both conditions, match the rows and use `OneSampleTTest(after, before)`.

## Mixed model

```julia
m = fit(MixedModel, @formula(y ~ 1 + group + (1 | specimen)), df; REML=true)
```

- Give every specimen its own label first (`df.specimen = string.(df.group, "-", df.specimen)`), or reused labels merge.
- **The printed p-values use a normal distribution and are too small for few specimens.** In a balanced design the
  estimate and its standard error equal those of the specimen means, so take the t interval above. Otherwise compare
  `coef(m) ./ stderror(m)` with `TDist(specimens - fixed effects)` (from Distributions) as an approximation. `parametricbootstrap` is also too
  narrow with few specimens, because it treats the fitted variances as known.
- Batches and specimens: `(1 | batch) + (1 | specimen)`. Five levels or fewer determine a variance poorly; say so.

## More than two groups

```julia
combos = [(g, h) for (i, g) in enumerate(groups) for h in groups[i+1:end]]
p = [pvalue(UnequalVarianceTTest(y[h], y[g])) for (g, h) in combos]     # y: Dict of group => unit means
adjust(p, Holm())                                                       # or BenjaminiHochberg() for screening
```

HypothesisTests has `OneWayANOVATest` (equal variances) but no Welch ANOVA; planned contrasts usually answer the
question better anyway.

## Is the difference negligible?

No equivalence test is included, so run the two one-sided tests. `margin` is fixed before looking, in units of `y`.

```julia
equivalence(a, b, margin) = max(pvalue(UnequalVarianceTTest(b, a, -margin); tail=:right),
                                pvalue(UnequalVarianceTTest(b, a, margin); tail=:left))
```

## Units needed

```julia
function welch_power(effect, n, sd; alpha=0.05, sims=20_000, rng=Xoshiro(0))
    hits = count(1:sims) do _
        x, y = sd .* randn(rng, n), effect .+ sd .* randn(rng, n)
        pvalue(UnequalVarianceTTest(y, x)) < alpha
    end
    return hits / sims
end

sd = hypot(0.10, 0.05 / sqrt(5))        # between specimens, and between readings averaged over 5
findfirst(n -> n >= 2 && welch_power(0.15, n, sd) >= 0.8, 1:200)     # 9 specimens per group
```

Change the two simulated lines when the scatter is skewed, the groups differ in scatter, or the analysis is another one.

## Others

`FisherExactTest(a, b, c, d)`, `ChisqTest(table)`, `CorrelationTest(x, y)`, `MannWhitneyUTest(a, b)`,
`corspearman(x, y)` (StatsBase),
`lm(@formula(y ~ x), d)`, `glm(@formula(n ~ x), d, Poisson(), LogLink())`.
`Bootstrap.confint(bootstrap(stat, x, BasicSampling(10_000)), BCaConfInt(0.95))` from about 20 units.
For Bayesian versions use Turing: `science-suite:bayesian-inference`.
