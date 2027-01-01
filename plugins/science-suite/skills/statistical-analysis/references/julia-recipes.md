# Julia recipes

Run with Julia 1.13, HypothesisTests 0.12, MixedModels 5.17, MultipleTesting 0.6, Bootstrap 2.4, GLM 1.9, Combinatorics 1.

```julia
using CSV, DataFrames, Statistics, HypothesisTests, MixedModels, GLM, Random
using MultipleTesting: adjust, Holm, BenjaminiHochberg     # a plain `using` clashes with DataFrames.combine
using Combinatorics: combinations
using Bootstrap: Bootstrap, bootstrap, BasicSampling, BCaConfInt
```

## Two groups, several readings per specimen

```julia
# Read everything as text, so that the labels 001 and 1 stay two specimens.
df = CSV.read("data.csv", DataFrame; types=String, stripwhitespace=true)
absent(x) = ismissing(x) || lowercase(x) in ("", "na", "n/a", "nan", "null", "none")
bad = ismissing.(df.group) .| absent.(df.specimen) .| absent.(df.modulus)   # missing labels would merge into one specimen
println("rows dropped: ", sum(bad), " ", combine(groupby(df[bad, :], :group), nrow))
df = df[.!bad, :]
df.modulus = parse.(Float64, df.modulus)
all(x -> isfinite(x) && x > 0, df.modulus) || error("logarithms need positive, finite moduli")
df.y = log.(df.modulus)
Set(df.group) == Set(["control", "treated"]) || error("unexpected groups: $(unique(df.group))")
units = combine(groupby(df, [:group, :specimen]), :y => mean => :y)
a, b = (units.y[units.group .== g] for g in ("control", "treated"))
min(length(a), length(b)) >= 2 || error("need at least two specimens per group")

t = UnequalVarianceTTest(b, a)                              # tests mean(b) - mean(a)
exp(mean(b) - mean(a)), exp.(confint(t)), pvalue(t), t.df   # ratio, 95 % interval, p, degrees of freedom

welch(x, y) = abs(mean(y) - mean(x)) / sqrt(var(x) / length(x) + var(y) / length(y))
function permutation_p(a, b)                                # all relabellings; same p as the script
    isfinite(welch(a, b)) || error("no scatter, or a value that is not finite")
    pool = vcat(a, b)
    binomial(length(pool), length(a)) <= 1_000_000 || error("too many relabellings: use the script, which samples them")
    splits = combinations(eachindex(pool), length(a))
    return mean(welch(pool[s], pool[setdiff(eachindex(pool), s)]) >= welch(a, b) * (1 - 1e-9) for s in splits)
end
permutation_p(a, b)
```

`permutation_p` is exact only, for up to about 20 units in all. Above 50 000 relabellings (10 + 10 units) the script samples
them instead, so its p then differs by the sampling error, about √(p(1−p)/100 000).

`ExactPermutationTest(a, b, mean)` shuffles the difference of means instead of Welch's t. With unequal group sizes and
unequal scatter its p can mislead.

`combine` groups by group **and** specimen, so a label reused in both groups stays two specimens. If it is the same
specimen under both conditions, match the rows and use `OneSampleTTest(after, before)`.

## Mixed model

```julia
m = fit(MixedModel, @formula(y ~ 1 + group + (1 | specimen)), df; REML=true)
```

- If a label was reused for different specimens, make the labels unique first
  (`df.specimen = string.(df.group, "-", df.specimen)`), or they merge. Keep the labels if it is the same specimen under
  both conditions.
- **The printed p-values use a normal distribution and are too small for few specimens.** In a balanced design the
  estimate and its standard error equal those of the specimen means, so take the t interval above: Welch for separate
  specimens, `OneSampleTTest` for the same specimens under both conditions. Otherwise compare
  `coef(m) ./ stderror(m)` with `TDist(specimens - fixed effects)` (from Distributions) as an approximation.
  `parametricbootstrap` is also too narrow with few specimens, because it treats the fitted variances as known.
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
function equivalence(a, b, margin)
    0 < margin < Inf || error("the margin must be positive and finite")
    return max(pvalue(UnequalVarianceTTest(b, a, -margin); tail=:right),
               pvalue(UnequalVarianceTTest(b, a, margin); tail=:left))
end
```

## Units needed

```julia
function welch_power(effect, n, sd; alpha=0.05, sims=20_000, rng=Xoshiro(0))
    n >= 2 && 0 < sd < Inf && isfinite(effect) && 0 < alpha < 1 && sims >= 1 || error("check n, sd, effect, alpha and sims")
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
`corspearman(x, y)` (StatsBase), `lm(@formula(y ~ x), d)`, `glm(@formula(n ~ x), d, Poisson(), LogLink())`.
`Bootstrap.confint(bootstrap(stat, x, BasicSampling(10_000)), BCaConfInt(0.95))` from about 20 units.
For Bayesian versions use Turing: `science-suite:bayesian-inference`.
