---
name: julia-ml-pipelines
disable-model-invocation: true
description: Build ML pipelines in Julia with MLJ.jl for model selection, tuning, and evaluation, plus DrWatson.jl for experiment management and reproducibility. Covers learning networks, composable pipelines, hyperparameter tuning (Grid/Random/Latin), cross-validation, and scientific project organization. Use when building end-to-end ML workflows in Julia.
---

# Julia ML Pipelines

## Expert Agent

For end-to-end ML workflows and experiment management in Julia, delegate to:

- **`julia-ml-hpc`**: Julia ML/HPC specialist for pipeline design and optimization.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-ml-hpc.md`
  - *Capabilities*: MLJ pipelines, hyperparameter tuning, experiment tracking.

## MLJ Model Interface

```julia
using MLJ

# Search available models
models(matching(X, y))                    # Models compatible with data
models(m -> m.is_supervised && m.prediction_type == :probabilistic)

# Load and instantiate
RandomForestClassifier = @load RandomForestClassifier pkg=DecisionTree
rf = RandomForestClassifier(n_trees=100, max_depth=10)

# Machine (model + data binding)
mach = machine(rf, X, y)
fit!(mach; verbosity=0)
y_pred = predict(mach, X_test)
y_class = predict_mode(mach, X_test)   # Hard classification
```

## Composable Pipelines

### Simple Pipeline with `|>`

```julia
using MLJ

RandomForestClassifier = @load RandomForestClassifier pkg=DecisionTree
PCA = @load PCA pkg=MultivariateStats

# Standardize -> PCA -> Classifier
pipe = Standardizer() |> PCA(maxoutdim=10) |> RandomForestClassifier(n_trees=200)

mach = machine(pipe, X, y)
fit!(mach)
y_pred = predict(mach, X_test)
```

### Learning Networks

Current MLJ (0.24) no longer defines `@from_network`. Export a network by giving a composite type a `prefit` method:

```julia
using MLJ
import MLJ.MLJBase

mutable struct PCAForest <: ProbabilisticNetworkComposite
    pca
    classifier
end

function MLJBase.prefit(composite::PCAForest, verbosity, X, y)
    Xs, ys = source(X), source(y)
    X_stand = transform(machine(Standardizer(), Xs), Xs)
    X_pca = transform(machine(:pca, X_stand), X_stand)      # a Symbol names the field, so it stays tunable
    y_hat = predict(machine(:classifier, X_pca, ys), X_pca)
    return (; predict = y_hat)
end

model = PCAForest(PCA(maxoutdim=15), RandomForestClassifier())
mach = machine(model, X, y)
```

## Hyperparameter Tuning

```julia
using MLJ

model = RandomForestClassifier()

# Define search space
r_trees = range(model, :n_trees; lower=50, upper=500)
r_depth = range(model, :max_depth; lower=3, upper=20)

# The three strategies below are alternatives: keep one `tuned_model` before fitting.
# Grid search
tuned_model = TunedModel(
    model = model,
    tuning = Grid(resolution=10),
    range = [r_trees, r_depth],
    measure = LogLoss(),
    resampling = CV(nfolds=5)
)

# Alternative: random search (more efficient for large spaces)
tuned_model = TunedModel(
    model = model,
    tuning = RandomSearch(rng=42),
    range = [r_trees, r_depth],
    n = 50,                          # Number of random samples
    measure = LogLoss()
)

# Alternative: Latin hypercube (space-filling, best coverage)
tuned_model = TunedModel(
    model = model,
    tuning = LatinHypercube(),
    range = [r_trees, r_depth],
    n = 30,
    measure = LogLoss()
)

mach = machine(tuned_model, X, y)
fit!(mach)
report(mach).best_model              # Best hyperparameters
```

## Evaluation

```julia
using MLJ

# Single evaluation with cross-validation
result = evaluate!(
    mach,
    resampling = CV(nfolds=5, shuffle=true, rng=42),
    measures = [LogLoss(), Accuracy(), AreaUnderCurve()],
    verbosity = 0
)

# Stratified CV (preserves class balance)
result = evaluate!(
    mach,
    resampling = StratifiedCV(nfolds=10),
    measures = [LogLoss(), Accuracy()]
)

# Access results
result.measurement          # Mean scores
result.per_fold             # Per-fold scores
```

## Model Comparison

```julia
using MLJ

# @load returns the model type; instantiate it below
XGBoostClassifier = @load XGBoostClassifier pkg=XGBoost
LogisticClassifier = @load LogisticClassifier pkg=MLJLinearModels

models = [
    ("RF", RandomForestClassifier(n_trees=200)),
    ("XGB", XGBoostClassifier()),
    ("LR", LogisticClassifier())
]

results = Dict()
for (name, model) in models
    mach = machine(model, X, y)
    result = evaluate!(mach,
        resampling = StratifiedCV(nfolds=5, rng=42),
        measures = [LogLoss(), Accuracy()],
        verbosity = 0
    )
    results[name] = (
        logloss = result.measurement[1],
        accuracy = result.measurement[2]
    )
end
```

## DrWatson Project Structure

```julia
using DrWatson

# Initialize project (fresh destination; `force = true` would delete an existing
# directory at this path, so add it only if the user explicitly asks to overwrite)
initialize_project("MyMLExperiment";
    authors = "Name"
)

# Project structure created:
# MyMLExperiment/
# ├── _research/       # Exploratory scripts
# ├── data/            # Data files
# │   ├── exp_raw/
# │   ├── exp_pro/     # Processed data
# │   └── sims/        # Simulation outputs
# ├── notebooks/
# ├── papers/
# ├── plots/
# ├── scripts/
# ├── src/             # Source code
# ├── Project.toml
# └── Manifest.toml

# Activate project
@quickactivate "MyMLExperiment"
```

## Experiment Management

```julia
using DrWatson

# Define parameter sweep
all_params = dict_list(Dict(
    "n_trees" => [100, 200, 500],
    "max_depth" => [5, 10, 20],
    "learning_rate" => [0.01, 0.1]
))
# Returns 18 parameter combinations

# Run and save experiments
for params in all_params
    result = run_experiment(params)

    # Save with auto-generated filename from params
    @tagsave(
        datadir("sims", savename(params, "jld2")),
        merge(params, result)   # Combines params + results
    )
end

# Load or produce (caching)
# Use another folder than the loop above: the file names are equal, and an existing file is returned as is
data, file = produce_or_load(params, datadir("cache")) do params
    result = expensive_computation(params)
    return Dict("result" => result, "params" => params)
end
```

## DataFrames Integration

```julia
using DrWatson, DataFrames, CSV

# Collect all results into a DataFrame
df = collect_results(datadir("sims"))

# Filter and analyze
best = sort(df, :accuracy; rev=true)[1, :]

# Save processed results
CSV.write(datadir("exp_pro", "summary.csv"), df)
```

## Reproducibility Checklist

- [ ] Use `DrWatson.initialize_project` for standardized project structure
- [ ] Pin all dependencies with `Manifest.toml` (committed to version control)
- [ ] Set explicit RNG seeds in `evaluate!` and `TunedModel` calls
- [ ] Use `@tagsave` to record git commit hash with every result
- [ ] Use `produce_or_load` to cache expensive computations
- [ ] Define search ranges explicitly (not hardcoded values)
- [ ] Use `StratifiedCV` for classification to preserve class balance
- [ ] Log all hyperparameter configurations and evaluation metrics
