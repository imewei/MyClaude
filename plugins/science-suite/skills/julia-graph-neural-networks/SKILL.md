---
name: julia-graph-neural-networks
disable-model-invocation: true
description: Build graph neural networks in Julia with GraphNeuralNetworks.jl and Lux.jl. Covers GCN, GAT, GraphSAGE, message passing neural networks, node/edge/graph-level tasks, heterogeneous graphs, temporal graphs (TemporalGNNs), and mini-batch training on large graphs. Use when working with graph-structured data in Julia.
---

# Julia Graph Neural Networks

> **Precision.** A model of a scientific quantity (PINN, neural ODE, surrogate of a simulation or force field) runs in float64, complex128 and int64. Reduced precision (float32, float16, bfloat16, TF32, int8) is for general ML engineering, and for a scientific model only when the user has explicitly authorized it for a named component, with a float64 reference comparison and a disclosed error.

## Mode Flag

- `--mode quick`: routing table + agent delegation only
- `--mode standard` (default): task types, architecture overview, framework comparison
- `--mode deep`: canonical Lux training loop, custom message passing, molecular GNN example — see `references/lux-training-and-message-passing.md`

## Expert Agent

For graph neural network architecture and training in Julia, delegate to:

- **`julia-ml-hpc`**: Julia ML/HPC specialist for GraphNeuralNetworks.jl ecosystem (GNNGraphs / GNNlib / GNNLux), message passing, and GPU-portable graph training.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-ml-hpc.md`

## Graph Construction

Create graphs with `GNNGraph`:

```julia
using GraphNeuralNetworks

# From edge list
src = [1, 1, 2, 3, 3, 4]
dst = [2, 3, 4, 4, 5, 5]
g = GNNGraph(src, dst)

# From adjacency matrix
A = [0 1 1 0; 1 0 0 1; 1 0 0 1; 0 1 1 0]
g = GNNGraph(A)

# From Graphs.jl
using Graphs
lg = barabasi_albert(100, 3)
g = GNNGraph(lg)

# Add node and edge features
g = GNNGraph(src, dst;
    ndata=(; x=randn(Float64, 16, 5)),    # 16-dim features, 5 nodes
    edata=(; w=randn(Float64, 1, 6)))      # 1-dim edge weights, 6 edges
```

## Built-in GNN Layers

| Layer | Description | Key Parameters |
|-------|-------------|----------------|
| `GCNConv` | Graph Convolutional Network | `in => out` |
| `GATConv` | Graph Attention Network | `in => out`, `heads` |
| `SAGEConv` | GraphSAGE (sampling + aggregation) | `in => out`, `aggr` |
| `GINConv` | Graph Isomorphism Network | `nn` (MLP) |
| `EdgeConv` | Dynamic Edge Convolution | `nn` (MLP) |
| `GatedGraphConv` | Gated Graph Neural Network | `out`, `num_layers` |

## Threading state through a `GNNChain`

`GNNChain` (GNNLux development version checked) reads `st.layers` but returns per-layer state without that wrapper, so feeding its returned state back fails on the second call. Call chains through this helper; it becomes a no-op if the wrapper is returned upstream. It is for a top-level `GNNChain` only, not single layers or chains nested in a chain.

```julia
# A GNNChain cannot have a layer named `layers`, so the check is unambiguous
function apply_chain(model, g, x, ps, st)
    y, s = model(g, x, ps, st)
    return y, (haskey(s, :layers) ? s : (; layers = s))
end
```

## GCN Example

```julia
using GNNLux, Lux, Random   # GNNLux (explicit parameters), not the Flux-backed GraphNeuralNetworks

# Build GCN model with GNNChain
model = GNNChain(
    GCNConv(16 => 64, relu),
    GCNConv(64 => 32, relu),
    Dense(32, 7)               # Output layer for 7 classes
)

rng = Random.default_rng()
ps, st = f64(Lux.setup(rng, model))    # Lux initializes in Float32; widen

# Forward pass
g = GNNGraph(src, dst; ndata=(; x=randn(Float64, 16, num_nodes)))
y, st = apply_chain(model, g, g.x, ps, st)   # y: (7, num_nodes)
```

## GAT with Multi-Head Attention

```julia
model = GNNChain(
    GATConv(16 => 8, heads=4, concat=true),   # Output: 32 (8 * 4 heads)
    GATConv(32 => 8, heads=1, concat=false),   # Output: 8 (single head)
    Dense(8, 7)
)
```

## GNNLux.jl Explicit-Parameter Integration

For explicit-parameter style consistent with Lux.jl:

```julia
using GNNLux

model = GNNChain(
    GCNConv(16 => 64, relu),
    Dropout(0.5),
    GCNConv(64 => 7)
)

ps, st = f64(Lux.setup(rng, model))
y, st = apply_chain(model, g, g.x, ps, st)
```

## Task Types

### Node Classification

```julia
using Zygote, Optimisers

const ce_loss = CrossEntropyLoss(; logits=Val(true))    # exported by Lux

# g.ndata.y is a Float64 one-hot (classes, nodes) matrix
function train_node_classification(model, g, ps, st, opt_state, train_mask)
    (loss, st_new), back = Zygote.pullback(ps) do p
        y_hat, s = apply_chain(model, g, g.x, p, st)
        ce_loss(y_hat[:, train_mask], g.ndata.y[:, train_mask]), s
    end
    grads = back((one(loss), nothing))[1]
    opt_state, ps = Optimisers.update(opt_state, ps, grads)
    return ps, st_new, opt_state, loss
end
```

### Link Prediction

```julia
function link_score(model, g, ps, st, src, dst)
    h, _ = apply_chain(model, g, g.x, ps, Lux.testmode(st))
    # Dot product between node embeddings
    scores = sum(h[:, src] .* h[:, dst]; dims=1)
    return sigmoid.(scores)      # NNlib.sigmoid, re-exported by Lux
end
```

### Graph Classification with GlobalPool

```julia
using GNNLux, Lux, Statistics   # Statistics: mean

model = GNNChain(
    GCNConv(16 => 64, relu),
    GCNConv(64 => 32, relu),
    GlobalPool(mean),             # Aggregate node features to graph-level
    Dense(32, 2)                  # Binary graph classification
)
ps, st = f64(Lux.setup(rng, model))
```

## Mini-Batching

Batch multiple graphs for efficient training. The canonical batching function is `MLUtils.batch` (`GraphNeuralNetworks` re-exports it, but the namespace makes the dependency explicit and works on heterogeneous graph lists too):

```julia
using MLUtils

graphs = [rand_graph(n, 2n; ndata=(; x=randn(Float64, 16, n))) for n in [10, 20, 15]]
batched_g = MLUtils.batch(graphs)

# Forward pass on batch (nodes are concatenated, edges re-indexed)
y, st = apply_chain(model, batched_g, batched_g.x, ps, st)   # y: (2, 3), one column per graph

# Unbatch results
individual_graphs = unbatch(batched_g)
```

> **--mode deep required** for the full training loop, custom message passing, and molecular GNN example — see `references/lux-training-and-message-passing.md`.

## Training and Custom Message Passing

Train with `Lux.Training.TrainState` + `single_train_step!` (threads `(ps, st)` through optimiser updates automatically; remember to flip `Lux.testmode`/`Lux.trainmode` around validation when the chain has `Dropout` or normalisation layers). Implement custom aggregation with `GNNlib.propagate(message_fn, g, aggr; xj=x, e=edge_features)`. A full molecular-property-prediction example (atom embedding → message passing → `GlobalPool` readout) is in the reference file.

## Package layering: GNNGraphs, GNNlib, GNNLux

The Julia GNN ecosystem splits cleanly into three layers — pick the layer that matches your need:

| Package | Layer | Use when |
|---------|-------|----------|
| `GNNGraphs` | Data structure | Building, batching, querying graphs. Provides `GNNGraph`, heterogeneous graphs (`GNNHeteroGraph`), temporal graphs (`TemporalSnapshotsGNNGraph`). No NN code. |
| `GNNlib` | Low-level kernels | Writing custom message-passing layers. Provides `propagate`, aggregation primitives, sparse-matrix message kernels. Framework-agnostic. |
| `GNNLux` | Lux-native layer collection | High-level GCN/GAT/SAGE/GIN/GatedGraph layers exposing Lux's explicit `(ps, st)` interface. Composable inside `GNNChain`. |

Most application code lives in `GNNLux` + `GNNGraphs`. Drop into `GNNlib` only when an existing layer doesn't fit and you need custom message semantics.

> **DEV-override note**: this skill targets `GNNLux`/`GNNGraphs`/`GNNlib` **development checkouts of the GraphNeuralNetworks.jl monorepo `master`** (commit `493a3f8`), not released versions. API details in this skill may drift from the last tagged release -- verify against the installed checkout rather than published package docs if something doesn't match. See [Julia environments](../julia-language/references/julia-environments.md).

## Benchmark datasets

Use `MLDatasets` for canonical graph benchmarks (Cora, CiteSeer, PubMed, OGB-arXiv, ZINC, QM9). Combine with `OneHotArrays` for label encoding:

```julia
using MLDatasets, OneHotArrays, Statistics

data = Cora()
g = mldataset2gnngraph(data)               # MLDatasets.Graph -> GNNGraph; features/targets/masks land in g.ndata
classes = data.metadata["classes"]         # 7 classes for Cora
y_onehot = onehotbatch(g.ndata.targets, classes)

# After model forward pass (inputs: g.ndata.features; select nodes with g.ndata.train_mask / val_mask / test_mask):
preds = onecold(y_hat, classes)
mask = g.ndata.test_mask   # or val_mask: score only the chosen split
accuracy = mean(preds[mask] .== g.ndata.targets[mask])
```

`MLDatasets` returns its own `MLDatasets.Graph`, not a `GNNGraph`; convert it explicitly (as above) and read features, labels, and split masks from `g.ndata`.

## GPU backend portability

GNN training is GPU-portable through `CUDA.jl` (NVIDIA) and `KernelAbstractions.jl` (vendor-neutral). Move both the graph and parameters to the device:

```julia
using CUDA, cuDNN, Lux   # without cuDNN, gpu_device() warns and returns the CPU

dev = gpu_device(Float64; force = true)   # error instead of CPU; the default precision is Float32 on CUDA
g_gpu  = g |> dev
ps_gpu = ps |> dev
st_gpu = st |> dev
```

`GNNLux` layers dispatch through `KernelAbstractions.jl` for the message-passing kernels, so the same code runs on CUDA, ROCm, or oneAPI backends. CPU is the fallback when no GPU is available — useful for development and CI without changing the model code.

## Extension sketches

These compose `julia-graph-neural-networks` with neighboring skills for advanced workflows. Each is a pointer, not a recipe.

- **Bayesian GNN** — wrap a `GNNLux` model in a `Turing.@model`, sample posterior over node embeddings or weights. For multimodal posteriors (expected with deep GNNs), use Pigeons. See `consensus-mcmc-pigeons`.
- **Graph Neural ODE** — replace stacked GNN layers with a continuous-depth `ODEProblem` whose RHS is a single GNN layer; integrate with `OrdinaryDiffEq` and train through `SciMLSensitivity` adjoints. Useful for irregular time-step temporal graphs.
- **Equivariant primitives** — `EquivariantTensors.jl` provides E(3)-equivariant tensor operations for molecular GNNs. For SchNet, DimeNet, or SE(3)-Transformer architectures (no native Julia implementation), bridge to `torch_geometric` + `e3nn` (PyTorch) via `PythonCall`. The **JAX-native counterpart** is `e3nn-jax` (Mario Geiger): `IrrepsArray`, `tensor_product`, `spherical_harmonics`, `gate`, Wigner-D / Clebsch-Gordan — fully `jit` / `vmap` / `grad` compatible. `e3nn-jax` is currently the only maintained JAX-native equivariant NN primitives library and the right target when the surrounding pipeline is already JAX. MACE / NequIP / Allegro remain PyTorch-first in both ecosystems.
- **Plain message-passing GNNs in JAX** — `jraph` (DeepMind's original JAX GNN library) has been archived. The community successor is the unofficial `JraphX` (Flax NNX). For production plain GCN/GAT/SAGE work, `GNNLux` + `GNNGraphs` on the Julia side is arguably better-maintained today than any JAX option; reserve the JAX stack for equivariant / MLIP work where `e3nn-jax` shines.

## Composition with neighboring skills

- **Julia neural networks** — Lux fundamentals: `setup`, `(ps, st)` plumbing, training loops. See `julia-neural-networks`.
- **Julia AD backends** — Zygote (default), Enzyme (faster on large GNNs). See `julia-ad-backends`.
- **Julia GPU kernels** — custom CUDA / KernelAbstractions kernels for unsupported message-passing patterns. See `julia-gpu-kernels`.
- **Bayesian UDE workflow** — pattern for Bayesian neural-physics models, transferable to Bayesian GNNs. See `bayesian-ude-workflow`.

## Additional Resources

### Reference Files

- **`references/lux-training-and-message-passing.md`** - Full `Lux.Training.TrainState` training loop, custom `propagate` message passing, end-to-end molecular property prediction example

## Checklist

- [ ] Picked the layer (`GNNGraphs` data, `GNNLux` high-level, `GNNlib` custom kernels) that matches the task
- [ ] Used `GNNGraph` for graph construction with node/edge features
- [ ] Started with `GCNConv` before trying more complex layers
- [ ] Used `GNNChain` for sequential GNN architectures and `GlobalPool` for graph-level tasks
- [ ] Used `batch`/`unbatch` for mini-batch training
- [ ] Loaded benchmark datasets via `MLDatasets`; encoded labels with `OneHotArrays`
- [ ] Added dropout and skip connections for deeper GNNs
- [ ] Profiled with `@benchmark` to identify message-passing bottlenecks
- [ ] Verified GPU code path on a small graph before scaling up
