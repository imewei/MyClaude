# Lux Training Loop, Custom Message Passing, and Molecular GNN — Full Reference

`--mode deep` content for **julia-graph-neural-networks**.

## Canonical Lux training loop

The cleanest GNNLux training pattern uses `Lux.Training.TrainState` plus `single_train_step!` — much shorter than rolling your own `Zygote.withgradient` and it threads `(ps, st)` through optimiser updates automatically:

`apply_chain` is the state helper defined in the skill: without it the second step fails.

```julia
using GNNLux, Lux, Optimisers, MLUtils, Zygote

train_state = Lux.Training.TrainState(model, ps, st, Adam(1e-2))
ce_loss = CrossEntropyLoss(; logits=Val(true))

function custom_loss(model, ps, st, (g, x, y))
    ŷ, st_new = apply_chain(model, g, x, ps, st)
    return ce_loss(ŷ, y), st_new, (;)            # (loss, new_state, stats)
end

for epoch in 1:200
    global train_state                           # needed when run as a script, not in the REPL
    for (g, y) in train_loader                   # g: a GNNGraph with ndata.x; y: one-hot targets
        _, loss, _, train_state = Lux.Training.single_train_step!(
            AutoZygote(), custom_loss, (g, g.ndata.x, y), train_state,
        )
    end

    # testmode returns a copy, so the training state keeps its Dropout / BatchNorm mode
    st_eval = Lux.testmode(train_state.states)
    val_acc = evaluate(model, train_state.parameters, st_eval, val_loader)   # your metric
end
```

Evaluate with `Lux.testmode(st)` whenever a `GNNChain` contains `Dropout` or normalisation layers, otherwise validation metrics carry training-mode noise.

## Custom Message Passing

Implement custom message functions with `propagate`:

```julia
using GNNLux, Lux            # relu
using GNNlib: propagate      # GraphNeuralNetworks is the Flux-backed package

function custom_conv(g::GNNGraph, x)
    # Message function: applied to each edge
    message(xi, xj, e) = xj .* e  # Weight neighbor features by edge attr

    # Aggregate messages at each node
    m = propagate(message, g, +, xj=x, e=reshape(g.edata.w, 1, :))    # (1, edges) broadcasts over features

    return relu.(m)
end
```

## Molecular Property Prediction

End-to-end example for molecular graphs:

```julia
using GNNLux, Lux, Random, Statistics

# Molecular GNN: atoms as nodes, bonds as edges
mol_model = GNNChain(
    # Atom embedding
    Embedding(118 => 64),           # 118 elements
    # Message passing
    GCNConv(64 => 128, relu),
    GCNConv(128 => 128, relu),
    GCNConv(128 => 64, relu),
    # Readout
    GlobalPool(mean),             # Graph-level representation
    Dense(64, 32, relu),
    Dense(32, 1)                  # Scalar property prediction
)

# Build molecular graph
mol_graph = GNNGraph(
    bond_src, bond_dst;
    ndata=(; z=atomic_numbers)     # Atomic numbers as node features
)    # GCNConv takes no edge features; to use bond types, switch to an edge-aware layer such as NNConv

ps, st = f64(Lux.setup(Random.default_rng(), mol_model))    # Lux initializes in Float32; widen
y_pred, st = apply_chain(mol_model, mol_graph, mol_graph.ndata.z, ps, st)
```
