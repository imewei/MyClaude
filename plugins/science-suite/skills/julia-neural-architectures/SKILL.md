---
name: julia-neural-architectures
disable-model-invocation: true
description: Design neural network architectures in Julia using Lux.jl. Covers Transformers (multi-head attention, positional encoding), CNNs, RNNs/LSTMs/GRUs, autoencoders, and custom layer design with explicit parameterization. Use when designing or implementing neural architectures in Julia.
---

# Julia Neural Architectures

> **Precision.** A model of a scientific quantity (PINN, neural ODE, surrogate of a simulation or force field) runs in float64, complex128 and int64. Reduced precision (float32, float16, bfloat16, TF32, int8) is for general ML engineering, and for a scientific model only when the user has explicitly authorized it for a named component, with a float64 reference comparison and a disclosed error.

## Expert Agents

For architecture design and implementation in Julia, delegate to:

- **`julia-ml-hpc`**: Julia ML/HPC specialist for Lux.jl implementation.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-ml-hpc.md`
  - *Capabilities*: Layer composition, custom layers, GPU optimization.
- **`neural-network-master`**: For architecture theory and design decisions.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/neural-network-master.md`
  - *Capabilities*: Architecture selection, capacity planning, design trade-offs.

## CNN Patterns

### Basic CNN

```julia
using Lux, Random

cnn = Chain(
    Conv((3, 3), 1 => 32, relu; pad=SamePad()),
    MaxPool((2, 2)),
    Conv((3, 3), 32 => 64, relu; pad=SamePad()),
    MaxPool((2, 2)),
    FlattenLayer(),
    Dense(64 * 7 * 7, 256, relu),
    Dense(256, 10)
)
```

### Residual Block

```julia
function ResidualBlock(channels::Int)
    return Parallel(
        +,                          # Element-wise addition
        Chain(
            Conv((3, 3), channels => channels, relu; pad=SamePad()),
            Conv((3, 3), channels => channels; pad=SamePad())
        ),
        NoOpLayer()                 # Skip connection (identity)
    )
end

resnet = Chain(
    Conv((7, 7), 3 => 64, relu; stride=2, pad=3),
    MaxPool((3, 3); stride=2, pad=1),
    ResidualBlock(64),
    ResidualBlock(64),
    GlobalMeanPool(),
    FlattenLayer(),
    Dense(64, 10)
)
```

## Transformer

### Multi-Head Attention

```julia
function MultiHeadAttention(embed_dim::Int, num_heads::Int; dropout=0.0)
    embed_dim % num_heads == 0 || throw(ArgumentError("embed_dim must be divisible by num_heads"))
    return Chain(
        Parallel(
            nothing,
            Dense(embed_dim, embed_dim),   # Q
            Dense(embed_dim, embed_dim),   # K
            Dense(embed_dim, embed_dim)    # V
        ),
        WrappedFunction(qkv -> scaled_dot_product_attention(qkv..., num_heads)),
        Dense(embed_dim, embed_dim),
        Dropout(dropout)
    )
end

# Q, K, V: (embed_dim, seq_len, batch); each head attends independently
using NNlib: batched_mul, batched_transpose, softmax
function scaled_dot_product_attention(Q, K, V, num_heads)
    embed_dim, seq_len, batch = size(Q)
    head_dim = div(embed_dim, num_heads)
    # (embed_dim, seq, batch) -> (head_dim, seq, num_heads * batch)
    split(X) = reshape(permutedims(reshape(X, head_dim, num_heads, seq_len, batch), (1, 3, 2, 4)),
                       head_dim, seq_len, num_heads * batch)
    Qh, Kh, Vh = split(Q), split(K), split(V)
    scores = batched_mul(batched_transpose(Kh), Qh) ./ sqrt(eltype(Qh)(head_dim))  # (key, query, heads*batch)
    weights = softmax(scores; dims=1)
    out = batched_mul(Vh, weights)                                               # (head_dim, query, heads*batch)
    return reshape(permutedims(reshape(out, head_dim, seq_len, num_heads, batch), (1, 3, 2, 4)),
                   embed_dim, seq_len, batch)
end
```

### Transformer Block

```julia
function TransformerBlock(embed_dim::Int, num_heads::Int, ff_dim::Int; dropout=0.0)
    return Chain(
        SkipConnection(
            Chain(
                LayerNorm((embed_dim, 1); dims=1),    # normalize the features of each token
                MultiHeadAttention(embed_dim, num_heads; dropout)
            ),
            +
        ),
        SkipConnection(
            Chain(
                LayerNorm((embed_dim, 1); dims=1),    # normalize the features of each token
                Dense(embed_dim, ff_dim, gelu),
                Dropout(dropout),
                Dense(ff_dim, embed_dim),
                Dropout(dropout)
            ),
            +
        )
    )
end
```

### Positional Encoding

```julia
function positional_encoding(embed_dim::Int, max_len::Int)
    iseven(embed_dim) || throw(ArgumentError("embed_dim must be even"))  # sin/cos channels come in pairs
    pe = zeros(Float64, embed_dim, max_len)
    for pos in 1:max_len, i in 1:2:embed_dim
        pe[i, pos]   = sin(pos / 10000.0^((i-1) / embed_dim))
        pe[i+1, pos] = cos(pos / 10000.0^((i-1) / embed_dim))
    end
    return pe
end
```

## RNN / LSTM / GRU

```julia
using Lux   # RecurrentLayers.jl offers more cell types, but for Flux

# LSTM for sequence modeling: input is (features, time, batch), output is the last step
lstm_model = Chain(
    Recurrence(LSTMCell(128 => 256)),
    Dense(256 => 10)
)

# GRU (lighter weight)
gru_model = Chain(
    Recurrence(GRUCell(128 => 256)),
    Dense(256 => 10)
)

# Bidirectional
bilstm = Chain(
    BidirectionalRNN(LSTMCell(128 => 256)),   # one output per time step
    # Outputs are aligned in time, so the backward pass has read the whole sequence at step 1, not at the last step
    WrappedFunction(ys -> vcat(ys[end][1:256, :], ys[1][257:end, :])),
    Dense(512 => 10)                          # 2x hidden for bidirectional
)
```

## VAE Autoencoder

```julia
encoder = Chain(
    Dense(784, 512, relu),
    Dense(512, 256, relu),
    Parallel(nothing,
        Dense(256, 20),    # mu
        Dense(256, 20)     # log_var
    )
)

decoder = Chain(
    Dense(20, 256, relu),
    Dense(256, 512, relu),
    Dense(512, 784, sigmoid)
)

function vae_loss(encoder, decoder, ps_enc, ps_dec, st_enc, st_dec, x)
    (mu, log_var), st_enc = encoder(x, ps_enc, st_enc)

    # Reparameterization trick
    std = exp.(0.5 .* log_var)
    eps = randn(eltype(std), size(std))
    z = mu .+ std .* eps

    x_recon, st_dec = decoder(z, ps_dec, st_dec)

    # Reconstruction + KL divergence
    recon_loss = sum(abs2, x_recon .- x) / size(x, ndims(x))   # event dims summed, batch averaged
    kl_loss = -0.5 * sum(1 .+ log_var .- mu .^ 2 .- exp.(log_var)) / size(x, ndims(x))

    return recon_loss + kl_loss, st_enc, st_dec
end
```

## Custom Layer

```julia
using Lux, Random

struct ScaledDense{F} <: Lux.AbstractLuxLayer
    in_dims::Int
    out_dims::Int
    activation::F
end

function Lux.initialparameters(rng::AbstractRNG, l::ScaledDense)
    return (
        weight = randn(rng, Float64, l.out_dims, l.in_dims) .* sqrt(2.0 / l.in_dims),
        bias = zeros(Float64, l.out_dims),
        scale = ones(Float64, 1)
    )
end

function Lux.initialstates(::AbstractRNG, ::ScaledDense)
    return (training = Val(true),)
end

function (l::ScaledDense)(x, ps, st)
    y = ps.scale .* (ps.weight * x .+ ps.bias)
    return l.activation.(y), st
end
```

## Composition Patterns

| Pattern | Lux Construct | Use Case |
|---------|--------------|----------|
| Sequential | `Chain(l1, l2, ...)` | Feedforward networks |
| Residual | `Parallel(+, Chain(...), NoOpLayer())` | Skip connections |
| Branching | `Parallel(cat_fn, branch1, branch2)` | Multi-input fusion |
| Conditional | `BranchLayer(gate, path_a, path_b)` | Mixture of experts |
| Repeated | `Chain([Block(i) for i in 1:N]...)` | Stacked layers |

## Weight Initialization with WeightInitializers.jl

```julia
using WeightInitializers

# Kaiming (He) initialization for ReLU networks
Dense(256, 128, relu; init_weight=kaiming_normal)

# Xavier/Glorot for tanh/sigmoid
Dense(256, 128, tanh; init_weight=glorot_uniform)

# Orthogonal for RNNs
Dense(256, 128; init_weight=orthogonal)
```

## Architecture Selection

| Task | Architecture | Key Layers |
|------|-------------|------------|
| Image classification | ResNet / CNN | Conv, BatchNorm, Residual |
| Sequence modeling | Transformer | MultiHeadAttention, LayerNorm |
| Time series | LSTM / GRU | Lux `Recurrence` |
| Generation | VAE / GAN | Encoder-Decoder, reparameterization |
| Graph data | GNN | GNNChain (GraphNeuralNetworks.jl) |
| Point clouds | PointNet | Shared MLP, global pooling |
| Tabular | MLP | Dense, Dropout, BatchNorm |

## Checklist

- [ ] Select architecture based on data modality and task requirements
- [ ] Use `Parallel(+, ...)` for residual/skip connections
- [ ] Apply appropriate weight initialization (Kaiming for ReLU, Glorot for tanh)
- [ ] Add regularization (Dropout, BatchNorm) to prevent overfitting
- [ ] Use `Recurrence` / `BidirectionalRNN` for sequence models (not hand-written loops)
- [ ] Test custom layers with `Lux.setup` and verify parameter shapes
- [ ] Profile memory usage for large architectures before full training
