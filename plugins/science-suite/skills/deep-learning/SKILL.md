---
name: deep-learning
description: "Use when the task is a neural network: choosing between a CNN, vision transformer, GNN or diffusion model, deriving backpropagation, writing layers, losses or a training loop, diagnosing NaN or diverging loss and exploding or vanishing gradients, running ablations or hyperparameter search, or scaling with DDP/FSDP, in PyTorch, Flax/Equinox or TensorFlow. For Julia (Lux, Flux) use julia-ml-and-dl; for quantization, pruning or serving use ml-deployment; for tabular classical models use machine-learning."
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**When the tree selects another sub-skill, read it before looking for inputs or answering.** Only what the tree keeps in this skill is covered below.

# Deep Learning

> **Precision.** A model of a scientific quantity (PINN, neural ODE, surrogate of a simulation or force field) runs in float64, complex128 and int64. Reduced precision (float32, float16, bfloat16, TF32, int8) is for general ML engineering, and for a scientific model only when the user has explicitly authorized it for a named component, with a float64 reference comparison and a disclosed error.

This skill covers baseline implementation itself and routes deeper work to a sub-skill.

## Expert Agents

For deep learning tasks, delegate to the specialized experts:

- **`neural-network-master`**: Theory, architecture design, and training diagnostics.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/neural-network-master.md`
  - *Capabilities*: Architecture design, mathematical foundations, training diagnostics, large-scale systems.
- **Distributed training (DDP/FSDP, multi-node scaling)**: read `../advanced-ml-systems/SKILL.md` for the framework mechanics and keep design questions with `neural-network-master`. `ml-expert` covers classical ML only.
- **`julia-ml-hpc`**: Julia DL implementation with Lux.jl/Flux.jl.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-ml-hpc.md`
  - *Capabilities*: Lux.jl training, GPU acceleration, Julia neural architectures.
  - *Julia skill*: See `julia-neural-networks` for Julia-specific deep learning.

## Core Skills

### [Neural Architecture Patterns](../neural-architecture-patterns/SKILL.md)
Architecture design: CNNs, RNNs, attention, Transformers, ViTs, diffusion models, and normalizing flows.

### [Neural Network Mathematics](../neural-network-mathematics/SKILL.md)
Mathematical foundations: universal approximation, optimization landscapes, generalization theory, and information geometry.

### [Training Diagnostics](../training-diagnostics/SKILL.md)
Diagnosing training failures: loss curves, vanishing and exploding gradients, dead ReLUs, learning rate tuning.

### [Deep Learning Experimentation](../deep-learning-experimentation/SKILL.md)
Experiment design: ablations, hyperparameter search, reproducibility, and benchmark evaluation.

### [Advanced ML Systems](../advanced-ml-systems/SKILL.md)
Large-scale systems: distributed training, mixed precision, gradient checkpointing, and training-time scaling.

### Model Optimization
Post-training quantization, pruning, distillation and efficient inference belong to `ml-deployment`: read `../model-optimization-deployment/SKILL.md`.

### Research Paper Implementation *(moved to research-suite)*
Translating academic papers into working code in JAX or Julia (`/paper-implement` does not target PyTorch). Use `/paper-implement`, or invoke the `research-suite:research-hub` hub, which routes to `research-paper-implementation`.

## Routing Decision Tree

```
What is the deep-learning need?
|
+-- Build a baseline model, layer, loss, or training loop?
|   --> stay in science-suite:deep-learning
|
+-- Design or choose an architecture (CNN, RNN/LSTM, Transformer, GNN, diffusion, flows)?
|   --> science-suite:neural-architecture-patterns
|
+-- Understand the math behind a method (universal approximation, backpropagation,
|   Jacobians, Hessians, generalization, convergence)?
|   --> science-suite:neural-network-mathematics
|
+-- Diagnose training instability or poor convergence (NaN loss, exploding or
|   vanishing gradients, dead ReLUs, plateaus)?
|   --> science-suite:training-diagnostics
|
+-- Design a deep-learning experiment (metrics, validation protocol, ablations,
|   hyperparameter search, reproducible runs, benchmarks)?
|   --> science-suite:deep-learning-experimentation
|
+-- Scale to multi-GPU / distributed training?
|   --> science-suite:advanced-ml-systems
|
+-- Optimize inference with quantization/pruning/ONNX/TensorRT?
|   --> science-suite:ml-deployment
|
+-- Julia (Lux.jl/Flux.jl)?
|   --> science-suite:julia-ml-and-dl
|
+-- None of the above / concern is ambiguous?
    --> Delegate to neural-network-master for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Skill Selection Table

| Task | Skill |
|------|-------|
| Baseline models, layers, losses, training loops | stay in `science-suite:deep-learning` |
| CNN, Transformer, diffusion | `science-suite:neural-architecture-patterns` |
| Optimization landscapes, generalization | `science-suite:neural-network-mathematics` |
| Loss divergence, gradient issues | `science-suite:training-diagnostics` |
| Ablations, HPO, benchmarks | `science-suite:deep-learning-experimentation` |
| Distributed training, multi-GPU scaling | `science-suite:advanced-ml-systems` |

## Frameworks

- **PyTorch**: Standard for research and production. Minimal baseline (custom layers and losses plug in as any `nn.Module` / callable returning a scalar):
  ```python
  import torch, torch.nn as nn

  torch.set_default_dtype(torch.float64)

  model = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, n_classes))
  opt, loss_fn = torch.optim.AdamW(model.parameters(), lr=1e-3), nn.CrossEntropyLoss()
  for x, y in loader:  # DataLoader(..., shuffle=True)
      opt.zero_grad(set_to_none=True)
      loss_fn(model(x), y).backward()
      opt.step()
  ```
- **JAX (Flax/Equinox)**: High-performance research and scientific computing.
- **TensorFlow/Keras**: Legacy support and rapid prototyping.

## Checklist

- [ ] Verify architecture choice matches problem type (CNN for spatial, Transformer for sequential, MLP for tabular)
- [ ] Confirm weight initialization scheme is appropriate (He for ReLU, Xavier for tanh/sigmoid)
- [ ] Check that loss function aligns with the task (cross-entropy for classification, MSE for regression)
- [ ] Validate gradient flow through all layers using gradient norm diagnostics
- [ ] Ensure learning rate schedule includes warmup for large-batch training
- [ ] Run single-batch overfit test before full training to verify model capacity
- [ ] Confirm data pipeline produces correctly shaped, normalized, and shuffled batches
- [ ] Check for numerical stability (NaN/Inf) in forward and backward passes
- [ ] Verify the baseline implementation is correct before designing ablations
- [ ] Use mixed precision (bf16/fp16) only as the Precision note above allows, after validating numerical stability
- [ ] Ensure experiment seeds are fixed and logged for reproducibility
- [ ] Validate architecture math matches implementation (dimensions, masking)
- [ ] Profile memory usage before enabling gradient checkpointing
