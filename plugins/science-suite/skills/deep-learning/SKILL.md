---
name: deep-learning
description: Core deep-learning implementation skill for standard neural networks, training loops, regularization, loss selection, and framework-neutral PyTorch/JAX/TensorFlow patterns. Use when building baseline models, implementing custom layers or losses, validating data/shape flow, or explaining feedforward/backprop training mechanics. For architecture selection, math derivations, diagnostics, experiments, or distributed training, enter through deep-learning-hub.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Deep Learning Mastery

Comprehensive guide to deep learning theory, architecture, and practice.

## Expert Agents

For deep learning tasks, delegate to the specialized experts:

- **`neural-network-master`**: Theory, architecture design, and training diagnostics.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/neural-network-master.md`
  - *Capabilities*: Architecture selection, loss landscape analysis, gradient debugging.
- **Distributed training (DDP/FSDP, multi-node scaling)**: read `../advanced-ml-systems/SKILL.md` for the framework mechanics and keep design questions with `neural-network-master`. `ml-expert` covers classical ML only.
- **`julia-ml-hpc`**: Julia DL implementation with Lux.jl/Flux.jl.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-ml-hpc.md`
  - *Capabilities*: Lux.jl training, GPU acceleration, Julia neural architectures.
  - *Julia skill*: See `julia-neural-networks` for Julia-specific deep learning.

## Core Skills

### [Neural Architecture Patterns](../neural-architecture-patterns/SKILL.md)
Design patterns for Transformers, CNNs, ViTs, and hybrid architectures.

### [Neural Network Mathematics](../neural-network-mathematics/SKILL.md)
Foundational math, calculus, optimization theory, and information theory.

### [Training Diagnostics](../training-diagnostics/SKILL.md)
Debugging vanishing gradients, loss instability, dead ReLUs, and convergence issues.

### [Model Optimization](../model-optimization-deployment/SKILL.md)
Quantization, pruning, knowledge distillation, and efficient inference.

### Research Paper Implementation *(moved to research-suite)*
Translating academic papers into working code in JAX or Julia (`/paper-implement` does not target PyTorch). Use `/paper-implement`, or invoke the `research-suite:research-hub` hub, which routes to `research-paper-implementation`.

### [Deep Learning Experimentation](../deep-learning-experimentation/SKILL.md)
Systematic workflows for training, ablation, and hyperparameter tuning.

## Routing Decision Tree

```
What is the deep-learning need?
|
+-- Build a baseline model, layer, loss, or training loop?
|   --> stay in science-suite:deep-learning
|
+-- Choose CNN/Transformer/GNN/diffusion architecture?
|   --> science-suite:neural-architecture-patterns
|
+-- Derive backpropagation, Jacobians, Hessians, or convergence math?
|   --> science-suite:neural-network-mathematics
|
+-- Diagnose NaN loss, gradient explosion/vanishing, dead ReLUs, or plateaus?
|   --> science-suite:training-diagnostics
|
+-- Plan ablations, hyperparameter search, or reproducible runs?
|   --> science-suite:deep-learning-experimentation
|
+-- Optimize inference with quantization/pruning/ONNX/TensorRT?
    --> science-suite:model-optimization-deployment
```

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
