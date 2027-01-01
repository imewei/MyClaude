---
name: julia-ml-and-dl
description: "Use when doing machine learning in Julia: training Lux.jl networks on CPU or GPU, choosing architectures, neural operators (NeuralOperators.jl), graph networks, AD backends, KernelAbstractions kernels, reinforcement learning, or deploying Julia models. For differential-equation models use sciml-and-diffeq; for Python networks use deep-learning."
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Read the sub-skill the tree selects before looking for inputs or answering.** This hub routes; the method, and which inputs it needs, are in the sub-skill.

# Julia ML and Deep Learning

Orchestrator for Julia-based machine learning and deep learning. Routes problems to the appropriate specialized skill.

## Expert Agent

- **`julia-ml-hpc`**: Specialist for Julia ML, Flux.jl, Lux.jl, and GPU-accelerated deep learning.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-ml-hpc.md`
  - *Capabilities*: Neural network design, AD backends, GPU kernels, GNNs, RL, and model deployment.

## Core Skills

### [Julia Neural Networks](../julia-neural-networks/SKILL.md)
Flux.jl and Lux.jl: model definition, layers, training loops, and callbacks.

### [Julia Neural Architectures](../julia-neural-architectures/SKILL.md)
CNNs, RNNs, Transformers, and custom architectures in Flux.jl / Lux.jl.

### [Julia Training Diagnostics](../julia-training-diagnostics/SKILL.md)
Loss curves, gradient norms, learning rate finders, and convergence monitoring.

### [Julia AD Backends](../julia-ad-backends/SKILL.md)
Zygote.jl, Enzyme.jl, ForwardDiff.jl: selecting and debugging AD backends.

### [Julia GPU Kernels](../julia-gpu-kernels/SKILL.md)
CUDA.jl and KernelAbstractions.jl: writing and profiling custom GPU kernels.

### [Julia Graph Neural Networks](../julia-graph-neural-networks/SKILL.md)
GraphNeuralNetworks.jl ecosystem: `GNNGraphs` data structure, `GNNlib` low-level kernels, `GNNLux` Lux-native layers (GCN/GAT/SAGE/GIN), MLDatasets benchmarks, and Bayesian / Graph Neural ODE extension paths.

### [Julia Neural Operators](../julia-neural-operators/SKILL.md)
Fourier neural operators and DeepONets with NeuralOperators.jl and Lux.

### [Julia Reinforcement Learning](../julia-reinforcement-learning/SKILL.md)
ReinforcementLearning.jl: environments, policies, value functions, and training loops.

### [Julia ML Pipelines](../julia-ml-pipelines/SKILL.md)
MLJ.jl: data pipelines, model composition, cross-validation, and hyperparameter tuning.

### [Julia Model Deployment](../julia-model-deployment/SKILL.md)
Serving models: ONNX inference (no worked export) and HTTP.jl endpoints.

## Routing Decision Tree

```text
What is the Julia ML task?
|
+-- Build / train neural networks (GNNs, operators: below)?
|   --> science-suite:julia-neural-networks
|
+-- Design specific architectures (CNN/RNN/Transformer)?
|   --> science-suite:julia-neural-architectures
|
+-- Diagnose training instability / slow convergence?
|   --> science-suite:julia-training-diagnostics
|
+-- AD backend errors / wrong gradients from a backend?
|   --> science-suite:julia-ad-backends
|
+-- Write custom GPU kernels?
|   --> science-suite:julia-gpu-kernels
|
+-- Graph-structured data / GNNs?
|   --> science-suite:julia-graph-neural-networks (GNNGraphs / GNNlib / GNNLux layers)
|
+-- Learn an operator between functions (FNO / DeepONet, NeuralOperators.jl)?
|   --> science-suite:julia-neural-operators
|
+-- Reinforcement learning?
|   --> science-suite:julia-reinforcement-learning
|
+-- Data pipelines / MLJ workflows?
|   --> science-suite:julia-ml-pipelines
|
+-- Serve a trained model (ONNX inference or HTTP.jl endpoint; no worked export)?
|   --> science-suite:julia-model-deployment
|
+-- None of the above / concern is ambiguous?
    --> Delegate to julia-ml-hpc for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Checklist

- [ ] Select AD backend before writing training code (Zygote vs Enzyme)
- [ ] Verify CUDA.jl / KA backend compatibility with Julia version
- [ ] Check gradient flow on a minimal example first, using the selected backend (`Zygote.gradient` or `Enzyme.autodiff`)
- [ ] Profile GPU utilization before optimizing kernel code
- [ ] Use MLJ for classical ML; Flux/Lux for deep learning
- [ ] Validate exported ONNX models against Julia predictions before serving
- [ ] Log training metrics with structured logging for reproducibility
