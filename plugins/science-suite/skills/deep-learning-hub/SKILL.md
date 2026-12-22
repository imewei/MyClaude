---
name: deep-learning-hub
description: Meta-orchestrator for deep learning. Routes to architecture design, mathematical foundations, training diagnostics, experimentation, and advanced systems skills. Use when designing neural architectures, deriving backpropagation, diagnosing training failures (loss divergence, gradient explosion/vanishing), running ablation studies, hyperparameter search, or building large-scale distributed DL systems. For baseline models, custom layers, or losses use deep-learning.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Deep Learning Hub

> **Precision.** A model of a scientific quantity (PINN, neural ODE, surrogate of a simulation or force field) runs in float64, complex128 and int64. Reduced precision (float32, float16, bfloat16, TF32, int8) is for general ML engineering, and for a scientific model only when the user has explicitly authorized it for a named component, with a float64 reference comparison and a disclosed error.

Orchestrator for deep learning. Routes problems to the appropriate specialized skill.

## Expert Agent

- **`neural-network-master`**: Specialist for deep learning theory, architecture design, and training optimization.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/neural-network-master.md`
  - *Capabilities*: Architecture design, mathematical foundations, training diagnostics, large-scale systems, and advanced ML research.

## Core Skills

### [Deep Learning](../deep-learning/SKILL.md)
Core deep learning: feedforward networks, backpropagation, regularization, and standard training workflows.

### [Neural Architecture Patterns](../neural-architecture-patterns/SKILL.md)
Architecture design: CNNs, RNNs, attention, Transformers, diffusion models, and normalizing flows.

### [Neural Network Mathematics](../neural-network-mathematics/SKILL.md)
Mathematical foundations: universal approximation, optimization landscapes, generalization theory, and information geometry.

### [Training Diagnostics](../training-diagnostics/SKILL.md)
Diagnosing training failures: loss curves, gradient explosion/vanishing, learning rate tuning, and regularization.

### [Deep Learning Experimentation](../deep-learning-experimentation/SKILL.md)
Experiment design: ablations, hyperparameter search, reproducibility, and benchmark evaluation.

### [Advanced ML Systems](../advanced-ml-systems/SKILL.md)
Large-scale systems: distributed training, mixed precision, gradient checkpointing, and training-time scaling. For post-training inference optimization (quantization, pruning, ONNX), see the `ml-deployment` hub.

## Routing Decision Tree

```
What is the deep learning task?
|
+-- Build a standard neural network / training loop?
|   --> science-suite:deep-learning
|
+-- Design or choose an architecture?
|   --> science-suite:neural-architecture-patterns
|
+-- Understand the math behind a method?
|   --> science-suite:neural-network-mathematics
|
+-- Diagnose training instability / poor convergence?
|   --> science-suite:training-diagnostics
|
+-- Design experiments / ablations / hyperparameter search?
|   --> science-suite:deep-learning-experimentation
|
+-- Scale to multi-GPU / distributed training?
|   --> science-suite:advanced-ml-systems
|   (for post-training inference optimization, see ml-deployment hub)
|
+-- None of the above / concern is ambiguous?
    --> Delegate to neural-network-master for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Skill Selection Table

| Task | Skill |
|------|-------|
| Standard training workflows | `science-suite:deep-learning` |
| CNN, Transformer, diffusion | `science-suite:neural-architecture-patterns` |
| Optimization landscapes, generalization | `science-suite:neural-network-mathematics` |
| Loss divergence, gradient issues | `science-suite:training-diagnostics` |
| Ablations, HPO, benchmarks | `science-suite:deep-learning-experimentation` |
| Distributed training, multi-GPU scaling | `science-suite:advanced-ml-systems` |

## Checklist

- [ ] Use routing tree to select the most specific sub-skill
- [ ] Verify baseline implementation is correct before designing ablations
- [ ] Check gradient norms at each layer before scaling model size
- [ ] Use mixed precision (bf16/fp16) only after validating numerical stability
- [ ] Ensure experiment seeds are fixed and logged for reproducibility
- [ ] Validate architecture math matches implementation (dimensions, masking)
- [ ] Profile memory usage before enabling gradient checkpointing
- [ ] For Julia-based deep learning (Flux.jl/Lux.jl), prefer the `julia-ml-and-dl` hub
