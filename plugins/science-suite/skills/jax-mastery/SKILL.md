---
name: jax-mastery
disable-model-invocation: true
description: Master JAX for high-performance scientific computing. Covers functional transformations (JIT, vmap, pmap, grad), neural networks (Flax NNX), and specialized optimization (Optimistix, NumPyro). Use when writing JAX code, debugging JIT compilation, vectorizing computations with vmap, or building Flax models.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# JAX Mastery

> **Precision.** A model of a scientific quantity (PINN, neural ODE, surrogate of a simulation or force field) runs in float64, complex128 and int64. Reduced precision (float32, float16, bfloat16, TF32, int8) is for general ML engineering, and for a scientific model only when the user has explicitly authorized it for a named component, with a float64 reference comparison and a disclosed error. In JAX, call `jax.config.update("jax_enable_x64", True)` (NumPyro: `numpyro.enable_x64()`) before any array is created: the default is float32.

Expert guide for leveraging JAX's functional paradigm for scientific research and high-performance computing.

## Expert Agent

For complex implementation tasks, JAX optimization, and scientific computing workflows, delegate to the expert agent:

- **`jax-pro`**: Unified specialist for Core JAX, Bayesian inference (NumPyro), nonlinear optimization (Optimistix, Optax), and Computational Physics (JAX-MD/CFD).
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/jax-pro.md`
  - *Capabilities*: Production-ready JIT/vmap patterns, distributed computing (pmap/sharding), differentiable physics, and probabilistic programming.

> For routing to JAX sub-skills, use the parent hub: `science-suite:jax-computing`.

## 1. Core Transformations

- **`jax.jit`**: XLA compilation for massive speedups. Always use for hot paths.
- **`jax.vmap` / `jax.pmap`**: Automatic vectorization and multi-device parallelization.
- **`jax.grad` / `jax.value_and_grad`**: Automatic differentiation for gradient-based optimization.

### Efficient JIT usage
```python
import jax

jax.config.update("jax_enable_x64", True)

@jax.jit
def fast_step(state, x):
    # Pure function: no side effects, explicit RNG
    return apply_fn(state, x)
```

## 2. Neural Networks & Optimization

- **Equinox**: PyTree-native neural networks for scientific computing (Diffrax integration). See `jax-core-programming` skill.
- **Flax NNX**: Structured neural network library for large-scale ML training.
- **Optax**: Composable gradient transformation and optimization library.
- **Orbax**: Flexible checkpointing for long-running simulations.
- **Lineax**: JIT-compatible linear solvers (CG, GMRES, LU). See `jax-core-programming` skill.
- **Optimistix**: Root-finding, fixed-point iteration, least-squares. See `jax-core-programming` skill.
- **interpax**: JIT-safe interpolation (replaces scipy.interpolate). See `jax-core-programming` skill.

## 3. Specialized Scientific Libraries

- **Optimistix**: root finding, minimisation and non-linear least squares in JAX (runs under JIT, vmap and on GPU).
- **NumPyro**: Probabilistic programming and Bayesian inference built on JAX.
- **JAX-MD / JAX-CFD**: End-to-end differentiable physics simulations.
- **Diffrax**: Numerical differential equation solvers (ODE/SDE) with JAX.

## 4. JAX Performance Checklist

- [ ] **Pure Functions**: Ensure functions have no side effects and rely only on inputs.
- [ ] **Static Arguments**: Use `static_argnums` for arguments that determine control flow or array shapes.
- [ ] **Control Flow**: Use `jax.lax.cond`, `jax.lax.scan`, and `jax.lax.fori_loop` instead of Python loops inside JIT.
- [ ] **Memory**: Use `jax.device_put` to manage data placement on GPU/TPU.
- [ ] **Debugging**: Use `jax.disable_jit()` and `jax.debug.print` for troubleshooting.
