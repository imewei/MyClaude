---
name: jax-computing
description: Meta-orchestrator for JAX scientific computing. Routes to core JAX, optimization, JAX-side NumPyro performance, differential equations, and physics application skills. Use when writing JAX code, debugging JIT, vmap, or pmap behavior, writing custom gradients, fitting with Optax or NLSQ, solving ODEs with Diffrax, running JAX-MD or lattice physics simulations, or making NumPyro sampling fast on GPU. For Bayesian model design, priors, or MCMC diagnostics use bayesian-inference.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# JAX Computing

Orchestrator for JAX scientific computing. Routes problems to the appropriate specialized skill based on the computation type.

## Expert Agent

- **`jax-pro`**: Specialist for JAX-based scientific computing, GPU acceleration, and JIT compilation.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/jax-pro.md`
  - *Capabilities*: vmap/pmap, JIT, custom VJPs, GPU-accelerated physics simulations, Bayesian pipelines.

## Core Skills

### [JAX Mastery](../jax-mastery/SKILL.md)
Comprehensive JAX patterns: JIT, vmap, grad, pmap, and functional transformations. Start here for general JAX questions.

### [JAX Core Programming](../jax-core-programming/SKILL.md)
Low-level JAX: pytrees, custom primitives, XLA operations, and device memory management.

### [JAX Optimization Pro](../jax-optimization-pro/SKILL.md)
Gradient-based optimization with optax, custom schedules, NLSQ, and convergence diagnostics.

### [JAX Bayesian Pro](../jax-bayesian-pro/SKILL.md)
JAX-specific NumPyro integration patterns, GPU-accelerated sampling, and JAX-native posterior workflows. For general Bayesian modeling (model design, prior selection, MCMC diagnostics), prefer the `bayesian-inference` hub.

### [JAX DiffEq Pro](../jax-diffeq-pro/SKILL.md)
Diffrax solvers, neural ODEs, stiff systems, and adjoint-based gradient computation.

### [JAX Physics Applications](../jax-physics-applications/SKILL.md)
GPU-accelerated physics: MD simulations, field theory, and lattice models using JAX.

## Routing Decision Tree

```
What is the JAX task?
|
+-- General JAX patterns / transformations?
|   --> science-suite:jax-mastery
|
+-- Low-level XLA / custom primitives / memory?
|   --> science-suite:jax-core-programming
|
+-- Gradient optimization / NLSQ / schedules?
|   --> science-suite:jax-optimization-pro
|
+-- JAX-specific NumPyro / GPU sampling patterns?
|   --> science-suite:jax-bayesian-pro
|   (for general Bayesian modeling, see bayesian-inference hub)
|
+-- Differential equations / neural ODEs?
|   --> science-suite:jax-diffeq-pro
|
+-- Physics simulations / MD / field theory?
|   --> science-suite:jax-physics-applications
|
+-- None of the above / concern is ambiguous?
    --> Delegate to jax-pro for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Skill Selection Table

| Task | Skill |
|------|-------|
| vmap/pmap, JIT patterns | `science-suite:jax-mastery` |
| Custom VJP, pytrees, XLA | `science-suite:jax-core-programming` |
| optax, NLSQ, schedules | `science-suite:jax-optimization-pro` |
| JAX-specific NumPyro / GPU sampling | `science-suite:jax-bayesian-pro` (general NumPyro model design, NUTS, ArviZ: `bayesian-inference` hub) |
| Diffrax, neural ODEs | `science-suite:jax-diffeq-pro` |
| MD, lattice, field theory | `science-suite:jax-physics-applications` |

## Checklist

- [ ] Identify computation type using the routing tree before selecting a sub-skill
- [ ] Confirm JIT-compatibility: no Python-side effects inside `jit`-traced functions
- [ ] Verify array shapes and dtypes at I/O boundaries before tracing
- [ ] Use `jax.debug.print` for in-JIT diagnostics, not Python `print`
- [ ] Minimize host↔device transfers; batch operations on-device
- [ ] Seed all stochastic operations with explicit `jax.random.PRNGKey`
- [ ] Profile with `jax.profiler` before declaring a bottleneck
- [ ] Validate gradients with `jax.test_util.check_grads` on new custom ops
