---
name: neural-network-mathematics
disable-model-invocation: true
description: Apply mathematical foundations of neural networks including linear algebra, calculus, probability theory, optimization, and information theory. Use when deriving backpropagation for custom layers, computing Jacobians/Hessians, implementing automatic differentiation, analyzing gradient flow, proving convergence, working with Bayesian deep learning, deriving loss functions from MLE principles, or understanding PAC learning theory.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Neural Network Mathematics

> **Precision.** A model of a scientific quantity (PINN, neural ODE, surrogate of a simulation or force field) runs in float64, complex128 and int64. Reduced precision (float32, float16, bfloat16, TF32, int8) is for general ML engineering, and for a scientific model only when the user has explicitly authorized it for a named component, with a float64 reference comparison and a disclosed error.

## Expert Agent

For neural network mathematical foundations, gradient analysis, and optimization theory, delegate to:

- **`neural-network-master`**: Deep learning theory, mathematical foundations, and training dynamics.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/neural-network-master.md`

Mathematical foundations for understanding and implementing neural networks.

---

## Core Mathematical Domains

| Domain | Key Concepts | Applications |
|--------|--------------|--------------|
| Linear Algebra | Eigenvalues, SVD, spectral norm | Gradient flow, initialization, normalization |
| Calculus | Jacobian, Hessian, VJP/JVP | Backpropagation, optimization |
| Probability | MLE, MAP, Bayesian inference | Loss functions, regularization, uncertainty |
| Optimization | SGD, Adam, momentum, natural gradient | Training dynamics, convergence |
| Information Theory | Entropy, KL divergence, mutual information | Compression, VAEs, model selection |

---

## Linear Algebra Essentials

### Forward Pass
```text
y = Wx + b
where W ∈ ℝ^(m×n), x ∈ ℝ^n, b ∈ ℝ^m
```

### Gradient Flow Analysis
```python
import numpy as np

def analyze_gradient_flow(W):
    # W may be rectangular (m x n): use singular values, not eigenvalues
    s = np.linalg.svd(W, compute_uv=False)
    return {
        'spectral_norm': s.max(),  # largest amplification of any input direction
        'condition_number': np.inf if s.min() == 0 else s.max() / s.min(),  # infinite when the computed smallest singular value is 0 (the ratio can also overflow); a rank-deficient W usually gives a huge finite value
    }
```

For the graph-theoretic foundations underlying GNN message passing (adjacency/Laplacian matrices, spectral graph theory), see `science-suite:graph-theory`.

### Einstein Notation
```python
# Matrix multiplication: C_ij = Σ_k A_ik B_kj
np.einsum('ik,kj->ij', A, B)

# Batch matrix: C_bij = Σ_k A_bik B_bkj
np.einsum('bik,bkj->bij', A, B)

# Attention: attention_ij = Σ_k Q_ik K_jk
np.einsum('ik,jk->ij', Q, K)
```

---

## Calculus for Backpropagation

### Chain Rule
```text
df/dx = (df/dg) · (dg/dx)
∂L/∂W_i = ∂L/∂z_{i+1} · ∂z_{i+1}/∂z_i · ∂z_i/∂W_i
```

### VJP vs JVP

| Method | Computation | Use Case |
|--------|-------------|----------|
| VJP (Backprop) | v^T · J_f(x) | Scalar output, vector input (typical ML) |
| JVP (Forward) | J_f(x) · v | Vector output, scalar input |

### Hessian-Vector Product
```python
import jax

jax.config.update("jax_enable_x64", True)

def hessian_vector_product(loss_fn, params, vector):
    grad_fn = jax.grad(loss_fn)  # keep it callable
    # Forward-over-reverse: JVP of the gradient gives H @ vector
    return jax.jvp(grad_fn, (params,), (vector,))[1]  # Hessian never materialized; cost is a small constant multiple of one gradient evaluation
```

---

## Probability and Loss Functions

### Loss as Negative Log-Likelihood

| Loss | Distribution | Formula |
|------|--------------|---------|
| MSE | Gaussian | L = ‖y - ŷ‖² |
| Cross-Entropy | Categorical | L = -Σ_k y_k log ŷ_k |
| Binary CE | Bernoulli | L = -y log ŷ - (1-y) log(1-ŷ) |

### Regularization as Prior
```text
θ* = argmin_θ [L(D|θ) + λR(θ)]
```
- L2 regularization = Gaussian prior
- L1 regularization = Laplace prior (sparse)

### Bayesian Approximations

| Method | Description |
|--------|-------------|
| MC Dropout | Approximate Bayesian inference |
| Variational | Approximate p(θ|D) with q(θ) |
| Laplace | Gaussian around MAP estimate |
| Ensemble | Average multiple models |

---

## Optimization Theory

### Momentum Methods
```text
# Heavy Ball
v_{t+1} = βv_t - η∇L(θ_t)
θ_{t+1} = θ_t + v_{t+1}

# Nesterov (look-ahead)
v_{t+1} = βv_t - η∇L(θ_t + βv_t)
```

### Adam
```text
m_t = β_1 m_{t-1} + (1-β_1)∇L      # Mean
v_t = β_2 v_{t-1} + (1-β_2)(∇L)²   # Variance
θ_{t+1} = θ_t - η m̂_t/(√v̂_t + ε)
```

### Convergence Rates

| Problem Type | Rate |
|--------------|------|
| Strongly convex | O(log(1/ε)) |
| Convex | O(1/ε) |
| Non-convex | Stationary points |

### Loss Landscape

| Critical Point | Hessian Eigenvalues |
|----------------|---------------------|
| Local minimum | All > 0 |
| Local maximum | All < 0 |
| Saddle point | Mixed signs |

---

## Information Theory

### Key Quantities
```text
# Shannon Entropy
H(p) = -Σ_x p(x) log p(x)

# Cross-Entropy
H(p, q) = -Σ_x p(x) log q(x)

# KL Divergence
D_KL(p||q) = Σ_x p(x) log(p(x)/q(x))
```

### Information Bottleneck
```text
X → Z → Ŷ
L = I(Z; Y) - βI(Z; X)
```
Compress input while retaining predictive information.

---

## Matrix Calculus Reference

```text
d(x^T A x)/dx = (A + A^T)x
d(Ax)/dx = A            # Jacobian; the reverse-mode pullback of an upstream g is A^T g
d(||x||²)/dx = 2x
d(log det(A))/dA = A^{-T}

# Matrix multiplication gradient
L = f(WX)
dL/dW = (dL/dY) X^T
dL/dX = W^T (dL/dY)
```

---

## Numerical Gradient Check

```python
def numerical_gradient(f, x, eps=1e-5):
    grad = np.zeros_like(x)
    for i in range(len(x)):
        x_plus, x_minus = x.copy(), x.copy()
        x_plus[i] += eps
        x_minus[i] -= eps
        grad[i] = (f(x_plus) - f(x_minus)) / (2 * eps)
    return grad

assert np.allclose(analytical_grad, numerical_grad, rtol=1e-4)
```

---

## Numerical Stability

| Issue | Solution |
|-------|----------|
| exp(large) overflow | Log-sum-exp trick |
| log(small) underflow | Add epsilon |
| Division by ~0 | Epsilon in denominator |
| Precision loss | Double precision for sensitive ops |

---

## Initialization Strategies

| Method | Formula | Use Case |
|--------|---------|----------|
| Xavier/Glorot | Var = 2/(n_in + n_out) | Tanh, sigmoid |
| He | Var = 2/n_in | ReLU |
| Orthogonal | W^T W = I | Prevent gradient issues |

---

## Bundled Files

Open the one the task needs; paths are relative to this file.

Full derivations, one file per topic: [linear algebra](references/linear-algebra-reference.md), [calculus and backpropagation](references/calculus-backpropagation-reference.md), [probability and statistics](references/probability-statistics-reference.md), [optimization theory](references/optimization-theory-reference.md), [information theory](references/information-theory-reference.md), [numerical methods](references/numerical-methods-reference.md), [architecture-specific mathematics](references/architecture-specific-math-reference.md), [advanced topics](references/advanced-topics-reference.md). Index with the contents of each: [README](references/README.md).

## Checklist

- [ ] Chain rule correctly applied in backprop
- [ ] VJP for backward, JVP for forward mode
- [ ] Loss derived from likelihood principle
- [ ] Optimizer hyperparameters tuned
- [ ] Numerical stability ensured (epsilon, log-sum-exp)
- [ ] Gradient checked numerically for custom layers
- [ ] Eigenvalue analysis for initialization
- [ ] Information-theoretic metrics for model analysis
