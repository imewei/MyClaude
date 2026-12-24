# Advanced PINN Techniques

Run the setup block first; the later blocks use its names. All of it is float64: x64 is enabled and every Flax
layer sets `param_dtype=jnp.float64` (Flax defaults to float32 even with x64 on).

## Setup: 1D heat equation

u_t = α u_xx on [0, 1], u(0, t) = u(1, t) = 0, u(x, 0) = sin(πx). Exact solution: exp(−απ²t) sin(πx).

```python
import jax
import jax.numpy as jnp
import optax
from flax import nnx

jax.config.update("jax_enable_x64", True)        # before any array is created

ALPHA = 0.1                                      # thermal diffusivity

class MLP(nnx.Module):
    def __init__(self, sizes, *, rngs: nnx.Rngs):
        self.layers = nnx.List([nnx.Linear(i, o, param_dtype=jnp.float64, rngs=rngs)
                                for i, o in zip(sizes[:-1], sizes[1:])])

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = jnp.tanh(layer(x))               # smooth: ReLU would make u_xx vanish
        return self.layers[-1](x)

def u_at(model, x, t):                           # scalar in, scalar out, as jax.grad needs
    return model(jnp.stack([x, t]))[0]

def heat_residual(model, x, t):
    u = lambda x, t: u_at(model, x, t)
    return jax.grad(u, argnums=1)(x, t) - ALPHA * jax.grad(jax.grad(u, argnums=0), argnums=0)(x, t)

def heat_losses(model, x_r, t_r, t_b, x_0):
    u = jax.vmap(lambda x, t: u_at(model, x, t))
    zeros, ones = jnp.zeros_like(t_b), jnp.ones_like(t_b)
    return {
        "r": jnp.mean(jax.vmap(lambda x, t: heat_residual(model, x, t))(x_r, t_r) ** 2),
        "bc": jnp.mean(u(zeros, t_b) ** 2) + jnp.mean(u(ones, t_b) ** 2),
        "ic": jnp.mean((u(x_0, jnp.zeros_like(x_0)) - jnp.sin(jnp.pi * x_0)) ** 2),
    }
```

## Adaptive loss weighting (learning-rate annealing)

Wang, Teng and Perdikaris (2021), Algorithm 1: a term whose gradient is small relative to the residual gradient gets a
**larger** weight.

λ̂_i = max|∇L_r| / mean|∇L_i|, then λ_i ← (1 − a) λ_i + a λ̂_i, with a = 0.9 recommended.

```python
def abs_entries(grads):
    return jnp.concatenate([jnp.abs(g).ravel() for g in jax.tree.leaves(grads)])

@nnx.jit
def annealed_step(model, optimizer, lam, batch):
    g = {k: nnx.grad(lambda m: heat_losses(m, *batch)[k])(model) for k in ("r", "bc", "ic")}
    g_max = abs_entries(g["r"]).max()
    lam = {k: 0.1 * lam[k] + 0.9 * g_max / (abs_entries(g[k]).mean() + 1e-12) for k in lam}
    total = jax.tree.map(lambda r, b, i: r + lam["bc"] * b + lam["ic"] * i, g["r"], g["bc"], g["ic"])
    optimizer.update(model, total)
    return lam

key_x, key_t = jax.random.split(jax.random.PRNGKey(0))
batch = (jax.random.uniform(key_x, (256,)), jax.random.uniform(key_t, (256,)),
         jnp.linspace(0, 1, 32), jnp.linspace(0, 1, 64))
model = MLP([2, 32, 32, 1], rngs=nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(3e-3), wrt=nnx.Param)
lam = {"bc": 1.0, "ic": 1.0}
for step in range(3000):
    lam = annealed_step(model, optimizer, lam, batch)
```

## Stiff or long-time problems: causal weighting and time marching

Causal weighting (Wang, Sankaran and Perdikaris 2022) splits time into slices and down-weights a slice until the
earlier ones are resolved: w_i = exp(−ε Σ_{k<i} L_r(t_k)). Watch min(w): training of the window is done when it is
close to 1. Time marching trains one window at a time; the initial condition of a window is the **previous**
network's prediction at the window start, held fixed.

```python
def causal_residual_loss(model, x, t_slices, eps):
    L_t = jax.vmap(lambda t: jnp.mean(jax.vmap(lambda xi: heat_residual(model, xi, t))(x) ** 2))(t_slices)
    earlier = jnp.concatenate([jnp.zeros(1), jnp.cumsum(L_t)[:-1]])
    w = jax.lax.stop_gradient(jnp.exp(-eps * earlier))
    return jnp.mean(w * L_t), w.min()

def at_time(model, x, t):
    return jax.vmap(lambda xi: u_at(model, xi, t))(x)

@nnx.jit
def window_step(model, optimizer, x, t_slices, u0, eps):
    def loss_fn(m):
        residual, w_min = causal_residual_loss(m, x, t_slices, eps)
        ic = jnp.mean((at_time(m, x, t_slices[0]) - u0) ** 2)
        ends = jax.vmap(lambda t: u_at(m, 0.0, t) ** 2 + u_at(m, 1.0, t) ** 2)(t_slices)
        return residual + 100 * (ic + jnp.mean(ends)), w_min
    (loss, w_min), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    optimizer.update(model, grads)
    return loss, w_min

def march(windows, steps, eps=1.0):
    x = jnp.linspace(0.0, 1.0, 32)
    u0 = jnp.sin(jnp.pi * x)
    model = MLP([2, 32, 32, 1], rngs=nnx.Rngs(0))
    trained = []
    for t0, t1 in windows:
        model = nnx.clone(model)                 # warm start; earlier windows stay frozen
        optimizer = nnx.Optimizer(model, optax.adam(3e-3), wrt=nnx.Param)
        t_slices = jnp.linspace(t0, t1, 16)
        for _ in range(steps):
            loss, w_min = window_step(model, optimizer, x, t_slices, u0, eps)
        u0 = at_time(model, x, t1)               # initial condition of the next window
        trained.append(((t0, t1), model))
    return trained

windows = march([(0.0, 0.5), (0.5, 1.0)], steps=3000)
```

## Coupled physics: incompressible Navier–Stokes with heat transport

Write residuals for one point with scalar derivatives, then `vmap`. Incompressible flow needs a pressure output.

```python
def coupled_residuals(flow, temp, x, y, t, nu, kappa):
    """flow(x, y, t) -> [u, v, p]; temp(x, y, t) -> T. All inputs are scalars."""
    u = lambda x, y, t: flow(x, y, t)[0]
    v = lambda x, y, t: flow(x, y, t)[1]
    p = lambda x, y, t: flow(x, y, t)[2]

    def transport(f, diffusivity):               # f_t + u f_x + v f_y - D (f_xx + f_yy)
        f_t, f_x, f_y = (jax.grad(f, i)(x, y, t) for i in (2, 0, 1))
        lap = jax.grad(jax.grad(f, 0), 0)(x, y, t) + jax.grad(jax.grad(f, 1), 1)(x, y, t)
        return f_t + u(x, y, t) * f_x + v(x, y, t) * f_y - diffusivity * lap

    return jnp.stack([
        transport(u, nu) + jax.grad(p, 0)(x, y, t),
        transport(v, nu) + jax.grad(p, 1)(x, y, t),
        jax.grad(u, 0)(x, y, t) + jax.grad(v, 1)(x, y, t),   # continuity
        transport(temp, kappa),
    ])

flow_net = MLP([3, 64, 64, 3], rngs=nnx.Rngs(1))
temp_net = MLP([3, 64, 64, 1], rngs=nnx.Rngs(2))

def coupled_loss(flow_net, temp_net, x, y, t, nu=0.01, kappa=0.01):
    flow = lambda x, y, t: flow_net(jnp.stack([x, y, t]))
    temp = lambda x, y, t: temp_net(jnp.stack([x, y, t]))[0]
    res = jax.vmap(lambda x, y, t: coupled_residuals(flow, temp, x, y, t, nu, kappa))(x, y, t)
    return jnp.mean(res ** 2)                    # add boundary and initial terms for a real problem

# Check the residuals on an exact solution (Taylor-Green vortex, uniform temperature) before training
def taylor_green(x, y, t, nu=0.01):
    decay = jnp.exp(-2 * nu * t)
    return jnp.stack([-jnp.cos(x) * jnp.sin(y) * decay, jnp.sin(x) * jnp.cos(y) * decay,
                      -(jnp.cos(2 * x) + jnp.cos(2 * y)) / 4 * decay ** 2])

exact_res = coupled_residuals(taylor_green, lambda x, y, t: 1.0 + 0.0 * x, 0.3, 0.7, 0.2, 0.01, 0.01)
assert jnp.max(jnp.abs(exact_res)) < 1e-12
```

## Transfer learning with frozen layers

Freeze by telling the optimizer and the gradient which parameters to use. Here only the output layer trains.

```python
source = MLP([2, 32, 32, 1], rngs=nnx.Rngs(0))   # train this on the source problem first
target = nnx.clone(source)

last = len(target.layers) - 1
head = nnx.All(nnx.Param, lambda path, value: tuple(path)[:2] == ("layers", last))
optimizer = nnx.Optimizer(target, optax.adam(1e-3), wrt=head)

@nnx.jit
def fine_tune_step(model, optimizer, batch):
    loss_fn = lambda m: sum(heat_losses(m, *batch).values())
    loss, grads = nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, head))(model)
    optimizer.update(model, grads)
    return loss

for step in range(100):
    fine_tune_step(target, optimizer, batch)
```

## Uncertainty Quantification

Monte Carlo dropout gives a cheap spread estimate. It is not a calibrated posterior; use an ensemble or a Bayesian
PINN when the interval matters.

```python
class PINNWithDropout(nnx.Module):
    def __init__(self, rate=0.1, *, rngs: nnx.Rngs):
        self.dense1 = nnx.Linear(2, 128, param_dtype=jnp.float64, rngs=rngs)
        self.dense2 = nnx.Linear(128, 128, param_dtype=jnp.float64, rngs=rngs)
        self.dense3 = nnx.Linear(128, 1, param_dtype=jnp.float64, rngs=rngs)
        self.dropout1 = nnx.Dropout(rate, rngs=rngs)
        self.dropout2 = nnx.Dropout(rate, rngs=rngs)

    def __call__(self, x, t, *, deterministic=True):
        h = jnp.tanh(self.dense1(jnp.stack([x, t], axis=-1)))
        h = self.dropout1(h, deterministic=deterministic)
        h = jnp.tanh(self.dense2(h))
        h = self.dropout2(h, deterministic=deterministic)
        return self.dense3(h)[..., 0]

def predict_with_uncertainty(model, x, t, n_samples=100):
    draws = jnp.stack([model(x, t, deterministic=False) for _ in range(n_samples)])
    return draws.mean(axis=0), draws.std(axis=0)

dropout_model = PINNWithDropout(rngs=nnx.Rngs(0, dropout=1))
x = jnp.linspace(0, 1, 50)
mean, std = predict_with_uncertainty(dropout_model, x, jnp.full_like(x, 0.5))
```
