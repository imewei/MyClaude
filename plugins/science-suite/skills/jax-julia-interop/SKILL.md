---
name: jax-julia-interop
disable-model-invocation: true
description: "Bridge JAX (Python) and Julia SciML ecosystems using PythonCall.jl and juliacall. Use when combining Julia continuation/DiffEq solvers with JAX vmap, calling Julia solvers from Python, or exchanging arrays between ecosystems."
---

# JAX-Julia Interop

Bridge JAX Python and Julia SciML ecosystems for hybrid scientific computing workflows.

---

## Expert Agents

- **jax-pro** (`${CLAUDE_PLUGIN_ROOT}/agents/jax-pro.md`): JAX optimization, JIT compilation, vmap/pmap transformations
- **julia-pro** (`${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`): Julia SciML, DifferentialEquations.jl, BifurcationKit.jl continuation

---

## Setup

### Python to Julia (juliacall)

```bash
uv add juliacall
# Reuse an existing Julia project. Set both variables together, before `import juliacall`;
# the project must already contain a PythonCall version matching juliacall.
export PYTHON_JULIACALL_EXE="$(julia -e 'print(joinpath(Sys.BINDIR, "julia"))')"
export PYTHON_JULIACALL_PROJECT="/path/to/your/julia/project"   # holds your packages and PythonCall
```

```python
from juliacall import Main as jl

jl.seval("using OrdinaryDiffEq")
jl.seval("decay(u, p, t) = -p .* u")

# Call Julia functions from Python
sol = jl.seval("solve(ODEProblem(decay, [1.0], (0.0, 1.0), 2.0), Tsit5(); reltol=1e-10, abstol=1e-12)")
```

### Julia to Python (PythonCall.jl)

```julia
# Use the uv environment instead of CondaPkg. Set both before `using PythonCall`.
ENV["JULIA_CONDAPKG_BACKEND"] = "Null"
ENV["JULIA_PYTHONCALL_EXE"] = abspath(".venv/bin/python")

using PythonCall

jax = pyimport("jax")
jax.config.update("jax_enable_x64", true)    # before any array is created
jnp = pyimport("jax.numpy")

# Call JAX functions from Julia
x = jnp.linspace(0, 1, 1000)
y = jnp.sin(x)
```

### Environment Management

Give each Python environment one owner. When Python drives, `uv` owns it (above). Only when Julia owns the
Python environment, use **CondaPkg.jl**:

```julia
using CondaPkg
CondaPkg.add("jax")
CondaPkg.add("jaxlib")
CondaPkg.add_pip("diffrax")
```

`CondaPkg.toml` records version constraints, not a lockfile; pin with `==` where results must reproduce.

---

## Array Exchange

### Zero-Copy Sharing

NumPy arrays share memory with Julia via `PythonCall.PyArray`:

```julia
using PythonCall
np = pyimport("numpy")

# Zero-copy: Julia and Python see the same memory
py_arr = np.zeros(1000)
jl_arr = PyArray(py_arr)    # a view: shares memory
```

### JAX Arrays Require Copy

JAX arrays live on device (GPU/TPU) and must be transferred to host first:

```python
import numpy as np
import jax
import jax.numpy as jnp
from juliacall import Main as jl

jax.config.update("jax_enable_x64", True)

# JAX -> NumPy -> Julia (requires copy)
x_jax = jnp.ones((100, 100))
x_np = np.asarray(x_jax)          # device-to-host transfer
jl.f(x_np)                        # `f` defined in Julia Main, e.g. with jl.seval

# Julia -> JAX (requires copy)
result_np = np.array(jl.g())
result_jax = jnp.array(result_np)  # host-to-device transfer
```

### Type Mapping

| Python | Julia | Notes |
|--------|-------|-------|
| `float` | `Float64` | Direct conversion |
| `np.float32` | `Float32` | Direct conversion; widen to `Float64` before computing |
| `np.ndarray` | `Matrix{Float64}` | Zero-copy via PyArray |
| `jnp.array` | Requires `np.asarray` | Device-to-host copy needed |
| `dict` | `Dict` | Recursive conversion |

---

## Workflow Patterns

### Pattern 1: Julia Critical Points + JAX Dense Sweep

Julia locates where a branch loses stability, then JAX vmap sweeps densely around each point. This handles
the trivial branch only; to follow branches use BifurcationKit.jl (see `bifurcation-analysis`).

```python
from juliacall import Main as jl
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)  # before any array is created

# Step 1: Julia finds where the largest Jacobian eigenvalue at u = 0 crosses zero
jl.seval("""
using ForwardDiff, LinearAlgebra

rhs(u, mu) = [mu*u[1] - u[1]^3, -u[2]]
lead(mu) = maximum(real, eigvals(ForwardDiff.jacobian(u -> rhs(u, mu), [0.0, 0.0])))

function crossing(lo, hi; tol=1e-12)
    lead(lo) * lead(hi) < 0 || error("no sign change on [lo, hi]")
    while hi - lo > tol
        mid = (lo + hi) / 2
        lead(lo) * lead(mid) <= 0 ? (hi = mid) : (lo = mid)
    end
    return (lo + hi) / 2
end
""")

critical_params = np.array([jl.crossing(-1.0, 2.0)])

# Step 2: JAX dense sweep around each critical point
@jax.jit
def simulate(mu):
    x = jnp.array([0.1, 1.0])  # nonzero start (x=0 is a fixed point for every mu); x0 > 0 samples only the positive branch, start from -0.1 as well to recover the negative one
    step = lambda x, _: (x + 0.01 * jnp.array([mu * x[0] - x[0]**3, -x[1]]), None)
    return jax.lax.scan(step, x, length=1000)[0]  # a Python loop here would be unrolled and take minutes to compile

# Dense sweep: 1000 points around each bifurcation
for mu_c in critical_params:
    mu_range = jnp.linspace(mu_c - 0.1, mu_c + 0.1, 1000)
    results = jax.vmap(simulate)(mu_range)  # GPU-parallel
    # Caution: these are fixed-time (t = 10) transients, not equilibria; near mu = 0 or mu < 0 they decay slowly and can look like a positive branch. Check the residual |mu*x - x^3| before plotting branch values.
```

### Pattern 2: JAX GPU Simulation + Julia Dynamical Analysis

JAX runs large-scale GPU simulation, then Julia DynamicalSystems.jl analyzes trajectories.

```python
import jax
import jax.numpy as jnp
import numpy as np
from juliacall import Main as jl

jax.config.update("jax_enable_x64", True)  # before any array is created

# Step 1: JAX GPU simulation (coupled oscillator network)
@jax.jit
def simulate_network(key, N=1000, T=10000):
    def step(x, _):
        coupling = jnp.mean(jnp.sin(x[:, None] - x[None, :]), axis=1)
        x = x + 0.01 * (-jnp.sin(x) + 0.5 * coupling)
        return x, x

    return jax.lax.scan(step, jax.random.normal(key, (N,)), length=T)[1]

traj = simulate_network(jax.random.PRNGKey(42))
traj_np = np.asarray(traj)  # device-to-host

# Step 2: Julia dynamical analysis
jl.seval("using DynamicalSystems")
jl.traj = traj_np

lyapunov_exp = float(jl.seval("""
function network_step!(xnew, x, p, n)  # same update rule as the JAX simulation (dt = 0.01); in place, as large states need
    s, c = sum(sin, x) / length(x), sum(cos, x) / length(x)  # mean_j sin(x_i - x_j) = sin(x_i) * c - cos(x_i) * s
    @. xnew = x + 0.01 * (-sin(x) + 0.5 * (sin(x) * c - cos(x) * s))
    return nothing
end
ds = DeterministicIteratedMap(network_step!, Vector(traj[1, :]), nothing)
lyapunov(ds, 10000)  # per map iteration; divide by dt = 0.01 for a rate per simulation-time unit
"""))

corr_dim = float(jl.seval("""
grassberger_proccacia_dim(StateSpaceSet(traj[:, 1:3]))  # rows are time points; 3 of the N coordinates. This network settles to a fixed point, so D_c ≈ 0
"""))
```

### Pattern 3: Julia Symbolic Model + JAX GPU Training

Julia ModelingToolkit defines a symbolic model; its equations are transcribed by hand into a JAX function (no automatic MTK-to-JAX export here), and JAX trains on GPU.

```julia
# Step 1: Julia - symbolic model definition
using ModelingToolkit

@independent_variables t
@variables x(t) y(t)
@parameters alpha beta gamma delta
D = Differential(t)

eqs = [
    D(x) ~ alpha*x - beta*x*y,
    D(y) ~ delta*x*y - gamma*y
]

# Python side transcribes `eqs` (parameter order: alpha, beta, gamma, delta);
# keep the two in sync, e.g. by printing `equations(sys)` after structural simplification.
```

```python
# Step 2: JAX - GPU training with exported equations
import jax
import jax.numpy as jnp
from jax import grad, jit
import optax
import diffrax

jax.config.update("jax_enable_x64", True)  # before any array is created

def solve_ode(f, y0, ts, params):
    term = diffrax.ODETerm(lambda t, y, p: f(y, t, p))
    sol = diffrax.diffeqsolve(term, diffrax.Tsit5(), ts[0], ts[-1], dt0=0.01,
                              y0=y0, args=params, saveat=diffrax.SaveAt(ts=ts))
    return sol.ys

# t_data: (T,) observation times; observations: (T, 2) measured [x, y]

def lotka_volterra(state, t, params):
    x, y = state
    alpha, beta, gamma, delta = params
    dxdt = alpha * x - beta * x * y
    dydt = delta * x * y - gamma * y
    return jnp.array([dxdt, dydt])

@jit
def loss_fn(params, data_t, data_obs):
    pred = solve_ode(lotka_volterra, data_obs[0], data_t, params)
    return jnp.mean((pred - data_obs) ** 2)

grad_fn = jit(grad(loss_fn))
optimizer = optax.adam(1e-3)

# Train on GPU
params = jnp.array([1.0, 0.1, 0.1, 0.1])
opt_state = optimizer.init(params)
for step in range(5000):
    grads = grad_fn(params, t_data, observations)
    updates, opt_state = optimizer.update(grads, opt_state)
    params = optax.apply_updates(params, updates)
```

---

## Performance Gotchas

| Issue | Cause | Mitigation |
|-------|-------|------------|
| Slow first call | Julia JIT warmup (~30-60s) | Precompile with `PackageCompiler.jl`, or call once before timing |
| Memory doubling | JAX arrays require copy to host | Batch transfers; avoid per-element copies |
| GIL blocking | Julia calls hold Python GIL | Use `@spawn` in Julia for long computations |
| Float32 vs Float64 mismatch | JAX defaults to float32, Julia to Float64 | Enable x64 first (`jax.config.update("jax_enable_x64", True)`; without it `dtype=jnp.float64` is truncated to float32 with a warning), then set dtypes at boundaries: `jnp.array(x, dtype=jnp.float64)` |
| CondaPkg vs uv conflicts | Two managers for one Python | One owner per environment: `uv` when Python drives, CondaPkg only when Julia owns it |

---

## Ecosystem Selection Guide

| Task | Best Ecosystem | Reason |
|------|---------------|--------|
| Bifurcation continuation | Julia (BifurcationKit.jl) | Mature continuation algorithms, deflation |
| Lyapunov spectrum | Julia (DynamicalSystems.jl) | Purpose-built, validated implementations |
| Parameter sweep >10K points | JAX (vmap) | GPU-parallel vectorization |
| Network simulation >1K nodes | JAX (jit + vmap) | GPU memory and SIMD parallelism |
| Equation discovery | Julia (DataDrivenDiffEq.jl) | SINDy, symbolic regression integration |
| Neural ODE | Both | Diffrax (JAX) or DiffEqFlux.jl (Julia) |
| Symbolic manipulation | Julia (ModelingToolkit.jl) | Symbolic-numeric compilation pipeline |

## Checklist

- [ ] Verify Julia JIT warmup is complete before benchmarking interop performance
- [ ] Confirm JAX arrays are converted to NumPy (`np.asarray`) before passing to Julia (device-to-host copy)
- [ ] Enable JAX x64 and check that both sides are 64-bit at boundaries: JAX defaults to float32, Julia to Float64
- [ ] Ensure each Python environment has one owner (`uv.lock`, or CondaPkg when Julia owns it)
- [ ] Validate zero-copy NumPy-Julia array sharing via `PythonCall.PyArray`
- [ ] Test that batch transfers minimize per-element copy overhead for large arrays
- [ ] Verify `juliacall` and `PythonCall.jl` versions are compatible
- [ ] Confirm GIL is not blocking during long Julia computations (use `@spawn` if needed)
- [ ] Validate end-to-end workflow produces identical results when run purely in one language
