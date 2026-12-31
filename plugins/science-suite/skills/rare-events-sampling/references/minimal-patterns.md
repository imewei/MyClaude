# Minimal patterns: OpenPathSampling two-state TPS and JAX cloning for SCGF

Moved out of `SKILL.md` to keep it lean. Both blocks are unrun templates; check the installed `openpathsampling` API
version and supply your own engine, topology and observable.

## Minimal pattern — OPS two-state TPS

```python
# illustrative, not run
import openpathsampling as paths
from openpathsampling.engines import openmm as ops_openmm

# Define the state volumes A and B via a collective variable
cv  = paths.MDTrajFunctionCV("q", md_q_function, topology)
A   = paths.CVDefinedVolume(cv, -1e6, 0.0)    # reactant basin
B   = paths.CVDefinedVolume(cv,  1.0, 1e6)    # product basin

# Wrap an engine (OpenMM / LAMMPS / GROMACS) via OPS's engine adapter
engine = ops_openmm.Engine(topology, system, integrator)
engine.initialized = True

# Build the TPS network + move scheme
network = paths.TPSNetwork(initial_states=A, final_states=B)
scheme  = paths.OneWayShootingMoveScheme(network=network, engine=engine)

# Run Metropolis in trajectory space
storage = paths.Storage("tps.nc", mode="w")
# An initial reactive trajectory (A -> B) is required, e.g. from high-T MD or steered MD
# (`initial_trajectory` is a paths.Trajectory you supply)
initial_conditions = scheme.initial_conditions_from_trajectories(initial_trajectory)
sampler = paths.PathSampling(storage=storage, move_scheme=scheme, sample_set=initial_conditions)
sampler.run(5000)                              # 5000 Metropolis steps in path space
```

## Minimal pattern — JAX cloning for SCGF

```python
# illustrative, not run
import jax, jax.numpy as jnp, jax.random as jr

jax.config.update("jax_enable_x64", True)

def simulate_one(step_fn, x0, n_steps, key):
    keys = jr.split(key, n_steps)
    return jax.lax.scan(step_fn, x0, keys)

def cloning_step(key, replicas, s, observable):
    # `key`: a fresh PRNG key per call (e.g. jr.split in the caller's loop)
    # `observable` returns the increment of A over the segment just simulated; replicas enter with equal weights (resampled every step)
    log_w = s * jax.vmap(observable)(replicas)
    w = jnp.exp(log_w - log_w.max())
    w /= w.sum()
    # Resample (multinomial cloning)
    n = replicas.shape[0]
    idx = jr.choice(key, n, shape=(n,), p=w, replace=True)
    log_branch = jax.scipy.special.logsumexp(log_w) - jnp.log(n)   # log of mean(exp(log_w)), stable
    return replicas[idx], log_branch                               # branching factor contributes to λ(s)
```

Accumulate the branching-factor logs to estimate `λ(s) = lim_{T→∞} (1/T) log⟨exp(s · A_T)⟩` (check convergence with `T` and with population size), then Legendre-transform to recover the rate function `I(a)`.
