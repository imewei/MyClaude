# Effect Handlers Guide

NumPyro effect handlers for model surgery and advanced inference patterns.

## Core Handlers

### seed (Control Randomness)
```python
import jax
from numpyro.handlers import seed

jax.config.update("jax_enable_x64", True)

with seed(rng_seed=42):
    samples = model(x, y)  # Reproducible
```
**Use**: Debugging, reproducible sampling

### substitute (Fix Parameter Values)
```python
import jax
from numpyro.handlers import substitute

jax.config.update("jax_enable_x64", True)

# Fix alpha=5, sample rest
with substitute(data={'alpha': 5.0}):
    trace = numpyro.handlers.trace(numpyro.handlers.seed(model, rng_seed=0)).get_trace(x, y)
```
**Use**: Sensitivity analysis, conditional sampling

### condition (Observe Latent Variables)
```python
import jax
from numpyro.handlers import condition

jax.config.update("jax_enable_x64", True)

# Condition on latent z
with condition(data={'z': z_observed}):
    posterior_pred = Predictive(model, posterior_samples)(rng_key, x)
```
**Use**: Counterfactual inference, what-if analysis

### trace (Inspect Execution)
```python
import jax
from numpyro.handlers import trace

jax.config.update("jax_enable_x64", True)

trace_data = trace(numpyro.handlers.seed(model, rng_seed=0)).get_trace(x, y)
for name, site in trace_data.items():
    if site['type'] == 'sample':
        print(f"{name}: {site['fn']}, shape: {site['value'].shape}")
```
**Use**: Debugging, understanding model structure

### reparam (Reparameterization)
```python
import jax
from numpyro.handlers import reparam
from numpyro.infer import MCMC, NUTS
from numpyro.infer.reparam import LocScaleReparam

jax.config.update("jax_enable_x64", True)

# Auto-reparameterize location-scale distributions
nuts = NUTS(reparam(model, config={'theta': LocScaleReparam(0)}))  # wrap the model, not mcmc.run; 0 = non-centered
mcmc = MCMC(nuts, num_warmup=1000, num_samples=2000)
mcmc.run(rng_key, x, y)
```
**Use**: Fixing divergences, improving posterior geometry

## Reparameterization Strategies

### LocScaleReparam (Non-Centered)
Transforms `X ~ Normal(loc, scale)` to `X = loc + scale * Z, Z ~ Normal(0, 1)`

```python
# BEFORE (centered - may diverge)
theta = numpyro.sample('theta', dist.Normal(mu, sigma))

# AFTER (auto non-centered; without the 0, `centered` is a parameter that MCMC never optimizes)
with reparam(config={'theta': LocScaleReparam(0)}):
    theta = numpyro.sample('theta', dist.Normal(mu, sigma))
```

### Manual Reparameterization
```python
# Non-centered hierarchical model
def noncentered():
    mu = numpyro.sample('mu', dist.Normal(0, 10))
    sigma = numpyro.sample('sigma', dist.HalfNormal(5))

    # Sample standard normal
    z = numpyro.sample('z', dist.Normal(0, 1))

    # Transform (not sampled, computed)
    theta = numpyro.deterministic('theta', mu + sigma * z)
```

## Handler Composition

Handlers can be composed (nested):

```python
import jax
from numpyro.handlers import seed, substitute, trace

jax.config.update("jax_enable_x64", True)

# Fix alpha, set seed, trace execution
with seed(rng_seed=42):
    with substitute(data={'alpha': 5.0}):
        trace_data = trace(model).get_trace(x, y)
```

## Advanced Patterns

### Predictive with Counterfactuals
```python
# What if we intervene on variable z?
z_counterfactual = jnp.array([...])

with condition(data={'z': z_counterfactual}):
    counterfactual_pred = Predictive(model, posterior_samples)(rng_key, x)

# Compare factual vs counterfactual
y_factual = posterior_pred['obs']
y_counterfactual = counterfactual_pred['obs']
treatment_effect = y_counterfactual.mean() - y_factual.mean()
```

### Model Surgery (Fix Some, Sample Others)
```python
# Fix problematic parameters, sample rest
fixed_params = {'sigma': 1.0, 'beta_0': 0.0}

# condition, not substitute: NUTS would still sample a substituted site
mcmc = MCMC(NUTS(condition(model, data=fixed_params)), num_warmup=1000, num_samples=2000)
mcmc.run(rng_key, x, y)

# Only alpha, beta_1, ... are sampled
```

### Debugging Non-Convergence
```python
# Check which parameters cause issues
tr = trace(numpyro.handlers.seed(model, rng_seed=0)).get_trace(x, y)

for name, site in tr.items():
    if site['type'] == 'sample':
        val = site['value']
        if jnp.any(jnp.isnan(val)) or jnp.any(jnp.isinf(val)):
            print(f"NaN/Inf in {name}: {val}")
```

---

**Common use cases**:
- **Divergences** → `reparam` with `LocScaleReparam`
- **Reproducibility** → `seed`
- **Sensitivity** → `substitute` with different values
- **Counterfactuals** → `condition` on interventions
- **Debugging** → `trace` to inspect execution
