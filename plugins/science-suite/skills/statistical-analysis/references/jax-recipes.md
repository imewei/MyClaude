# JAX recipes

Run with `uv run --with jax --with numpyro --with scipy python analysis.py`. Set float64 before creating any array:
`jax.config.update("jax_enable_x64", True)`, or `numpyro.enable_x64()`.

## Specimens with repeated readings, as a hierarchical model

Use it when the contrast of specimen means is not enough: few specimens with usable prior knowledge, unequal numbers of
readings, or a further level such as batch. Checked against the Welch interval on 4 + 4 specimens: 1.24 to 1.58 here,
1.25 to 1.57 there.

```python
import jax, jax.numpy as jnp, numpy as np, numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

numpyro.enable_x64()

# One entry per reading: group, label, modulus. Build the indices here: JAX does not report an index that is out of range.
code = {"control": 0, "treated": 1}
names, specimen = np.unique([f"{g}|{s}" for g, s in zip(group, label, strict=True)], return_inverse=True)
group_of = np.array([code[n.split("|")[0]] for n in names])
modulus = np.asarray(modulus, dtype=np.float64)
if any(str(s).strip().lower() in {"", "na", "n/a", "nan", "null", "none"} for s in label):
    raise ValueError("some specimen labels are missing: they would merge into one specimen")
if set(group) != set(code) or modulus.shape != specimen.shape or not ((modulus > 0) & np.isfinite(modulus)).all():
    raise ValueError("need readings from both groups, and one positive, finite modulus per reading")

def model(group_of, specimen, y=None):                       # group_of: group index of each specimen
    mu = numpyro.sample("mu", dist.Normal(3.0, 1.0).expand([2]))         # ln modulus; centre on what is known
    sd_specimen = numpyro.sample("sd_specimen", dist.HalfNormal(0.3))    # about 30 % scatter is plausible
    sd_reading = numpyro.sample("sd_reading", dist.HalfNormal(0.1))
    z = numpyro.sample("z", dist.Normal().expand([len(group_of)]))       # non-centred: few specimens
    level = mu[group_of] + sd_specimen * z
    numpyro.sample("y", dist.Normal(level[specimen], sd_reading), obs=y)

mcmc = MCMC(NUTS(model, target_accept_prob=0.95), num_warmup=1000, num_samples=2000, num_chains=4,
            chain_method="vectorized")
mcmc.run(jax.random.key(0), group_of, specimen, jnp.log(modulus))
mcmc.print_summary()                                          # r_hat below 1.01, n_eff in the hundreds, no divergences
d = mcmc.get_samples()["mu"] @ jnp.array([-1.0, 1.0])
print("ratio", jnp.exp(jnp.quantile(d, jnp.array([0.025, 0.5, 0.975]))), "P(within a factor of 1.1)", (jnp.abs(d) < jnp.log(1.1)).mean())
```

The model is for **separate** specimens in the two groups. If the same specimen was measured under both conditions, build
`specimen` from the label alone, pass the group of each *reading*, and use `mu[group_of_reading] + sd_specimen * z[specimen]`.
That assumes that the effect is the same in every specimen; `compare --paired` does not.

For batches, add `sd_batch * b[batch_of]` to `level`, with `sd_batch` and `b` like `sd_specimen` and `z`, and the batch index
of each specimen in `batch_of`. Without that term, specimens of one batch count as independent.

With few specimens the prior on `sd_specimen` matters: halve and double it, and report how far the interval moves.
Few divergences still need a look; raise `target_accept_prob` first. Diagnostics: `science-suite:bayesian-inference`.

## Regression with errors that do not assume equal scatter (HC3)

```python
def ols_hc3(X, y):                                            # X includes the column of ones
    X, y = jnp.asarray(X, dtype=jnp.float64), jnp.asarray(y, dtype=jnp.float64)
    if X.ndim != 2 or y.shape != X.shape[:1]:
        raise ValueError("X must have one row per value of y, and y one dimension")
    if not (jnp.isfinite(X).all() and jnp.isfinite(y).all()):
        raise ValueError("missing or infinite values: remove those rows first")
    q, r = jnp.linalg.qr(X)
    leverage = (q**2).sum(1)
    if jnp.linalg.cond(r) > 1e10 or leverage.max() > 1 - 1e-9:
        raise ValueError("collinear columns, or a point that alone fixes a coefficient: HC3 is undefined")
    solve = lambda b: jax.scipy.linalg.solve_triangular(r, b)
    beta = solve(q.T @ y)
    parts = solve((q * ((y - X @ beta) / (1 - leverage))[:, None]).T)
    return beta, jnp.sqrt((parts**2).sum(1))
```

HC3 handles unequal scatter. It does not handle repeated readings of one unit, or a curve fitted with a line.

## Power for a design the script does not cover

Simulate the experiment, analyze each simulated data set exactly as planned, and count how often it succeeds.

```python
import jax, jax.numpy as jnp, scipy.stats
jax.config.update("jax_enable_x64", True)

n = 9                                                          # units per group

def one(key):
    k1, k2 = jax.random.split(key)
    a = jnp.exp(0.3 * jax.random.normal(k1, (n,)))             # write the scatter you expect
    b = 1.3 * jnp.exp(0.3 * jax.random.normal(k2, (n,)))
    return jnp.log(a), jnp.log(b)                              # the scale of the planned analysis

a, b = jax.vmap(one)(jax.random.split(jax.random.key(0), 20_000))
power = (scipy.stats.ttest_ind(b, a, axis=1, equal_var=False).pvalue < 0.05).mean()
```

The uncertainty of a simulated power is √(p(1−p)/sims): 0.003 for 20 000 runs at 0.8.
