# BAR and Jarzynski free-energy estimators

Moved out of `SKILL.md` to keep it lean. Open when estimating a free-energy difference from forward and reverse
nonequilibrium work samples (single-molecule pulling, switching simulations, alchemical ladders).

## Computing Jarzynski free energies from non-eq work data

The Jarzynski equality `⟨exp(-βW)⟩ = exp(-βΔF)` suffers from catastrophic sample noise — the exponential is dominated by rare low-work trajectories. Use Bennett-Acceptance-Ratio (BAR) or the symmetric Crooks estimator instead of naive exponential averaging.

```python
import numpy as np
from scipy.optimize import brentq

def jarzynski_naive(W_fwd, beta):
    """Biased small-sample estimator. Use only for validation on large N."""
    return -np.log(np.mean(np.exp(-beta * W_fwd))) / beta

def crooks_bar(W_fwd, W_rev, beta):
    """
    Bennett Acceptance Ratio — statistically optimal free-energy estimator
    from forward and reverse work distributions.
        W_fwd: work values from forward protocol (shape Nf)
        W_rev: work values from reverse protocol (shape Nr)
    Solves Crooks' fixed-point equation for ΔF.
    """
    M = np.log(len(W_fwd) / len(W_rev))
    def lhs(dF):
        return (
            np.sum(1 / (1 + np.exp(M + beta * (W_fwd - dF))))
            - np.sum(1 / (1 + np.exp(-M + beta * (W_rev + dF))))
        )
    pad = (10 + abs(M)) / beta  # bracket from both work sets; lhs changes sign across it
    return brentq(lhs, min(W_fwd.min(), -W_rev.max()) - pad, max(W_fwd.max(), -W_rev.min()) + pad)


# Self-check on Gaussian work distributions with known ΔF (Crooks: <W_F> = ΔF + βσ²/2, <W_R> = -ΔF + βσ²/2)
rng = np.random.default_rng(7)
beta, dF_true, sigma, n = 1.0, 1.5, 2.0, 2000
W_f = rng.normal(dF_true + beta * sigma**2 / 2, sigma, n)
W_r = rng.normal(-dF_true + beta * sigma**2 / 2, sigma, n)
print(f"dF true {dF_true:.3f}  BAR {crooks_bar(W_f, W_r, beta):.3f}  naive Jarzynski {jarzynski_naive(W_f, beta):.3f}")
```

Use BAR in single-molecule pulling experiments (optical trap, AFM) and in alchemical free-energy calculations (`alchemlyb` — Python ecosystem wrapper around BAR / MBAR).

## Worked example — BAR from Langevin work samples

| Situation | Estimator |
|-----------|-----------|
| Forward-only work samples | Naive Jarzynski (validation only) |
| Forward + reverse, two states | **BAR** (optimal two-state) |
| Multiple states (alchemical ladder) | **MBAR** (multistate) |

Generate forward/reverse work samples using the `stochastic-dynamics` Langevin pattern with `jax.vmap` over N replicas. Accumulate `W = ∫ (∂H/∂λ) dλ` along a linear λ schedule.

### BAR with pymbar

```python
# illustrative, not run (needs pymbar)
from pymbar.other_estimators import bar
result = bar(W_F / kT, W_R / kT, compute_uncertainty=True,
             method="self-consistent-iteration")
dF     = result["Delta_f"]  * kT
dF_err = result["dDelta_f"] * kT
```

For multiple states, use `pymbar.MBAR(u_kn, N_k).compute_free_energy_differences()`. Production MD: use `alchemlyb` wrapper for LAMMPS/GROMACS/NAMD/AMBER/OpenMM output. See `advanced-simulations`.

The numpy/scipy block above is seeded (seed 7) and prints `dF true 1.500  BAR 1.461  naive Jarzynski 1.634`; over 200 other seeds BAR gave 1.501 with a standard deviation of 0.034, so a single run is within about 0.07 of the truth; the naive estimator is the biased one. The `pymbar` block is an unrun template. Validate any estimator on a case with known `ΔF` such as the dragged-trap example in `dissipation-and-fluctuation-relations.md`.
