---
name: non-equilibrium-theory
disable-model-invocation: true
description: Apply non-equilibrium thermodynamics including fluctuation theorems, entropy production, linear response, and FDT violation (effective temperature). Use when modeling irreversible processes, estimating dissipation and entropy production in driven or aging soft networks (oscillatory shear, training cycles), computing Jarzynski/Crooks free energies, choosing Green-Kubo versus nonequilibrium (NEMD, LAOS) measurement, or deriving transport coefficients. SDE and memory-kernel numerics go to stochastic-dynamics; bond-exchange rare events to rare-events-sampling; aging phenomenology to glass-and-collective-dynamics.
---

# Non-Equilibrium Theory

Theoretical frameworks for systems far from thermal equilibrium.

## Expert Agent

For non-equilibrium thermodynamics, fluctuation theorems, and active matter theory, delegate to the expert agent:

- **`statistical-physicist`**: Unified specialist for Non-Equilibrium Physics.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`
  - *Capabilities*: Jarzynski equality analysis, entropy production quantification, and linear response theory.

## Core Theorems

| Theorem | Formula | Application |
|---------|---------|-------------|
| Entropy Production | σ = Σ J_i X_i ≥ 0 | Quantify irreversibility |
| Crooks | P_F(W)/P_R(-W) = exp(β(W-ΔF)) | Work distributions |
| Jarzynski | ⟨exp(-βW)⟩ = exp(-βΔF) | Free energy from non-eq |
| FDT | R_AB(t) = −β d/dt⟨A(t)B(0)⟩, t>0, H = H₀ − f(t)B | Response from fluctuations |
| Onsager | L_ij = L_ji | Transport symmetry |

**Estimating Jarzynski numerically.** `⟨exp(-βW)⟩` is dominated by the rare small-work
trajectories, so the naive average underflows once `βW` is more than a few tens. Evaluate it in
log space instead:

```python
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

def jarzynski_free_energy(work_samples, kT):
    """ΔF = -kT ln⟨exp(-βW)⟩, evaluated stably; work_samples and kT in the same energy unit."""
    beta = 1.0 / kT
    log_avg = jax.scipy.special.logsumexp(-beta * work_samples) - jnp.log(len(work_samples))
    return -log_avg / beta
```

The estimator stays biased when the work distribution is poorly sampled in its low-work tail —
log-sum-exp fixes the arithmetic, not the sampling. Check convergence against Crooks or BAR,
which use both directions and are better conditioned.

## Linear Response Theory

**Response function** (classical, H = H₀ − f(t)B, ⟨A(t)⟩ − ⟨A⟩₀ = ∫R_AB(t−s)f(s)ds):
```text
R_AB(t) = −β d/dt ⟨A(t)B(0)⟩  (t>0),     χ_AB(ω) = ∫₀^∞ R_AB(t) e^(iωt) dt = β[C_AB(0) + iω ∫₀^∞ e^(iωt) C_AB(t) dt]
χ''_AB(ω) = (βω/2) S_AB(ω),   S_AB(ω) = ∫_{−∞}^{∞} e^(iωt) C_AB(t) dt        (C_AB(∞) = 0; A = B or time-reversal-even pair)
```

**Kubo formula (conductivity)**, one Cartesian component, j the current density (total current J = Vj):
```text
σ = βV ∫₀^∞ ⟨j_x(t) j_x(0)⟩ dt = (β/V) ∫₀^∞ ⟨J_x(t) J_x(0)⟩ dt
```

## Entropy Production

```text
σ = Σ J_i X_i ≥ 0
```

| Symbol | Meaning |
|--------|---------|
| J_i | Thermodynamic fluxes (heat, particle, charge) |
| X_i | Thermodynamic forces (gradients) |
| σ > 0 | Irreversibility, arrow of time |

## Fluctuation Theorems

### Jarzynski Equality

Extract free energy from non-equilibrium measurements:
- Single-molecule pulling
- Molecular motors
- Nanoscale energy conversion

### FDT Violations

| Observation | Interpretation |
|-------------|----------------|
| T_eff > T | Non-equilibrium driving |
| R ≠ −β dC/dt | Active matter, aging; slope of χ vs C is −1/T_eff |

## Applications

| Application | Principle |
|-------------|-----------|
| Molecular motors | Extract work from ATP hydrolysis |
| Energy harvesting | Brownian ratchets, Landauer bound |
| Active matter | Compute entropy production |
| Self-assembly | Balance driving vs dissipation |
| Dissipative structures | Turing patterns, convection rolls |

## Computing Jarzynski free energies from non-eq work data

Naive exponential averaging of `⟨exp(-βW)⟩` is dominated by rare low-work trajectories. Use BAR (forward and
reverse work, optimal for two states) or MBAR (multistate), e.g. through `pymbar` or `alchemlyb` for LAMMPS/GROMACS/
NAMD/AMBER/OpenMM output (see `advanced-simulations`). Forward-only samples: log-sum-exp estimator above, validation
only. `references/bar-free-energy-estimators.md` holds the BAR fixed-point solver (`scipy.optimize.brentq`) and the
`pymbar` calls.

## Entropy production from trajectories

The **medium entropy production** (heat dissipated into the bath, in units of k_B) along a single trajectory `x(t)` under overdamped Langevin dynamics with drift `μF` and noise `ξ` is

```text
σ_med[x] = β ∫ F(x) ∘ dx      (Stratonovich)
```

The total entropy production is `σ_tot = σ_med + Δs_sys`, with `Δs_sys = −ln p(x_T, T) + ln p(x_0, 0)`; the code below computes only `σ_med`.

Discretized on a trajectory (after simulating with `stochastic-dynamics`):

```python
def entropy_production(trajectory, force_fn, beta):
    """
    Per-step Stratonovich medium entropy production increments (excludes Δs_sys);
    sum over axis 0 for the trajectory total.
    trajectory: shape (T, d)
    force_fn:   vectorised callable, positions of shape (N, d) -> forces of shape (N, d)
    """
    F_mid = 0.5 * (force_fn(trajectory[:-1]) + force_fn(trajectory[1:]))
    dx = trajectory[1:] - trajectory[:-1]
    return beta * np.sum(F_mid * dx, axis=-1)
```

For active-matter systems, a nonzero mean steady-state rate of `σ` signals broken detailed balance; its value depends on how propulsion is treated under time reversal (a passive particle also has `σ_med = −β ΔU` along a path, with zero mean rate). See the `active-matter` skill for the full active-Brownian / run-and-tumble pattern.

## Large-deviation theory & avalanche statistics

For rare events in driven systems — avalanches in sandpile / depinning models, intermittency in glassy dynamics, extreme values in active matter — the relevant framework is large-deviation theory (LDT): the probability of an atypical trajectory scales as `P(x_T → a) ~ exp(-T · I(a))` where `I` is the rate function.

| Method | Role |
|--------|------|
| **Cloning algorithm** | Population Monte Carlo for rare-event rate functions. Hand-rolled on `jax.vmap` replicas (Python) or on a plain vector of walkers (Julia); no maintained package is assumed here |
| **Scaled Cumulant Generating Function (SCGF)** | `λ(k) = lim_T (1/T) log⟨exp(k · A_T)⟩` — fit from trajectory ensembles; Legendre-transform to `I(a)` |
| **Giardinà-Kurchan-Lecomte-Tailleur cloning** | Canonical scheme for computing SCGF; biased dynamics + resampling |
| **Tilted generator / Doob transform** | Exact optimal bias for rare events; numerical via the principal eigenpair of the tilted operator (the Doob bias function is the backward operator's right eigenfunction, i.e. the LEFT eigenvector of the discretized forward L†_tilted; its right eigenvector is the tilted density, not the bias) — the machinery is the same as the Fokker-Planck stationary eigenproblem in `stochastic-dynamics` (discretize L†_tilted, solve `eigs` for the eigenvalue with the largest real part, which gives the SCGF). Use `scipy.sparse.linalg.eigs` / `slepc4py` in Python, `KrylovKit.jl` / `ArnoldiMethod.jl` in Julia |

For **avalanche size / duration distributions** in self-organized-criticality models (BTW sandpile, Manna, Oslo rice-pile), the observables are the exponents `τ` (avalanche size), `α` (duration), and the avalanche-shape collapse: with `⟨S⟩ ∼ T^γ` for avalanches of duration `T`, the mean shape collapses as `⟨s(t, T)⟩ / T^(γ−1)` against `t/T`. Fit exponents by maximum likelihood (continuous: `α̂ = 1 + n / Σ ln(x_i/x_min)`), not least squares on log-log plots: `powerlaw` (Alstott et al.) in Python, a direct estimator in Julia. `ewstools` is an early-warning-signals toolbox, not a power-law fitter.

```python
import powerlaw                                   # pip install powerlaw
fit = powerlaw.Fit(avalanche_sizes, discrete=True)
print(fit.alpha, fit.xmin)                        # exponent and cutoff
R, p = fit.distribution_compare("power_law", "lognormal")
```

See `rare-events-sampling` for rare-event sampler machinery (WESTPA, OpenPathSampling) and `chaos-attractors` for dynamical-systems indicators (Lyapunov, DFA) that complement avalanche statistics.

## Dissipation in driven soft networks

For a network under periodic strain γ = γ₀ sin ωt in an isothermal bath, the energy absorbed per unit volume per
cycle is w = ∮σ dγ = π γ₀² G''₁ (only the fundamental of the stress contributes, also beyond linear response).
In the periodic steady state the thermostat receives Q = V·w per cycle and ΔS_tot = Q/T (k_B = 1). Cross-check the
stress-loop area against the thermostat energy tally. Crooks and Jarzynski need an equilibrium start; the Σ_tot
theorems need local detailed balance and a well-defined reversed process. Aging runs are non-stationary, so report heat
versus waiting time instead of a steady-state rate. Coarse-grained observables bound Σ_tot from below only.
Green-Kubo gives the linear G(t) (G*(ω) = iω∫G e^(−iωt)dt). Liquid: G = (V/kT)⟨σσ⟩. Permanent network:
G(t) = G_eq + C(t), C the *connected* stress autocorrelation (decays to 0), G_eq = μ_A − μ_F (affine minus stress-fluctuation
term, per quenched configuration), η undefined (`references/dissipation-and-fluctuation-relations.md`, section 4). NEMD/LAOS
gives nonlinear response; both must agree as γ̇, γ₀ → 0.

## Further reading in this skill

- `references/dissipation-and-fluctuation-relations.md`: exact definitions of Σ_med/Σ_tot and the fluctuation
  theorems, energy-balance checks (stress loop vs thermostat tally), FDT violation and T_eff, Harada-Sasa and
  thermodynamic-uncertainty caveats, Green-Kubo versus NEMD table, and a run-checked dragged-trap example.

## Best Practices

| Practice | Implementation |
|----------|----------------|
| Check thermodynamic consistency | σ ≥ 0, Onsager symmetry |
| Validate FDT | Compare response to correlation |
| Measure effective temperature | T_eff from χ vs C |
| Use Green-Kubo | Transport from equilibrium correlations; for solids use the connected C(t) plus G_eq, not the raw autocorrelation |
| Prefer BAR over naive Jarzynski | Exponential average has catastrophic variance |
| Fit avalanche exponents with MLE | Least-squares on log-log plots biases the exponent |

## Composition with neighboring skills

- Langevin ensembles, SDE numerics → `stochastic-dynamics`
- Equilibrium stat-mech (ensembles, phase transitions, MC) → `equilibrium-statistical-mechanics`
- Rare-event samplers (WESTPA, OPS, milestoning) → `rare-events-sampling`; production MD engines → `advanced-simulations`
- Power-law tail fitting, SOC exponents → `extreme-value-statistics`
- Active-matter entropy production → `active-matter`
- Equation discovery from trajectories → `equation-discovery`, `bayesian-sindy-workflow`

## Checklist

- [ ] Entropy production positive
- [ ] Onsager symmetry checked
- [ ] Response functions computed
- [ ] FDT validity assessed
- [ ] Transport coefficients extracted
- [ ] Thermodynamic consistency verified
- [ ] Stress-loop dissipation matches thermostat heat per cycle (periodic steady state)
- [ ] Aging runs treated as non-stationary (no steady-state fluctuation theorem)
