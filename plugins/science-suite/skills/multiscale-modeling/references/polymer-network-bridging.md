# Bridging polymer-network simulations to constitutive laws and scattering observables

Open this file when a coarse-grained or atomistic network simulation has to feed a continuum model (constitutive law,
FEM), be mapped to physical units, or be compared with SAXS/XPCS. Simulation set-up: `md-simulation-setup`
(`references/network-models.md`, `references/nonequilibrium-protocols.md`). Observables: `trajectory-analysis`.
Constitutive modelling and fitting: `continuum-mechanics-and-rheology`, `transient-networks-and-can`, `constitutive-equations`.

## 1. Building the coarse-grained model: definitions and limits

| Method | Objective | Valid for | Fails when |
|--------|-----------|-----------|------------|
| Iterative Boltzmann inversion | update `U_{i+1}(r) = U_i(r) + k_B T ln[g_i(r)/g_target(r)]` (optional damping factor) until the CG `g(r)` matches | pair structure at one state point | many-body correlations, pressure, and other state points are not reproduced; add a pressure correction and re-derive per state point |
| Force matching (multiscale CG) | minimise `⟨ Σ_I |F_I^ref(r) − F_I^CG(M(r))|² ⟩` over reference configurations | gives the many-body potential of mean force for the chosen mapping `M` (the minimiser is the conditional mean force) | basis too small, noisy forces need many frames; the resulting energy is a free energy |
| Relative entropy | minimise `S_rel = ∫ p_AA ln(p_AA/p_CG∘M) + ⟨S_map⟩`; gradient `β(⟨∂U_CG/∂λ⟩_AA − ⟨∂U_CG/∂λ⟩_CG)` | structure at one state point, parameter fits | needs CG sampling at each iteration; same state-point limit |

- The CG potential is a free energy: it depends on temperature and density. Do not read an energy or entropy decomposition
  off it, and do not reuse it at another state point without re-validating structure and pressure.
- Dynamics are not preserved. Removing degrees of freedom removes friction and generates memory (Mori-Zwanzig, see
  `stochastic-dynamics`, `references/gle-memory-kernels.md`); CG dynamics run faster by a state- and observable-dependent factor.
  A single time rescaling matched to one observable (diffusion coefficient or the Rouse time) is a heuristic; check that a
  second observable (stress relaxation, `F(q,t)`) collapses with the same factor, and say so when it does not.
- Chemistry is not in a bonded CG potential. Reversible or exchangeable bonds enter as rules (bond swap, association) whose
  rates come from an atomistic or ab initio model (`rare-events-sampling`), or from fitting measured bond lifetimes.
- Unit mapping: choose `σ` (Kuhn length, monomer volume, or `⟨R²⟩` matching), `ε = k_B T_phys`, and read stress in `ε/σ³`
  (example: `ε = k_B·298 K`, `σ = 1 nm` gives `ε/σ³ ≈ 4.1 MPa`). Length and energy mapping is a modelling choice, so report it.

## 2. From simulation to a linear-viscoelastic constitutive law

1. Obtain `G(t)` from step-strain or oscillatory runs (always valid in the linear regime) or from the stress autocorrelation
   (`trajectory-analysis`, `references/network-dynamics-observables.md`). The autocorrelation route differs between phases
   (fixed-strain NVT ensemble). Liquid or fully exchanging network: `G(t) = (V/k_B T)⟨σ_xy(t) σ_xy(0)⟩`. Solid or permanent
   network: `G(t) = G_eq + C(t)`, with the connected autocorrelation `C(t) = (V/k_B T)⟨δσ_xy(t) δσ_xy(0)⟩` (decays to 0) and
   `G_eq = μ_A − μ_F` (affine Born-plus-kinetic part minus the stress-fluctuation term, per quenched configuration, then
   averaged over configurations; formula and caveats in `non-equilibrium-theory`, `references/dissipation-and-fluctuation-relations.md`).
   The raw uncentred autocorrelation of a solid plateaus at the variance of the frozen-in stress, not at `G_eq`.
2. Fit `G(t) = G_eq + Σ_i g_i e^(−t/τ_i)` to `G(t)` as defined in step 1; spectrum features closer than a decade are not
   separable. For a network with a permanent backbone `G_eq > 0` (affine estimate `ν k_B T`, phantom `(1 − 2/f) ν k_B T` with
   `ν` the density of active strands); compare the measured `G_eq` with these estimates.
3. Zero-shear viscosity of a fluid-like (exchanging) network: `η₀ = ∫₀^∞ G dt = Σ_i g_i τ_i`. For a single Maxwell mode
   `η₀ = G₀ τ`.
4. Constitutive law, linear regime only: `σ(t) = ∫_{−∞}^{t} G(t − s) γ̇(s) ds` (Boltzmann superposition). Consistency checks:
   `G'(ω)`, `G''(ω)` from the multi-mode fit against direct oscillatory runs.
5. Transient-network reading of the parameters (Green-Tobolsky): strands that detach at rate `k_off` and reattach stress free
   give `G(t) = G₀ e^(−k_off t)`; so `τ = 1/k_off` is the continuous bond lifetime only if rebinding of the same partner is
   negligible. With rebinding, `τ_s > τ_C`; measure both (`transient-networks-and-can`).
6. Nonlinear and finite-strain behaviour (shear thinning, strain stiffening, stress-dependent exchange) cannot be obtained from
   the linear spectrum. Use the simulated LAOS and steady-shear data to constrain a nonlinear model, with the stress-dependent
   exchange rate from `rare-events-sampling` (force-dependent rates) as input.

Uncertainty: errors of `G(t)` at different lags are strongly correlated. Estimate the covariance by bootstrapping over
independent replicas, or fit replica by replica and take the spread of the parameters. A diagonal Gaussian likelihood on the
averaged curve overstates the information.

```python
# illustrative, not run: needs jax, numpyro; priors and n_modes are placeholders
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

numpyro.enable_x64()

def gen_maxwell(t, g, tau, G_eq):
    return G_eq + jnp.sum(g[:, None] * jnp.exp(-t[None, :] / tau[:, None]), axis=0)

def model(t, G_obs, Sigma, n_modes=3):
    # Sigma: covariance of the replica-averaged G(t) over lags (bootstrap over replicas) plus a small diagonal jitter
    G_eq = numpyro.sample("G_eq", dist.HalfNormal(1.0))
    log_tau0 = numpyro.sample("log_tau0", dist.Normal(-1.0, 1.0))
    dlog = numpyro.sample("dlog", dist.HalfNormal(1.5).expand([n_modes - 1]))      # sorted taus: no label switching
    tau = jnp.exp(log_tau0 + jnp.concatenate([jnp.zeros(1), jnp.cumsum(dlog)]))
    g = numpyro.sample("g", dist.HalfNormal(1.0).expand([n_modes]))
    mean = gen_maxwell(t, g, tau, G_eq)
    numpyro.sample("obs", dist.MultivariateNormal(mean, covariance_matrix=Sigma), obs=G_obs)
# NUTS with explicit seed; check R-hat, ESS and BFMI with ArviZ before reading any parameter
```

## 3. From simulation to scattering observables

- Compute `S(q)`, `F(q,t)` and the speckle-based two-time function exactly as in `trajectory-analysis`
  (`references/scattering-from-trajectories.md`); apply the bead form factor and contrast.
- Map `q` with the same `σ` as the stress units: `q[nm⁻¹] = q[σ⁻¹]/σ[nm]`. A different `σ` in the structure and in the dynamics
  breaks the comparison.
- Compare shape and scaling, not absolute times: stretching or compression exponent, `q` dependence of the rate, waiting-time exponent.
  Time overlap between a CG simulation and XPCS is usually absent.
- A mesoscale model (DPD, field theory) is the usual bridge between a nanometre simulation and micrometre XPCS length scales;
  its parameters must be fitted to the CG simulation by the same observables.

## 4. Checklist

- [ ] Mapping `M`, unit conversion (`σ`, `ε`, `τ`) and time-rescaling observable recorded
- [ ] CG structure (`g(r)`, `S(q)`) and pressure validated at every state point used
- [ ] A second dynamic observable collapses under the same time rescaling (or the failure is reported)
- [ ] `G(t)` spectrum fit uncertainty from replica bootstrap; `G'`, `G''` cross-checked with direct oscillatory runs
- [ ] Bond lifetime (continuous) and stress relaxation time reported separately
- [ ] Scattering comparison done on shape and scaling, with form factor and contrast stated
