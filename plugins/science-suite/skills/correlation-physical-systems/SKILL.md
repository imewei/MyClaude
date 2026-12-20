---
name: correlation-physical-systems
disable-model-invocation: true
description: Map correlation functions to physical systems including condensed matter (spin correlations, critical exponents ξ ~ |T-Tc|^(-ν)), soft matter (polymer Rouse/Zimm dynamics, colloidal g(r), glass χ₄, gels, polymer networks and nanocomposites with S(q) signatures, relaxation rate Γ(q) scaling, non-ergodic and aging two-time correlation), biological systems (protein folding, membrane fluctuations), and non-equilibrium (active matter, transfer entropy). Use for materials characterization, transport predictions, or connecting experiments to theory; fitting measured data goes to correlation-experimental-data.
---

# Physical Systems & Correlation Functions

Bridge theoretical predictions with experimental observables across domains.

## Expert Agent

For domain-specific correlation analysis in condensed matter, soft matter, and biophysics, delegate to the expert agent:

- **`statistical-physicist`**: Unified specialist for Physical Systems Analysis.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/statistical-physicist.md`
  - *Capabilities*: Critical phenomena analysis, polymer dynamics, and glass transition characterization.

## Domain Selection

| Domain | Key Correlations | Experiments |
|--------|------------------|-------------|
| Condensed Matter | Spin ⟨SᵢSⱼ⟩, density n(r)n(r') | Neutron/X-ray scattering |
| Soft Matter | Polymer ⟨R²(t)⟩, colloidal g(r) | DLS, rheology |
| Biological | Contact maps Cᵢⱼ(t), membrane ⟨h(r)h(0)⟩ | FRET, NMR |
| Non-equilibrium | Active Cvv(r), transfer entropy | Microscopy, tracking |

## Condensed Matter

### Spin Correlations

```python
def ising_correlation_critical(r, xi, eta=0.036):
    """Critical Ising correlation (d=3)."""
    return r**(-(1+eta)) * np.exp(-r/xi)  # r^-(d-2+eta), d=3, r in fixed microscopic units; r/xi enters only the crossover factor
```

| Model | Correlation | Critical Behavior |
|-------|-------------|-------------------|
| Ising | ⟨SᵢSⱼ⟩ | C(r) ~ r^(-(d-2+η)) |
| Heisenberg | ⟨Sᵢ·Sⱼ⟩ | Vector spins |
| General | ξ ~ \|T-Tc\|^(-ν) | Correlation length diverges |

### Density Correlations

**Van Hove Function**: G(r,t) = ⟨ρ(r,t)ρ(0,0)⟩
- **Self part** Gs: Single-particle propagator
- **Distinct part** Gd: Inter-particle correlations
- **Static limit**: g(r) = lim G(r,t)/ρ

## Soft Matter

### Polymer Dynamics

| Model | Mean-Square Displacement | Regime |
|-------|-------------------------|--------|
| Rouse | ⟨R²(t)⟩ ~ t^(1/2) | No hydrodynamics |
| Zimm | ⟨R²(t)⟩ ~ t^(2/3) | With solvent |
| Reptation (monomer MSD) | ⟨R²(t)⟩ ~ t^(1/4) for τe < t < τR, then t^(1/2) up to τd | Entangled |

### Colloidal Systems

- **g(r)**: Oscillations at σ, 2σ, 3σ for hard spheres
- **DLS**: f(q,t) intermediate scattering function
- **Short-time**: f(q,t) ≈ exp(-Dq²t)

### Glass Transition

```python
def four_point_susceptibility(positions, dt, w_cutoff=0.3):
    """χ₄(t) = N Var(Q) for dynamic heterogeneity; positions shape (T, N, d), dt >= 1."""
    disp = positions[dt:] - positions[:-dt]  # one row per time origin
    Q = np.mean(np.exp(-np.sum(disp**2, axis=-1) / (2*w_cutoff**2)), axis=1)  # global overlap per origin
    return positions.shape[1] * np.var(Q)
```

- **χ₄(t)**: Growing correlation length ξ₄ near Tg
- **KWW**: φ(t) = exp[-(t/τ)^β], β < 1

### Networks, Gels, and Nanocomposites

Which correlation to measure for an adaptive (dynamic-bond or filled) network, and what it says. Details and models: `correlation-experimental-data/references/`.

| Feature | Static signature, I(q) | Dynamic signature, g₂(q,τ) |
|---------|------------------------|----------------------------|
| Permanent crosslinks, mesh ξ | Lorentzian I(0)/(1+q²ξ²) plus excess low-q scattering from frozen inhomogeneities | Plateau (non-ergodicity parameter); DLS gel mode Γ = D_c q², D_c = (K + 4G/3)/f |
| Reversible associations (ionic, hydrogen-bond, metal-ligand clusters) | Cluster peak or shoulder whose strength follows the association equilibrium (model-dependent) | Relaxation tied to bond lifetime; q-independent Γ for a local, non-transport process [heuristic] |
| Filler aggregates | Fractal slope between 1/R_agg and 1/R_p; S(q) peak at q* ≈ 2π/d_nn | Slow, often compressed decay (α > 1) with Γ ∝ q reported for gels, glasses and jammed networks (empirical; mechanism open) |
| Aging, rejuvenation | I(q) evolving slowly | Two-time contours fan out; τ_c ∝ t_w^μ (μ = 1 simple aging) |
| History or memory | I(q) differs at the same stimulus value for different histories | g₂ and two-time maps differ at the same state for different histories |

Exponent bookkeeping (established for Gaussian displacements): MSD ∝ τ^x gives α = x and Γ ∝ q^(2/x). Reported α ≈ 1.5 with Γ ∝ q violates this mapping and signals non-Gaussian, heterogeneous or intermittent displacements. De Gennes narrowing: collective Γ(q) = D₀q²H(q)/S(q) slows near the S(q) peak.

Non-ergodic means time averages differ from ensemble averages: the field correlation has a plateau f_q > 0 (frozen part). Aging means the correlation depends on both times, C(t_w, t_w+τ). Averaging over an aging window makes a locally exponential decay look stretched. See `correlation-experimental-data/references/xpcs-analysis.md` for the diagnostics.

## Biological Systems

### Protein Folding

| Observable | Correlation | Method |
|------------|-------------|--------|
| Native contacts | Cᵢⱼ(t) = ⟨qᵢⱼ(t)qᵢⱼ(0)⟩ | MD simulations |
| End-to-end distance | FRET efficiency | smFRET |
| Backbone dynamics | S² order parameters | NMR |

### Membrane Fluctuations

- **Height-height**: ⟨h(r)h(0)⟩ ~ ln(r) for 2D membranes
- Extracts bending rigidity κ and tension σ
- Lipid diffusion D ~ 1-10 μm²/s

## Non-Equilibrium Systems

### Active Matter

```python
def velocity_correlation_active(velocities, positions, rmax, dr):
    """Velocity-velocity correlation Cvv(r)."""
    nb = int(rmax/dr)
    i, j = np.triu_indices(len(positions), 1)  # open boundaries; add minimum image for periodic boxes
    b = (np.linalg.norm(positions[i] - positions[j], axis=1) / dr).astype(int)
    m = b < nb
    vv = np.sum(velocities[i] * velocities[j], axis=1)
    counts = np.bincount(b[m], minlength=nb)
    sums = np.bincount(b[m], weights=vv[m], minlength=nb)
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan), counts  # empty bins are NaN, not zero
```

- **Enhanced diffusion**: D_eff = D_t + v₀²τr/d
- **Giant fluctuations**: ⟨(δρ)²⟩ ~ L^(4/5) in 2D (Toner-Tu)
- **MIPS**: Motility-induced phase separation

### Information Transfer

```python
def transfer_entropy(X, Y, delay=1):
    """TE_{X→Y}: Directional information flow."""
    Y_future, Y_past, X_past = Y[delay:], Y[:-delay], X[:-delay]
    # H(Y_future | Y_past) - H(Y_future | Y_past, X_past)
    return conditional_entropy_diff(Y_future, Y_past, X_past)
```

- **Mutual information**: Beyond linear correlations
- **Granger causality**: Linear approximation to TE

## Experimental Mapping

| Experiment | Observable | Correlation |
|------------|------------|-------------|
| DLS | g₂(τ) | Diffusion D |
| SAXS/SANS | I(q) | Structure factor S(q) |
| XPCS | C(t₁,t₂) | Aging, non-stationarity, Γ(q) scaling |
| FCS | G(τ) | Concentration, binding |

## Transport Coefficients

| Coefficient | Green-Kubo Formula |
|-------------|-------------------|
| Diffusion D | (1/d)∫⟨v(t)·v(0)⟩dt (d = dimension) |
| Viscosity η | (V/kT)∫⟨σxy(t)σxy(0)⟩dt |
| Conductivity σ | (1/(d V k_BT))∫⟨J(t)·J(0)⟩dt (J the total current; V volume, d dimension) |

## Best Practices

| Practice | Implementation |
|----------|----------------|
| System identification | Match correlation type to observables |
| Timescale separation | Fast (microscopic) vs slow (collective) |
| Experimental connection | Map theory to measurable quantities |
| Model validation | Compare predictions with experimental data |

---

## Python `freud` ecosystem

The Glotzer group's `freud` (v3.5.0) is the production toolkit for physical-system correlations — RDF, structure factors, bond-orientational order. No native Julia equivalent; use `PythonCall.jl` (see `chaos-attractors`). Install: `pip install freud-analysis`.

| Task | API |
|---|---|
| RDF g(r) | `freud.density.RDF(bins, r_max)` |
| S(q) Debye | `freud.diffraction.StaticStructureFactorDebye(num_k_values, k_max)` |
| S(q) Direct | `freud.diffraction.StaticStructureFactorDirect(bins, k_max)` |
| Steinhardt Q_l | `freud.order.Steinhardt(l=6)` |
| Hexatic / Nematic | `freud.order.Hexatic(k=6)` / `freud.order.Nematic()` |
| F(q,t) | Roll by hand via density modes + `numpy.fft` (no freud builtin) |

```python
import freud, numpy as np
box = freud.box.Box.cube(L=10.0)
rdf = freud.density.RDF(bins=100, r_max=4.5)
rdf.compute(system=(box, points))  # rdf.bin_centers, rdf.rdf

q6 = freud.order.Steinhardt(l=6)
q6.compute(system=(box, points), neighbors={"num_neighbors": 12})
```

**Julia interop**: `pytuple` wrapping required for `system=` arg. `freud.box.Box` tilt-factor signs differ from LAMMPS/HOOMD defaults. See `correlation-computational-methods` for algorithmic details.

## Composition with neighboring skills

- Analytical foundations (Wiener-Khinchin, Ornstein-Zernike, Green's functions) → `correlation-math-foundations`
- O(N log N) algorithms, neighbor lists, Ewald → `correlation-computational-methods`
- Experimental data reduction (DLS/SAXS/XPCS) → `correlation-experimental-data`
- Stochastic dynamics generating correlations → `stochastic-dynamics`
- Julia→Python `freud` handoff pattern → `chaos-attractors`

## Checklist

- [ ] Physical observable identified
- [ ] Appropriate correlation function selected
- [ ] Timescales understood
- [ ] Experimental comparison planned
- [ ] Critical behavior (if applicable) characterized

## Further reading in this skill

This skill has no `references/` directory of its own. For the experimental side of the network, gel and XPCS rows above, see `correlation-experimental-data/references/scattering-models-diagnostics.md` (S(q) signatures, q-range limits) and `correlation-experimental-data/references/xpcs-analysis.md` (Γ(q), non-ergodic and aging analysis).
