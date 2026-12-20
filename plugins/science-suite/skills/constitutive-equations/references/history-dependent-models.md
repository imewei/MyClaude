# History-Dependent Constitutive Models

Linear viscoelasticity (Boltzmann superposition) carries a fading, linear memory of the strain history and requires a time-translation-invariant material. Materials that write memory (rebuild or break structure under shear, soften after a maximum strain, age) need a state variable that evolves with the protocol and a stress law that depends on it. Status of each item is marked: **established** (standard form), **closure** (a modelling choice to test), **open** (research question).

## 1. Structure kinetics (thixotropy, rebuild)

**Established form.** A scalar `λ ∈ [0, 1]` (0 fully broken, 1 fully built):

```
dλ/dt = a (1 − λ) − k_d λ,        k_d = k₀ + b |γ̇|
λ_eq(γ̇) = a/(a + k₀ + b|γ̇|),       relaxation rate at fixed γ̇: a + k₀ + b|γ̇|
```

a is the rebuild rate (1/s), b the shear-induced breakdown per unit strain, k₀ a rest-state (thermal) breakdown rate. This is the mean-field balance for the bound fraction of an associative network (λ = fraction of stress-bearing bonds, a the association rate, k_d the dissociation rate), which is why the same equation appears for thixotropy and for network kinetics.

**Closure (choose and test).** The stress law: `σ = η(λ) γ̇` for a viscous closure, `σ = G(λ)(γ − γ_p) + η(λ)γ̇` for an elasto-viscous one, with `η(λ) = η_∞(1 + cλ^m)` or `G(λ) = G₀λ^m`. The functions G(λ), η(λ) are not fixed by the kinetics; they are what a measurement of λ (scattering, spectroscopy) can pin down independently.

**Diagnostic.** Step the rate down after steady shear. A linear viscoelastic liquid's stress then decays monotonically, on its relaxation times. A structure variable keeps evolving on `1/(a + k_d)`: the stress can drop at once (viscous part) and then climb as structure rebuilds. Checked simulation (numpy/scipy; a = 0.05 /s, b = 0.02, η_∞ = 1 Pa·s, c = 50; rate 10 /s for 200 s, then 0.1 /s):

```python
import numpy as np
from scipy.integrate import solve_ivp

a, b, eta_inf, c = 0.05, 0.02, 1.0, 50.0
eta = lambda lam: eta_inf * (1 + c * lam)
rate = lambda t: 10.0 if t < 200 else 0.1
sol = solve_ivp(lambda t, y: a * (1 - y[0]) - b * rate(t) * y[0], (0, 600), [0.0], max_step=0.5, dense_output=True)
lam = lambda t: sol.sol(t)[0]
lam_eq = lambda r: a / (a + b * r)
assert abs(lam(199.9) - lam_eq(10.0)) < 1e-3                                  # steady state at the high rate
t1 = 200 + 1 / (a + b * 0.1)                                                   # one relaxation time after the step
assert abs(lam(t1) - (lam_eq(0.1) + (lam(200.0) - lam_eq(0.1)) * np.exp(-1))) < 5e-3
for t in (199.9, 200.1, 250, 400):
    print(f"t={t:6.1f}  lam={lam(t):.3f}  stress={eta(lam(t)) * rate(t):7.3f} Pa")
```

Output: stress 110.5 Pa at the end of the high-rate step, 1.14 Pa just after the step-down, 4.63 Pa at 250 s, 4.91 Pa at the steady state (λ_eq = 0.962; rebuild time 19.2 s). A linear viscoelastic liquid never goes below the new steady stress after a step-down (it decays monotonically from above); here the stress passes below it and recovers, which is the structural signature; real samples combine viscoelastic and structural parts and the two are separated by their time scales and by dependence on the preceding rate and rest time.

**Protocols that identify parameters.** Steady flow curves give `λ_eq(γ̇)` only if each point is run to steady state. Rate step-up and step-down at several rates give `a + k₀ + b|γ̇|` against γ̇ (slope b, intercept a + k₀). Rest then restart at several rest times gives `a` directly. Hysteresis loops from up/down ramps depend on the ramp time and are not a material function; they are a check, not an identification experiment.

**Limits.** One scalar variable gives one structural time at a given rate; materials with a spread of rebuild times need several λ's or a distribution (`dλ/dt` with a spectrum of a). Aging (rebuild with no shear, structure continually slowing) is not exponential; route to `science-suite:glass-and-collective-dynamics`.

## 2. Mullins-type softening

**Established phenomenology.** After loading a filled elastomer to a maximum stretch, the stress at smaller stretch on reloading is lower than on the first (virgin) loading; the reload curve rejoins the virgin curve when the previous maximum is reached; most softening occurs on the first cycle to a given maximum; some residual strain remains. Softening depends on the maximum previous deformation and, to first order, not on rate.

**Closure (pseudo-elasticity).** Stress `S = η ∂W₀/∂E`, W₀ the virgin strain energy, `η(W₀, W_max) ∈ (0, 1]` a damage variable that depends on both the current W₀ and the history maximum W_max (η = 1 on the virgin path W₀ = W_max, lower along unloading as W₀ drops below W_max), with a dissipation function in the energy W = ηW₀ + φ(η) fixing how η falls. It has no rate dependence and no permanent set unless added. Specific forms for η(W₀, W_max) are closures to fit.

**Do not confuse with:**
- Payne-type amplitude dependence: dynamic (oscillatory), recovers with rest, tied to the filler network and bound polymer; read it from G'₁(γ₀) (`science-suite:dma-rheology`).
- Rate-dependent viscoelastic hysteresis: changes with strain rate and fades at slow rates; Mullins softening does not.

**Adaptive networks.** With reversible bonds or sacrificial interactions, softening can recover; the recovery time at a given temperature is then a measurable bond-reformation or reorganisation time. Cyclic loading to increasing maximum strains, with a fixed rest and a probe cycle, writes and reads a strain memory; the recovery of the probe curve against rest time and temperature is the readout. Whether the recovery is exponential, stretched, or logarithmic is data (open).

## 3. Transient network with an internal structure variable

**Established (single lifetime).** Affine strands, number density ν, conformation tensor A (A = I at rest), constant breakage rate 1/τ with re-formation in the stress-free state:

```
σ = G (A − I),  G = ν k_B T,   DA/Dt − L·A − A·Lᵀ = −(A − I)/τ,  L_ij = ∂v_i/∂x_j      (upper-convected Maxwell)
steady simple shear:  σ₁₂ = G τ γ̇,   N₁ = 2 G (τγ̇)²,   linear moduli: Maxwell, G₀ = G, τ
```

Constant τ gives constant viscosity and no shear thinning. Extensions (closures):

- Strain- or force-dependent breakage `1/τ(A)` increasing with strand stretch (force-activated dissociation): shear thinning, stress overshoot in start-up, and LAOS harmonics (their signs and size depend on the closure).
- Strand-number kinetics `dν/dt = k_a(ν₀ − ν) − k_d ν`, the same equation as §1 with `λ = ν/ν₀`; adds recovery after large deformation and the dependence of G on history.
- Distribution of lifetimes: sum of such elements, or a spectrum (see §4).

Which closure is right is open for most real systems. Fit the same parameters to linear G*(ω), start-up curves and LAOS harmonics (`science-suite:dma-rheology`, `references/laos-and-ft-rheology.md`); a closure that fits one data set and fails another is falsified, not tuned.

## 4. Bond lifetime, relaxation time, modulus

```
G₀ = ν k_B T                              affine strands; ν = number density of elastically active strands
k_B T ≈ 4.14×10⁻²¹ J at 300 K  →  ν = 10²⁵ m⁻³ gives G₀ ≈ 41 kPa
τ = 1/k_off,  η₀ = G₀ τ                  single lifetime, no correlated rebinding
k_off = k₀ exp(−E_a/RT)  (E_a per mole)  ⇒  a_T Arrhenius, ln a_T = (E_a/R)(1/T − 1/T_ref)
H(τ) = k_B T × (density of active strands whose bond lifetime is τ, per ln τ)    (distribution of lifetimes)
```

- Stress relaxation inverts to the lifetime distribution weighted by stress-bearing strands: `H(τ)` from `spectrum-inversion-and-uncertainty.md` is that weighted distribution under the assumption that each strand relaxes completely at its first bond break. Intervals on H are intervals on this distribution.
- Heuristic: τ_relax ≥ the measured single-bond lifetime when a broken sticker rebinds to the same or a neighbouring partner within reach, or when a strand relaxes only after several bonds break. A ratio τ_relax/τ_bond ≫ 1 is a measurement of correlation, not an inconsistency.
- Heuristic: for unentangled sticky-Rouse chains in the strongly associating limit the terminal time scales as τ_s S², with S the number of stickers per chain and τ_s the effective sticker lifetime (rebinding can make it longer than the bare bond lifetime); entangled sticky reptation is slower [verify the exponent]. Do not use these as fits without checking the regime.
- Vitrimer (associative exchange): crosslink density, hence G₀, stays constant while τ falls with T through the exchange rate; the prefactor between τ_relax and 1/k_exchange is model-dependent. A constant plateau modulus with Arrhenius τ supports exchange-limited relaxation; it does not prove it (`science-suite:transient-networks-and-can`, diagnostic checklist).
- The prefactor depends on the network model: affine `ν k_B T`; phantom `(1 − 2/f) ν k_B T` for f-functional junctions; entangled plateau `G_N⁰ = ρRT/M_e`, with a factor 4/5 in the Doi–Edwards convention. Report ν_eff = G₀/k_B T as an effective number and compare it with the chemistry.

## 5. Writing and reading memory: protocols by variable

| Variable (state) | Write | Read | Main confound |
|------------------|-------|------|---------------|
| Structure λ | Shear at rate γ̇ for t_w, then rest or step | SAOS G'(t) after cessation; stress after a rate step | Aging adds a slow drift |
| Max strain (Mullins) | Cycle to γ_max (or stretch), rest | Reload curve and its rejoining point | Rate-dependent hysteresis |
| Bound fraction ν (reversible network) | Large-amplitude burst, temperature step | G'(t) recovery time against T | Chain reorganisation |
| Thermal history, aging | Anneal, quench, hold | Modulus or relaxation time against waiting time | Reversible vs irreversible damage |

Memory formation across multiple states (return-point memory, Kovacs-type, coupled learning) is treated in `science-suite:glass-and-collective-dynamics` and `science-suite:physical-learning-systems`; this skill supplies the stress law that a state variable feeds.
