# Reproducing soft-matter papers: constants, units and protocol details that papers omit

For `/paper-implement`, `/replicate` and the 6-step framework in `SKILL.md` when the paper concerns polymer networks, nanocomposites, rheology, relaxation, memory and aging, simulation of soft matter or in situ scattering. Technical background: `science-suite:continuum-mechanics-and-rheology`, `science-suite:statistical-physics-hub`, `science-suite:statistical-physics`.

Contents: 1 Conventions to settle before coding; 2 Protocol details papers omit; 3 Checks for two common conversions; 4 Tolerances and assumptions.

## 1. Conventions to settle before coding

| Quantity | Ambiguity | How to settle it |
|---|---|---|
| Frequency | angular `omega` (rad/s) against `f` (Hz), `omega = 2*pi*f` | find a feature with a known location, such as the single-mode crossover `omega*tau = 1` |
| Scattering vector | `q = (4*pi/lambda)*sin(theta/2)` with `theta` the scattering angle (`2*theta` in crystallography); nm^-1 against A^-1 (factor 10) | check the position of a known peak or the particle size implied by the first form-factor minimum |
| Time constant | rate against time (`tau = 1/Gamma`); `ln` against `log10`; stretched-exponential `tau` against mean time `tau*Gamma(1+1/alpha)`; `g1` against `g2 - 1` (differ by `2**(1/alpha)`) | read the fitted equation, not the symbol |
| Symbols | `beta` for speckle contrast and for the stretched exponent; `gamma` for strain, rate and exponent | rewrite with unique symbols before coding |
| Strain and stress | amplitude against peak-to-peak; shear against tensile; engineering against true strain | for an isotropic, linear, incompressible solid `E = 3G` |
| Shift factors | WLF constants depend on the reference temperature and on the logarithm base; `a_T` as shift to the reference or from it; K against degrees C | section 3 |
| Spectra | spectrum per unit `tau` against per unit `ln tau` (differ by a factor `tau`; check which one the symbol means); modulus normalised by a plateau modulus or absolute | check that `G(t)` rebuilt from the spectrum matches the plotted modulus |
| Simulation units | reduced Lennard-Jones units (`sigma`, `epsilon`, `m`, `k_B T` in `epsilon`); time unit `sigma*sqrt(m/epsilon)` | find the stated mapping to real units; if absent, report results in reduced units |

## 2. Protocol details papers omit

Look in the methods, supplement and data repository, then ask the authors.

- **Specimen.** Crosslinker ratio (mol or wt percent), filler fraction by volume or by mass, molecular weight (`Mn` or `Mw`), solvent and swelling state, cure and anneal schedule, storage time and conditions, batch.
- **History.** Thermal history before the measurement (cooling rate, hold time, anneal), pre-shear and rest time, the zero of age or waiting time, number of cycles, order of protocols, whether specimens were reused.
- **Rheology.** Geometry and gap, strain or stress amplitude, linear-regime check, temperature equilibration time, normal-force control, trimming and edge effects, evaporation control.
- **Scattering.** Photon energy, detector and distance, `q` range, calibration, background and transmission treatment, absolute scale or arbitrary, azimuthal averaging, exposure, attenuation and dose, number of spots.
- **XPCS.** Frame time, number of frames, binning, `q` ring width, normalisation of `g2`, baseline and contrast treatment, fit window, whether a one-time `g2` averages aging dynamics.
- **Simulation.** Thermostat, time step, cutoffs, system size, equilibration and aging time in simulation units, ensemble, number of independent runs, seeds.
- **Statistics.** What `n` counts (specimens or scans) and what the error bars are.

## 3. Checks for two common conversions

```python
import numpy as np
from scipy.special import gamma


def wlf_log_aT(T, Tr, C1, C2):
    """log10 of the shift factor relative to reference temperature Tr."""
    return -C1 * (T - Tr) / (C2 + T - Tr)


def rereference(C1, C2, Tr, Tr_new):
    """WLF constants for a new reference temperature: C2' = C2 + (Tr' - Tr), C1' = C1*C2/C2'."""
    C2n = C2 + (Tr_new - Tr)
    return C1 * C2 / C2n, C2n


T = np.linspace(300.0, 340.0, 5)
Tr, C1, C2, Tr_new = 320.0, 8.0, 60.0, 310.0  # illustrative constants, not data
C1n, C2n = rereference(C1, C2, Tr, Tr_new)
assert np.allclose(wlf_log_aT(T, Tr_new, C1n, C2n), wlf_log_aT(T, Tr, C1, C2) - wlf_log_aT(Tr_new, Tr, C1, C2))

alpha, tau1 = 0.6, 3.0  # g1 = exp[-(t/tau1)^alpha]; g2 - 1 is proportional to |g1|^2
tau2 = tau1 * 2 ** (-1 / alpha)
t = np.linspace(0.1, 10.0, 7)
assert np.allclose(np.exp(-2 * (t / tau1) ** alpha), np.exp(-((t / tau2) ** alpha)))
assert np.isclose(tau1 * gamma(1 + 1 / alpha), tau1 / alpha * gamma(1 / alpha))  # mean time, not tau1
print("tau2/tau1 =", round(tau2 / tau1, 3), " <t>/tau1 =", round(gamma(1 + 1 / alpha), 3), " log10 -> ln factor =", round(np.log(10), 3))
```

Re-referencing a WLF fit changes both constants, and `C1` quoted with `ln` is `ln(10)` times the `log10` value for the same `C2`. A `tau` fitted to `g2 - 1` is smaller than the one fitted to `g1` by a factor `2**(1/alpha)` (`tau_2 = tau_1 * 2**(-1/alpha)`).

## 4. Tolerances and assumptions

- Compare against dimensionless or unit-robust quantities first (ratios, exponents, crossover positions) and against absolute values second.
- Numbers read from a figure carry digitising error; state it and use a tolerance above it.
- Log every assumed value as an assumption, perturb it over a plausible range, and report how much the reproduced number moves. If it moves more than the tolerance, the paper does not determine the result.
- Seeds, package versions and the environment lock file go in the replication record.
