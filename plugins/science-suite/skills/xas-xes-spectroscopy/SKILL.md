---
name: xas-xes-spectroscopy
disable-model-invocation: true
description: "Planning and analysis of synchrotron X-ray absorption and emission spectroscopy (XANES, EXAFS, HERFD-XANES, XES) for soft matter: metal-ligand crosslinks, exchange catalysts, sulfur chemistry, in situ and operando series. Use for \"XANES\", \"EXAFS\", \"XES\", \"X-ray absorption\", \"coordination number\", \"oxidation state\", \"linear combination fitting\", \"Athena/Artemis/Larch/FEFF\", or photoreduction and self-absorption problems."
---

# X-ray Absorption and Emission Spectroscopy

## Expert Agent

- **`statistical-physicist`** — local disorder and its relation to dynamics.
- **`python-pro`** — batch reduction of time series.

## Scope Boundary

Covered: element-specific local structure and electronic state. Mesoscale structure: [saxs-waxs-reduction](../saxs-waxs-reduction/SKILL.md). Dynamics by speckle (XPCS) is not this: see [xpcs-analysis](../correlation-experimental-data/references/xpcs-analysis.md).

## What answers which question

| Measurement | Reports | Limit |
|---|---|---|
| XANES | oxidation state, coordination symmetry, speciation | fingerprinting needs references |
| EXAFS | neighbor distance R, coordination N, disorder σ² | ensemble average; weak beyond the first shells |
| HERFD-XANES | sharper pre-edge and edge features | lower count rate |
| XES (Kβ, valence-to-core) | spin state, ligand identity | photon hungry |

XAS is an average over every absorbing atom: a 10 % minority species can vanish into the majority.

## Edge choice

| Element | K edge | Practical consequence |
|---|---|---|
| C, N, O | 284, 410, 543 eV | soft X-ray: vacuum and thin films (NEXAFS, STXM), or X-ray Raman |
| S | 2.47 keV | tender X-ray: He or vacuum path, thin sample; useful for disulfide and thiol exchange |
| Fe, Ni, Cu, Zn | 7.11, 8.33, 8.98, 9.66 keV | hard X-ray: in situ cells and stretching stages are practical |

## Measurement

- Transmission for concentrated, uniform samples: edge step near 1, total μx below about 2.5. Fluorescence for dilute samples; concentrated thick samples then suffer self-absorption that damps the oscillations.
- Measure a metal foil or reference with every scan and align energies before averaging.
- Photoreduction (notably Cu(II)) and radical chemistry: compare first and last quick scans, move to fresh spots, cool if the question allows.
- Polymer films: thickness changes on stretching change the edge step; normalize each spectrum.

## Analysis

1. Pre-edge subtraction, edge-step normalization; keep the same ranges across a series.
2. Series: PCA or SVD for the number of species, then linear combination fitting (non-negative weights summing to one) against measured references, or MCR-ALS. Isosbestic points support a two-species interconversion.
3. EXAFS: k = √(2m_e(E − E₀))/ħ; model
   χ(k) = Σ_j (N_j S₀² |F_j(k)|/(kR_j²)) e^(−2k²σ_j²) e^(−2R_j/λ(k)) sin(2kR_j + φ_j(k)),
   with amplitudes and phases from FEFF (Rehr and Albers, Rev. Mod. Phys. 2000). Tools: Larch, or Athena and Artemis.
4. Peaks in the Fourier transform sit below the true distance (often by 0.3-0.5 Å) until the phase shift is modeled.
5. Parameters must stay below about 2ΔkΔR/π. N correlates with σ²; co-fitting a temperature series with N shared weakens this but does not remove it. Only the product N S₀² enters, so no series separates those two: fix S₀² from a standard of known structure.
6. Separate thermal from static disorder with a temperature series before reading σ² as a structural change.

`uv run python scripts/exafs_check.py` (numpy, seeded) shows the k conversion and the size of the N-σ² correlation.

## In situ with rheology or strain

Record stress, strain and temperature on the beamline clock. A shift in speciation during stress relaxation is evidence that metal-ligand exchange participates; no change does not exclude fast exchange between identical environments, which XAS cannot see. Pair with [dielectric-spectroscopy](../dielectric-spectroscopy/SKILL.md) or rheology for rates.

## Not yet checked against primary text [verify]

The HERFD and XES rows and Cu(II) photoreduction.

## Delegation

Fit uncertainty: [bayesian-inference](../bayesian-inference/SKILL.md). Computed spectra and structures from simulation: [advanced-simulations](../advanced-simulations/SKILL.md). Network design with metal crosslinks: [polymer-network-synthesis](../polymer-network-synthesis/SKILL.md).
