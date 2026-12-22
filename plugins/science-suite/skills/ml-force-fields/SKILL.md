---
name: ml-force-fields
disable-model-invocation: true
description: Design, train, validate and deploy ML interatomic potentials (MLIPs), including equivariant GNNs (NequIP, MACE, Allegro, SchNet, PaiNN, TensorNet), Julia ACE (ACEpotentials.jl, PotentialLearning.jl), foundation potentials (MACE-MP, fairchem UMA), and learned coarse-grained potentials. Use when training on DFT data, fine-tuning a foundation MLIP, running active learning, deploying in LAMMPS (pair_style mliap / pace / mace), OpenMM, HOOMD-blue or Molly.jl, quantifying uncertainty, or validating a potential for polymers and networks (long-range terms, bond-exchange barriers, stress, data leakage). Use proactively on MLIP, MLFF, neural network potential, or machine learning force field.
---

# ML Force Fields

Learned energy/force surrogates that replace classical force fields (Lennard-Jones, EAM, AMBER, CHARMM, GAFF, ReaxFF) with ~meV/atom accuracy at 100-1000x DFT speed, while respecting translation/rotation/permutation invariance and (for equivariant models) rotational equivariance of forces and stresses.

## Expert Agent

- **`ml-expert`** — architecture design and training of neural network potentials. Location: `${CLAUDE_PLUGIN_ROOT}/agents/ml-expert.md`.
- **`simulation-expert`** — deployment of trained potentials in production MD and validation of physical properties. Location: `${CLAUDE_PLUGIN_ROOT}/agents/simulation-expert.md`.
- **`julia-pro`** — Julia ACE stack (ACEpotentials.jl, PotentialLearning.jl, Molly.jl). Location: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`.

## Sibling skills

- `md-simulation-setup` — classical engines (LAMMPS, GROMACS, HOOMD, OpenMM) where trained MLIPs are deployed.
- `advanced-simulations` — non-equilibrium, multiscale, rare-event sampling that consume MLIPs.
- `trajectory-analysis` — post-simulation structure/dynamics analysis.
- `jax-physics-applications` — JAX-MD-based differentiable MD with in-graph learned potentials.
- `julia-ml-and-dl` — Lux.jl / Flux.jl neural architectures used by Julia-side MLIP training.

## Landscape (2025)

### Python / PyTorch (+ JAX) — equivariant GNN family

| Framework | Architecture class | Body order | Equivariance | Locality | Entry point |
|---|---|---|---|---|---|
| NequIP | E(3)-equivariant MPNN (e3nn) | 2-body msgs, stacked | E(3) | Global (configurable cutoff) | `nequip-train config.yaml` |
| Allegro | NequIP descendant | 2-body | E(3) | Strictly local (no MP) | Model class inside NequIP framework |
| MACE | Higher-body-order equivariant MPNN | ν=2-4 per layer | E(3) | Local, few layers | `mace_run_train ...` |
| MACE-JAX | JAX port of MACE | same | E(3) | same | `mace_jax` package |
| SchNet / SchNetPack | Continuous-filter CNN | 2-body | Invariant | Local | `spktrain experiment=...` |
| PaiNN | Polarizable + invariant | 2-body vector | Equivariant vectors | Local | SchNetPack model flag |
| TensorNet / TensorNet2 | Cartesian tensor MPNN | 2-3 | O(3) | Local | `torchmd-train` |
| fairchem (UMA, eSEN, EquiformerV2) | Foundation potentials (Meta FAIR) | varies | E(3)/SO(3) | Global | `FAIRChemCalculator` + UMA weights |

### Julia — ACE family

| Package | Role |
|---|---|
| `ACEpotentials.jl` (v0.10.x, Julia 1.12) | Primary entry point for fitting ACE potentials; internally migrated to `EquivariantTensors.jl`; AtomsBase-integrated. |
| `ACE1.jl` | Legacy backend (ACEpotentials v0.6.x). Maintenance-only. Use v0.10 for new work. |
| `PotentialLearning.jl` (CESMIX-MIT) | Data-centric fitting interface: DPP/kDPP active subsampling, PCA-ACE, linear basis potentials (`LBasisPotential`), metrics (MAE/MSE/RSQ). |
| `Molly.jl` | Native Julia MD engine. Supports any potential implementing the `AtomsCalculators.jl` interface, CUDA/KernelAbstractions GPU, Float32/Float64, and differentiable MD as a first-class feature. |
| `LAMMPS.jl` | Julia wrapper for LAMMPS (verify current status before depending on it). |

Foundation-potential note: MACE-MP-0 checkpoints ("small"/"medium"/"large") and fairchem UMA models (`uma-s-1p1`, `uma-m-1p1`) cover large chunks of the periodic table and can often be used zero-shot or with light fine-tuning before training from scratch.

## Training workflow

1. **Data generation** — AIMD or single-point DFT (VASP, Quantum ESPRESSO, CP2K) at 1-10k configs minimum; for complex chemistry start from a foundation model instead.
2. **Active learning** — committee disagreement or MC-dropout selects high-uncertainty configs for new DFT labels.
3. **Training** — energy + force (+ stress + virial) loss; force-weighted objective; EMA; float64 (reduced precision only with the user's explicit authorization).
4. **Validation** — held-out test set, physical observables (RDF, phonons, elastic constants, melting point), and out-of-distribution probes.
5. **Deployment** — export to LAMMPS / OpenMM / HOOMD / Molly.jl via a pair style or calculator.

## Concrete examples (verified against upstream docs)

### MACE — fine-tune a foundation model (Python)

```bash
mace_run_train \
  --name="MACE_finetune" \
  --foundation_model="medium" \
  --train_file="train.xyz" \
  --valid_fraction=0.05 \
  --test_file="test.xyz" \
  --energy_weight=1.0 \
  --forces_weight=10.0 \
  --E0s="average" \
  --lr=0.01 \
  --scaling="rms_forces_scaling" \
  --batch_size=2 \
  --max_num_epochs=10 \
  --ema --ema_decay=0.99 --amsgrad \
  --default_dtype="float64" --device=cuda --seed=42
```

Python API entry point: `mace.tools.build_default_arg_parser` + `mace.tools.run`.

### Other deployment examples

NequIP to LAMMPS ML-IAP (`nequip-prepare-lmp-mliap` from a checkpoint or package file, `pair_style mliap unified`), fairchem UMA zero-shot
ASE calculator, ACEpotentials.jl entry point (API names unverified), and Molly.jl via `AtomsCalculators.jl`:
`references/deployment-examples.md`.

## Deployment matrix

| Trained in | Deploys to | Channel |
|---|---|---|
| MACE (PyTorch) | LAMMPS | `pair_style mace` (via ML-IAP or `mace_lammps` interface) |
| NequIP / Allegro | LAMMPS | `nequip-prepare-lmp-mliap` + `pair_style mliap unified` |
| NequIP / MACE / SchNet | OpenMM | openmm-ml / OpenMM-TorchMD bridge |
| NequIP / MACE | ASE | `nequip-compile --target ase` / MACE ASE calculator |
| fairchem UMA | ASE / downstream MD | `FAIRChemCalculator(task_name=...)` |
| ACEpotentials.jl | LAMMPS | `pair_style pace` (ACE LAMMPS pair style) |
| ACEpotentials.jl | Molly.jl | `AtomsCalculators.jl` interface |
| Any MLIP | HOOMD-blue | HOOMD-ML plug-ins / custom force compute |

## Polymers, networks, and coarse-grained ML potentials

An atomistic MLIP costs 10²-10³ times a classical force field: use it for strand chemistry, bond-exchange barriers and
single-strand mechanics, then parametrise a coarse-grained model; it does not reach aging or terminal-relaxation times.
Validation traps that low force error does not catch:

- Local cutoffs omit electrostatics and dispersion (hydrogen-bonded, ionic and metal-ligand stickers).
- Transition states and stretched bonds are absent from 300 K data: add them by biased sampling; a barrier error δE changes a rate by
  `e^(δE/k_BT)` (≈ 5.4 per kcal/mol at 300 K).
- Random frame splits leak correlated snapshots: split by trajectory, chain, composition.
- Conformer-energy errors above about 0.5 kcal/mol distort chain statistics [heuristic]; check torsion scans, `⟨R²⟩`, density(T).
- Stress, `G(t)` and LAOS from an MLIP need a stress-trained model and a virial from the engine interface.
- Learned CG potentials (force matching, `F_cg = −∇U_θ`) are free energies at the training state point: structure can be right
  while dynamics and thermodynamics are not; test on held-out strain.

Acceptance table, CG force-matching loss stub, and the full trap list: `references/polymer-validation-traps.md`.

## Datasets and benchmarks

| Dataset | Scope |
|---|---|
| ANI-1x, ANI-2x | Organic molecules (CHNO, then +FSCl) |
| SPICE / SPICE2 | Drug-like and biomolecular small systems |
| QM7-X, QM9 | Small molecule quantum properties |
| MD17 / rMD17 | Small-molecule dynamics (revised for tighter convergence) |
| OC20 / OC22 (via fairchem) | Catalysis, adsorbates on surfaces |
| MPtrj | Materials Project trajectories — basis for MACE-MP foundation |
| Alexandria, MatPES | Broader materials coverage |

## Universal tooling

- **ASE** (`ase`) — Python universal atomistic I/O, calculator abstraction, geometry ops, MD drivers. Every Python MLIP exposes an ASE calculator.
- **AtomsBase.jl / AtomsCalculators.jl** — Julia-side equivalent; common interface for Molly.jl, ACEpotentials, DFTK.jl.

## Decision table

| Situation | Recommendation |
|---|---|
| New chemistry, small-medium dataset, need SOTA accuracy | Start from MACE-MP foundation, fine-tune |
| Periodic materials, catalysis | fairchem UMA or EquiformerV2 zero-shot, then fine-tune |
| Strictly local / huge systems / GPU scaling | Allegro (via NequIP framework) |
| Julia-native workflow, interpretable linear basis, small species count | ACEpotentials.jl (v0.10) + Molly.jl |
| Data-starved but DFT-budget-limited | PotentialLearning.jl kDPP/DPP subsampling → ACE fit |
| Differentiable MD (end-to-end gradient through trajectory) | JAX-MD + MACE-JAX (Python) or Molly.jl (Julia) |
| Molecular QM properties (dipoles, polarizability) | SchNetPack with PaiNN |
| Production LAMMPS with minimal fuss | MACE → `pair_style mace`, NequIP → `pair_style mliap`, ACE → `pair_style pace` |

## Cross-language handoff

1. **Train** in Python (MACE/NequIP/fairchem) or Julia (ACEpotentials).
2. **Freeze** to portable format (TorchScript, `.pt2`, ACE `.json`/`pace`).
3. **Deploy** in LAMMPS/OpenMM/HOOMD or Molly.jl.
4. **Validate** observables in target engine, not just training loss.

## Uncertainty quantification

- **Committee/deep ensemble** — train N seeds; σ(force) drives active learning.
- **MC dropout** — cheaper proxy for any NN backbone.
- **Bayesian linear last layer** — natural for ACE; `PotentialLearning.jl` covariance.
- **OOD validation** — probe elevated T, strained cells, defects.

## Checklist

- [ ] Decided: foundation-model fine-tune vs train-from-scratch before committing DFT budget
- [ ] Training set spans bulk, surface, defect, and high-T configurations
- [ ] Force error < 50 meV/Å on held-out test set (split by trajectory or molecule, per configuration class)
- [ ] Ensemble or MC-dropout uncertainty quantified for OOD probes
- [ ] Physical observables (RDF, phonons, elastic constants; for polymers torsions, density(T), chain size) match reference DFT/experiment
- [ ] Transition-state and strained configurations covered when the target is bond exchange or loaded networks
- [ ] Potential exported to the target production engine (LAMMPS / OpenMM / Molly.jl)
- [ ] Deployment smoke-tested in the target engine at production system size
- [ ] Checkpoint, config, training data, and random seeds archived for reproducibility
