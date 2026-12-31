# Deployment examples: NequIP to LAMMPS, fairchem UMA, ACEpotentials.jl, Molly.jl

Moved out of `SKILL.md` to keep it lean (the MACE fine-tuning example stays there). Each block was marked verified against
upstream documentation when written; commands change between releases, so re-check the installed version. Not run here.

### NequIP — deploy to LAMMPS ML-IAP

```bash
# (1) Train with nequip-train config.yaml   (see upstream docs for full config schema)
# (2) Prepare the LAMMPS ML-IAP interface file from a checkpoint (.ckpt), a package file (.nequip.zip) or a model from nequip.net;
#     the output must have the extension .nequip.lmp.pt. No compilation step: nequip-compile belongs to the pair_nequip route.
nequip-prepare-lmp-mliap model.nequip.zip output.nequip.lmp.pt
```

```lammps
units         metal
atom_style    atomic
atom_modify   map yes
newton        on
read_data     system.data
pair_style    mliap unified output.nequip.lmp.pt 0
pair_coeff    * * H O
```

### fairchem UMA — zero-shot ASE calculator

```python
# illustrative, not run
from fairchem.core import FAIRChemCalculator, pretrained_mlip
from ase.build import fcc100, add_adsorbate, molecule
from ase.optimize import LBFGS

predictor = pretrained_mlip.get_predict_unit("uma-s-1p1", inference_settings="single_point_fp64", device="cuda")
calc = FAIRChemCalculator(predictor, task_name="oc20")

slab = fcc100("Cu", (3, 3, 3), vacuum=8, periodic=True)
add_adsorbate(slab, molecule("CO"), 2.0, "bridge")
slab.calc = calc
LBFGS(slab).run(fmax=0.05, steps=100)
```

### ACEpotentials.jl — install and tutorial entry point (v0.10.x; no fit call shown, not verified)

```julia
# Pkg setup (shell)
# julia --project=.
# pkg> add ACEpotentials

using ACEpotentials
# ACEpotentials.copy_tutorial()   # drops Jupyter notebook tutorials into cwd
# Then follow the upstream tutorials in examples/ for `acemodel` construction,
# `acefit!` fitting, and export. The v0.10 API surface is stable relative to
# v0.9 — see https://acesuit.github.io/ACEpotentials.jl/dev for current calls.
```

[unverified API shape: exact symbol names for `acemodel` / `acefit!` / `export2lammps` in v0.10; consult `ACEpotentials.jl` docs before committing downstream code.]

### Molly.jl — native Julia MD

Any `AtomsCalculators.jl`-compatible potential (including ACE) plugs into Molly. Supports CUDA via KernelAbstractions, Float32/Float64, and differentiable MD as a first-class feature for gradient-based potential fitting.
