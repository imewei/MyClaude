# Julia environments

Some skills name a split of Julia environments (`@sciml`, `@bayes`, `@pinn`, `@gnn`). This page records what
each one is for. It describes one machine: if yours differs, ignore the names and install what each skill lists
into your own project environment.

Versions are not recorded here because they change with every update. Read them with
`julia --project=@sciml -e 'using Pkg; Pkg.status()'` (or another name).

| Env | For | Notes |
|-----|-----|-------|
| default (`@v1.x`) | Plotting (Makie), data I/O (CSV, Arrow, HDF5, JLD2), time series, Turing | No Zarr |
| `@sciml` | ODE and PDE solvers, ModelingToolkit, Lux UDEs, neural operators, Catalyst, NetworkDynamics, DynamicalSystems, SINDy | |
| `@bayes` | Turing and Pigeons | Pigeons is a development checkout (PR #409, commit `4d981068`). No ModelingToolkit |
| `@pinn` | NeuralPDE, MethodOfLines, ModelingToolkit | |
| `@gnn` | Graph neural networks | GNNLux, GNNGraphs and GNNlib are development checkouts of GraphNeuralNetworks.jl (commit `493a3f8`) |

## Before changing one

- `Pkg.add` or `Pkg.free` on a development checkout (Pigeons, GNNLux, GNNGraphs, GNNlib) leaves that override. Confirm first.
- A `Pkg` write from a newer Julia than the one that resolved a Manifest migrates it, and a plain `Pkg.add` can then upgrade most of it. Back up the environment and try the change on a copy.
- CUDA.jl 5.11 with cuDNN 6.0 fails on GPU convolutions with a `TypeError`. Use cuDNN 1.4 with CUDA 5.11.
- BifurcationKit is in none of these. Add it to a project environment.
