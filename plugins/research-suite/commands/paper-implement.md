---
name: paper-implement
description: Implement a paper's core method in JAX or Julia by parsing its equations, scaffolding the algorithm and smoke-running it (--section methods); --section experiments (needs an existing implementation) wires up a minimal experiment and compares informally with the paper's numbers, and all (the default) does both. For per-claim pass/fail within a tolerance and a replication report, use /replicate.
argument-hint: "[--paper path/to/pdf|arxiv-id] [--framework jax|julia] [--section methods|experiments|all]"
allowed-tools: ["Read", "Write", "Edit", "Bash", "WebFetch"]
---

# /paper-implement — Paper Method Reproduction

Routes to `research-expert` for methodology parsing, then cross-delegates to the specialist matching the paper's method:
agent `science-suite:jax-pro` (general JAX numerics), agent `science-suite:julia-pro` (general Julia numerics), agent `science-suite:continuum-mechanics-engineer`
(FEM/FEA, constitutive modeling, rheology/DMA, transient networks, nanocomposites), agent `science-suite:statistical-physicist` (phase
transitions, correlations, glass/collective phenomena, physical learning), agent `science-suite:pinn-engineer` (physics-informed
neural networks, NeuralPDE), or agent `science-suite:simulation-expert` (MD/HPC particle simulation).

If a named agent is not installed (its suite is missing), say so and do that step in this session.

**Arguments:** $ARGUMENTS

## Usage

```bash
/paper-implement --paper 2301.04567 --framework jax --section methods
/paper-implement --paper /path/to/diffusion_model.pdf --framework julia --section all
```

## What This Does

1. Fetches or reads the paper (`--paper`)
2. For `methods` or `all`, extracts core equations and algorithmic steps
3. For `methods` or `all`, scaffolds implementation in `--framework` with proper structure, then smoke-runs it
4. For `experiments` or `all`, wires up a minimal experiment reproducing the paper's key result
5. For `experiments` or `all`, notes any discrepancies with reported numbers

**Precision and environment:** give every agent this contract. Execution, tests, reference values and stored results
use float64, complex128 and int64 (JAX: enable x64 before any array is created). A narrower type needs the user's
explicit authorization for a named component, a float64 reference comparison and a disclosed error. Run inside the
project's own environment (`uv run`, or `julia --project=<env>`).

## Section Routing

| `--section` | Loads |
|---|---|
| `methods` | Equation extraction + implementation, then a smoke run (executes without error, finite outputs, expected shapes) |
| `experiments` | Experiment setup + validation against reported numbers; requires an existing implementation of the method (if none, run `methods` first) |
| `all` (default when `--section` is omitted) | Both phases sequentially |

## Framework Delegation

`research-expert`'s methodology-parsing step determines the paper's domain and picks the specialist (see the routing
list above); `--framework` (where applicable) only disambiguates JAX vs. Julia within a numerics-based specialist, not
which specialist handles the paper.
