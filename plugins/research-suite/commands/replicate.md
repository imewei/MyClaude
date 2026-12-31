---
name: replicate
description: End-to-end replication of a paper's reported numbers by fetching the paper, extracting its claims, implementing in JAX or Julia, and marking each claim pass or fail against the reported value within --tolerance, ending in a replication report. To only implement the method without a pass/fail check, use /paper-implement.
argument-hint: "[--paper arxiv-id|doi] [--tolerance 0.01] [--framework jax|julia]"
allowed-tools: ["Read", "Write", "Edit", "Bash", "WebFetch", "WebSearch"]
---

# /replicate — End-to-End Paper Replication

Routes to `research-expert` (claim extraction and replication design) → the specialist matching the paper's method
(agent `science-suite:jax-pro`, agent `science-suite:julia-pro`, agent `science-suite:continuum-mechanics-engineer`,
agent `science-suite:statistical-physicist`, agent
`science-suite:pinn-engineer`, or agent `science-suite:simulation-expert` — implementation) →
`dev-suite:quality-specialist` (numerical validation gates).

If a named agent is not installed (its suite is missing), say so and do that step in this session.

**Arguments:** $ARGUMENTS

## Usage

```bash
/replicate --paper 2301.04567 --framework jax --tolerance 0.01
/replicate --paper 10.1038/s41586-021-03819-2 --framework julia --tolerance 0.05
```

## What This Does

1. Fetches paper via arXiv ID or DOI
2. `research-expert` extracts falsifiable claims, key numerical results, and designs the replication plan
3. The specialist matching the paper's method implements the core method (agent `science-suite:jax-pro`/agent
   `science-suite:julia-pro` for general
   numerics, agent `science-suite:continuum-mechanics-engineer` for FEM/rheology/materials, agent
   `science-suite:statistical-physicist` for
   stat-mech/glass/physical-learning, agent `science-suite:pinn-engineer` for physics-informed neural PDEs, agent
   `science-suite:simulation-expert`
   for MD/HPC particle simulation)
4. `dev-suite:quality-specialist` validates numerical outputs against reported numbers within `--tolerance`
5. Produces a replication report noting exact match, within-tolerance match, or deviation

**Precision and environment:** give every agent this contract. Execution, tests, reference values and stored results
use float64, complex128 and int64 (JAX: enable x64 before any array is created). A narrower type needs the user's
explicit authorization for a named component, a float64 reference comparison and a disclosed error. Run inside the
project's own environment (`uv run`, or `julia --project=<env>`).

## Tolerance

`--tolerance` is the relative error threshold (default `0.01` = 1%), applied to each claim separately: |computed −
reported| / |reported| for a scalar, relative L2 error for a vector or field. When the reported value is zero or near
zero, relative error is undefined or unstable, so before any computed result is seen the replication plan fixes, per
claim, the cutoff below which an absolute tolerance replaces the relative one, and that absolute tolerance. Every claim
must pass its own criterion; do not pool claims into one metric. Results within tolerance are marked ✓; deviations are
flagged with the actual vs reported values.

## Turn Strategy

Claim extraction and implementation run as separate turns to avoid context overflow on large papers. Only the active
turn's context loads into the window.
