---
name: graph-theory
disable-model-invocation: true
description: Graph theory foundations — spectral graph theory, graph algorithms, and network topology metrics. Use when the task requires reasoning about a graph/network structure itself (spectral properties, centrality, connectivity, community structure) rather than a specific application domain (GNNs, coupled oscillators, FEM meshes) that happens to use a graph representation.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Graph Theory

Cross-cutting graph-theoretic foundations used across GNN, network-dynamics, and mesh-representation work.

## Expert Agents

Consulted by multiple agents depending on the application: `neural-network-master` (GNN architecture), `nonlinear-dynamics-expert` (coupled-oscillator network topology), `continuum-mechanics-engineer` (FEM mesh connectivity).

## Core Concepts

| Concept | Definition | Application |
|---------|------------|-------------|
| Adjacency/Laplacian matrix | `A` (connections), `L = D - A` (degree-adjacency) | Spectral clustering, GNN message passing, diffusion on networks |
| Spectral graph theory | Eigenvalues/eigenvectors of `L` | Graph partitioning (Fiedler vector), synchronization thresholds in coupled-oscillator networks |
| Centrality measures | Degree, betweenness, eigenvector centrality | Identifying influential nodes in a network |
| Connectivity | Vertex/edge connectivity, connected components | Percolation threshold (structural side — see `science-suite:glass-and-collective-dynamics` for the statistical-mechanics side), network robustness |
| Community structure | Modularity, spectral/hierarchical clustering | Detecting mesoscale structure in large networks |

## Spectral Graph Theory Quick Reference

- For an undirected graph with nonnegative edge weights (zero-weight edges do not connect vertices: count components of the positive-weight support graph; symmetric positive semidefinite `L`; a general directed `L` can have complex eigenvalues, so the ordering and counting rules below do not carry over), the combinatorial Laplacian `L = D − A` has smallest eigenvalue 0 with eigenvector all-ones (the symmetric normalized Laplacian instead has the degree-weighted zero mode D^(1/2)·1); the number of zero eigenvalues equals the number of connected components.
- The second-smallest eigenvalue (algebraic connectivity, "Fiedler value") governs how well-connected a graph is — small values indicate near-disconnection or bottlenecks; its eigenvector (Fiedler vector) gives a natural graph bipartition for spectral clustering.
- For coupled-oscillator networks, the Laplacian eigenvalue spectrum supplies the network-structure input to synchronization stability, which is evaluated with the master stability function (that also needs the oscillator dynamics and coupling Jacobians) — this is the graph-theory input `nonlinear-dynamics-expert` needs for synchronization analysis.

## Application-Specific Delegation

| Application | Delegate To | This skill provides |
|-------------|-------------|------------------------|
| GNN architecture (message passing, pooling) | `neural-network-master` | Adjacency/Laplacian formalism underlying message-passing operators |
| Coupled-oscillator synchronization | `nonlinear-dynamics-expert` | Laplacian spectrum for master-stability-function analysis |
| FEM mesh connectivity/quality | `continuum-mechanics-engineer` | Graph representation of mesh topology, connectivity checks |
| Julia-native GNN implementation | `julia-ml-hpc` | GNNGraphs.jl's graph representation conventions |

This skill is deliberately thin — it holds the shared mathematical vocabulary so the 4 application-specific agents above don't each re-explain spectral graph theory independently. Route here first when a question is about the graph structure itself, then to the application-specific agent for what to do with it.
