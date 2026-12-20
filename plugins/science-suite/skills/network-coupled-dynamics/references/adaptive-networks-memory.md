# Adaptive Networks as Models of Adaptive Materials

Reference for **network-coupled-dynamics**. A network whose edges (bond strengths, stiffnesses, conductances) change on a slow timescale in response to the fast dynamics on its nodes is a dynamical-systems model of a material that encodes and retains a training history. This file covers the two-layer formulation, the timescale ratio, basins as stored memories, and the bifurcation view of retention and capacity. Learning rules themselves (coupled learning, contrastive Hebbian rules, memory-formation protocols for disordered solids) belong to `physical-learning-systems`; the aging physics of glasses to `glass-and-collective-dynamics`; bond-exchange stress closures to `transient-networks-and-can`.

## 1. Two-layer formulation

Fast node variables `x_i` (phases, positions, node potentials) and slow edge variables `w_e` (stiffness, conductance, bonded fraction):

- Fast: `x_dot = F(x; w)`.
- Slow, local: `w_dot_e = epsilon * Phi_e(w_e, x_i, x_j)` for edge `e = (i, j)`. A local rule uses only the edge's own state and its two endpoints.

Two common modelling choices (choices, not laws):

- **Leaky correlation rule:** `w_dot_e = epsilon * (g(x_i, x_j) - w_e)`, with `g` a bounded coactivity measure (for phase oscillators, `cos(theta_i - theta_j)` is a typical choice). Without the leak term, a purely Hebbian `w_dot = epsilon * g` is unstable (positive feedback); use decay, hard bounds `w_min <= w <= w_max`, or normalisation.
- **Bond kinetics with load-dependent breakage:** `w_dot_e = k_a (w_max - w_e) - k_d(f_e) w_e` with the Bell form `k_d(f) = k_d0 * exp(f * x_b/(k_B T))` and `f_e` the force on edge `e` computed from the fast state. The "training signal" is the edge's own strain or force. This is the structure-kinetics law of `nonlinear-dynamics/references/history-dependent-models.md` applied per edge.
- Rules built from a free state and a clamped state (coupled or contrastive learning) need two states per update and are not a single local ODE of this form; see `physical-learning-systems`.

Physical bonds act equally on both ends, so `w_e` is symmetric: `W = W^T`. A symmetric rule keeps `W` symmetric, the Laplacian spectrum real, and (for gradient fast dynamics) an energy function available. Directed adaptation rules do not.

## 2. The timescale ratio controls what a memory is

Fast relaxation time at frozen weights, `tau_x`: the inverse of the slowest stable eigenvalue of the fast Jacobian. For `x_dot = -sigma L x`, `tau_x = 1/(sigma * lambda_2)` with `lambda_2` the algebraic connectivity (the zero mode is neutral). Adaptation time `tau_w = 1/epsilon`.

| Regime | Behaviour | Consequence |
|---|---|---|
| `tau_w >> tau_x` | Fast variables sit on an attractor of the frozen-weight dynamics; `w` drifts under the fast-averaged rule `w_dot = epsilon * <Phi>_x(w)` (averaging principle, for a fast attractor with a unique invariant measure) | Memory lives in `w`. Read it with a probe lasting `>> tau_x` and `<< tau_w` |
| `tau_w ~ tau_x` | No separation | Treat `(x, w)` jointly; frozen-weight stability results (master stability function, basin counts) do not apply |
| `tau_w << tau_x` | Edges follow instantaneous correlations | No memory beyond the fast variables |

Measure both timescales: `tau_x` from the relaxation after a small perturbation at fixed `w`; `tau_w` from the decay of an imprinted `w` pattern at zero drive. For the leaky rule with constant target `g`, training for time `T` gives exactly `w(T) = g + (w(0) - g) exp(-epsilon T)`: memory strength grows as `epsilon * T` for `epsilon T << 1` and saturates after `T ~ tau_w`; after training stops, a leak erases it with the same `tau_w`. When the stored state is a bond population, retention is set by the zero-load rate `k_a + k_d0`.

The master stability function (`SKILL.md`) needs a fixed Laplacian. With adaptive weights apply it quasi-statically, `L(w(t))`, only when `tau_w >> tau_x`.

## 3. Basins as stored memories

For frozen `w`, the fast dynamics have attractors `A_1, ..., A_K` with basins `B_k`. **Write**: change `w` so that a target state becomes an attractor with a basin larger than the expected perturbation. **Read**: relax from a perturbed or probed initial condition and record which attractor is reached. Estimate basin fractions by sampling initial conditions (`vmap` over states in JAX): `f_k = n_k/n` with standard error `sqrt(f_k (1 - f_k)/n)`. Check that a reached state is an attractor by extending the integration and varying the ramp rate, since slow transients mimic attractors.

**Pattern capacity in the Hopfield analogy.** For symmetric Hebbian couplings `w_ij = (1/N) sum_mu xi_i^mu xi_j^mu` (zero diagonal) and random unbiased patterns, retrieval fails for `P/N` above about 0.138 in the limit `N -> infinity` at zero temperature. This is an analogy for materials, not a transferable number: a physical network has far fewer independently adjustable couplings per element, correlated patterns, noise and bounded weights.

```python
import numpy as np

rng = np.random.default_rng(0)
N = 400
def retrieval(P, flip=0.05, sweeps=30):
    xi = rng.choice([-1, 1], size=(P, N))
    W = (xi.T @ xi) / N; np.fill_diagonal(W, 0.0)         # symmetric Hebbian couplings, zero self-coupling
    ov = []
    for mu in range(min(P, 20)):
        s = xi[mu] * np.where(rng.random(N) < flip, -1, 1) # corrupted cue
        for _ in range(sweeps):                            # asynchronous zero-temperature updates
            old = s.copy()
            for i in rng.permutation(N):
                h = W[i] @ s; s[i] = 1 if h > 0 else (-1 if h < 0 else s[i])
            if np.array_equal(s, old): break
        ov.append(abs(xi[mu] @ s) / N)
    return np.mean(ov)
for P in (10, 30, 40, 50, 56, 60, 80, 120):
    print("P/N = %.3f  mean final overlap %.3f" % (P / N, retrieval(P)))
```

Observed when run (numpy 2.5, seed 0, one realisation): mean final overlap 1.000 at `P/N` = 0.025 and 0.075, 0.975 at 0.100, 0.980 at 0.125 and 0.140, 0.946 at 0.150, 0.585 at 0.200, 0.310 at 0.300. Retrieval degrades sharply between `P/N` = 0.15 and 0.2 at `N` = 400, consistent with the 0.138 threshold given finite-size rounding.

**Hysteron networks** store configurations of bistable elements, not pattern overlaps. Which of the `2^N` configurations are reachable is set by the thresholds and interactions; see return-point memory and its failure modes in `nonlinear-dynamics/references/history-dependent-models.md`.

## 4. Bifurcation view of retention and capacity

Treat the slow variables as control parameters of the fast subsystem, `mu = mu(w)`.

- **Folds bound memories.** Coexisting attractors exist between saddle-node (fold) bifurcations; a stored state is erased when `mu` crosses the fold at which its branch disappears. A hysteresis loop is the region between two folds. Locate folds by continuation (`science-suite:bifurcation-analysis`), not by brute-force sweeps.
- **Normal form** `x_dot = mu - x^2` (`mu > 0`): fixed points `x = +-sqrt(mu)`. The stable one has relaxation rate `2 sqrt(mu)`, so relaxation slows as `mu^(-1/2)` towards the fold (critical slowing down; an observable warning that a memory is near its edge). With `x_dot = -V'(x)`, `V = -mu x + x^3/3`, the barrier is `Delta V = (4/3) mu^(3/2)`.
- **Retention under noise.** For `x_dot = -V'(x) + sqrt(2D) xi(t)` and `Delta V >> D` the mean escape time scales as `exp(Delta V / D)` (Kramers; the prefactor depends on the curvatures at the well and the barrier). A stored state with `Delta V` of a few `k_B T` is lost within experiments; one with `Delta V >> k_B T` is effectively permanent on the experimental timescale but can still age by slow structural change.
- **Operational capacity** (a definition, not a theorem): the number of attractors that the chosen readout distinguishes, each with a basin larger than the read-out perturbation and a retention time longer than the experiment. Count it versus the control parameters and the noise level.

## 5. Write / read / erase recipe

1. Fix the observable and a probe amplitude small enough not to change `w` (check by repeating the probe).
2. Write: apply the training input for `T_train`; vary `T_train` and amplitude; expect `w` to grow as `1 - exp(-epsilon T_train)` for the leaky rule.
3. Rest for `t_r`; vary `t_r` to measure retention.
4. Read: compare the probe response of the trained and an untrained copy; use the same protocol for both.
5. Erase or rejuvenate: large-amplitude drive or raised breakage rate `k_d`; confirm that the original response returns.

## 6. Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Hebbian rule without decay or bounds | Weights diverge | Add leak, bounds or normalisation |
| Probe comparable to training | Reading changes the memory | Reduce the probe; repeat it |
| Slow transient read as an attractor | State drifts under longer integration | Extend `T`; ramp-rate series |
| Master stability function with fast adaptation | Wrong stability verdict | Use only for `tau_w >> tau_x` |
| Few initial conditions | Basin fractions uncertain | Report binomial errors; increase `n` |
| Quoting Hopfield capacity for a material | Overstated capacity | Count attractors the readout resolves |

## 7. Inference

Functional forms of `Phi` from macroscopic data: `equation-discovery/references/history-dependent-sindy.md`. Rates and relaxation times with uncertainty: `bayesian-inference/references/relaxation-kinetics-inference.md`.
