---
name: parameter-identifiability
disable-model-invocation: true
description: "Decides whether the parameters of a fitted relaxation, creep, aging or scattering-correlation model are determined by the data, and what to do when they are not: structural versus practical identifiability, sensitivity (Jacobian) rank, Fisher information and condition number, sloppy models, profile-likelihood intervals, reparameterisation, the stretched-exponential tau-beta ridge, non-unique multi-mode Maxwell spectra, prior-dominated posteriors. Use for \"are my parameters identifiable\", \"singular or huge covariance\", \"tau and beta are correlated\", \"profile likelihood\", \"how many modes can I fit\". Producing the fit goes to jax-optimization-pro; sampling and priors go to bayesian-inference."
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Parameter Identifiability

A converged fit with finite error bars does not show that a parameter is determined: a ridge in the likelihood gives a perfect fit and an arbitrary value. This skill decides, for a model already chosen, which parameters the data fix, how to show it, and what to report or change when they do not. Examples are relaxation, creep, aging and g₂ fits; the method is general.

## Expert Agent

- **`statistical-physicist`** — likelihood geometry, profile likelihood, sampler behaviour on ridges.
- **`continuum-mechanics-engineer`** — relaxation spectra and rheology models whose parameters are being tested.

## Scope Boundary

Covered: the decision "is this parameter determined, and if not, what now". Producing the fit and its covariance: [jax-optimization-pro](../jax-optimization-pro/SKILL.md) ([relaxation-fits](../jax-optimization-pro/references/relaxation-fits.md)). Counting statistics, Poisson fits, covariance recipes: [data-analysis](../data-analysis/references/uncertainty-and-bayesian-fits.md). Priors, label switching, posterior checks: [relaxation-kinetics-inference](../bayesian-inference/references/relaxation-kinetics-inference.md) (hub `science-suite:bayesian-inference`); convergence: [mcmc-diagnostics](../mcmc-diagnostics/SKILL.md). Choosing the functional form: [equation-discovery](../equation-discovery/SKILL.md).

## Definitions and assumptions

Data y_i = f(t_i; θ) + ε_i, ε_i independent Gaussian with known σ_i that does not depend on θ. S_ij = ∂f(t_i)/∂θ_j, J = S/σ (row-scaled), χ²(θ) = Σ r_i², r_i = (y_i − f_i)/σ_i. Poisson counts, correlated noise and unknown σ: [fim-and-profile-likelihood](references/fim-and-profile-likelihood.md).

| Term | Definition | Test |
|---|---|---|
| Structural | distinct θ give distinct curves f(·;θ), for noise-free data on a rich design | rank of S (SVD of J); smallest singular value near machine precision means exact degeneracy |
| Practical | with this window, noise and n, the confidence set for θ_k is bounded on both sides | profile likelihood crosses the threshold on both sides inside the admissible range |
| Fisher information | F = JᵀJ; unbiased estimators obey Cov ≥ F⁻¹ (Cramér-Rao); cond(F) = (s_max/s_min)² of J | sd = √diag(F⁻¹), correlations, eigen-spectrum in log or dimensionless parameters |
| Sloppy | eigenvalues of F spread over many decades; stiff directions are fixed, sloppy ones are not, and eigenvectors mix parameters | spectrum without a gap; report stiff combinations and predictions |
| Profile | Δ(ψ) = χ²_prof(ψ) − χ²_min, nuisance parameters re-minimised at each fixed ψ | interval Δ ≤ 3.84 (pointwise, 95%); Δ ≤ χ²_p (7.81 for p = 3) for simultaneous intervals |

Structural identifiability is necessary, not sufficient. F is local and depends on units; the profile is the nonlinear check. Thresholds are asymptotic (Wilks); they fail on a boundary or for an unidentified nuisance parameter (reference).

## Protocol

1. State the model, parameterisation (logs for positive quantities), bounds, noise model, and what is known independently (amplitude, baseline). Check reduced χ² near 1 first.
2. Structural check: SVD of J at two or three generic θ.
3. Local check: sd and correlations from F⁻¹ at θ̂; spectrum and the sloppiest eigenvector. It can show a problem; it cannot clear a parameter.
4. Profile each parameter that is reported, and each derived quantity (mean time, a product g·τ) after reparameterising so it is a coordinate. Continuation from θ̂ with warm starts; record the nuisance values at each edge and whether a bound is hit.
5. Classify each profile (closed and symmetric, closed and asymmetric, one-sided, flat, closed by a bound) and apply the decision table.
6. Bayesian fit: compute contraction and run the prior-sensitivity check; report prior-dominated parameters as such.
7. Report the interval type and threshold, window, noise, and the parameters that are not determined.

## Decision table: symptom, check, remedy

| Symptom | Check | Remedy |
|---|---|---|
| `pcov` singular, NaN or infinite | SVD of J at θ̂ | exact zero singular value: structural, so fit the product (a·b → c) or fix one parameter independently; otherwise next rows |
| Huge standard errors in raw units, modest in log | cond(F) in log parameters; unit-diagonal cond | fit and report ln-parameters; compare conditions only inside one parameterisation |
| Correlation above 0.95 in magnitude between τ and β, A and τ, or Γ and α | sloppiest eigenvector; profile of each member | extend the window to about τ or beyond; fix the amplitude from an independent plateau; use a time defined inside the data; report the stiff combination |
| Different starts give different (τ, β) with equal χ² | multistart, then continuation profile | report the profile interval (asymmetric), not one point; use bounds only if physically justified and stated |
| Profile stays below the threshold, or crosses on one side only | which side; nuisance values at the end | one-sided limit or "not determined"; add data or fix a parameter |
| Profile closes only at a box bound or prior edge | print the bound and the nuisance there | report as limited by the bound; widen it and re-profile |
| Wald ± interval differs from the profile, is symmetric around an impossible value, or the profile is lopsided | coverage simulation (simulate from the fit, refit, count) | report the profile interval, drop ± |
| Mode times or weights change with M or start, swap order, or per-mode posteriors are bimodal | spectrum spread; profile one τ_i (move ln τ_i by ±0.3, refit the rest) | fewer modes; permutation-invariant summaries (G(t) band, strength-weighted mean ln τ); choose M by held-out curves, not by a likelihood-ratio test |
| ⟨τ⟩ unstable while the 1/e time is stable, or the reverse | profile widths of ln τ, ln⟨τ⟩ and a local time on this window | report the time the window constrains and say so (the mean time beats τ only when the early decay is missing and A is free); compare samples only on the same window |
| Posterior near the prior; contraction below about 0.5 or mean moves with the prior; R-hat and ESS fine | prior-sensitivity run | report "prior-dominated" with the prior; add data or an independent constraint; do not quote its posterior mean |
| Window ends before τ, the slowest mode, or the terminal flow | sweep t_max of sd(ln τ) at the working value | extend to about τ, or report a bound and the well-determined quantity (creep: only J_i/τ_i + 1/η) |
| Few counts, or correlated points (multi-tau, pixel splitting) | F with weights 1/λ (Poisson); block bootstrap | Poisson likelihood; treat diag-only intervals as optimistic |

## Short runnable check

Numpy only; `S` is the (n, p) sensitivity matrix at θ̂ (analytic, finite differences, or `jax.jacfwd`).

```python
import numpy as np

def fim_check(S, sigma, names):
    """Singular values, cond(F), sd and correlations from F = J^T J; stops on a structural null direction."""
    J = S / np.broadcast_to(sigma, (S.shape[0],))[:, None]
    _, s, Vt = np.linalg.svd(J)
    if s[-1] < 1e-10 * s[0]:
        print("structural degeneracy, null direction:", dict(zip(names, np.round(Vt[-1], 3).tolist())))
        return None
    C = np.linalg.inv(J.T @ J)
    sd = np.sqrt(np.diag(C))
    print(f"cond(F) = {(s[0] / s[-1]) ** 2:.3g};", ", ".join(f"sd({n}) = {v:.3g}" for n, v in zip(names, sd)))
    return C / np.outer(sd, sd)
```

The full run, with profile likelihood for τ and β in a wide and a short window, Wald against profile coverage, reparameterisations, a Maxwell mode sum, a prior-sensitivity grid and a design step, all asserted: `python3 scripts/stretched_exp_identifiability.py` (about 40 s).

## Established, heuristic, open

- **Established:** structural and practical identifiability; F, Cramér-Rao, Wilks thresholds; profile invariance under monotone reparameterisation; ill-posedness of recovering modes from noisy decays; sloppy spectra.
- **Heuristic:** thresholds on cond(F), ρ and contraction; "window must reach about τ" and "adjacent mode times at least a factor 10 apart" come from the run at 1% noise and 40 points, not from a law. Test them with your own noise and grid.
- **Open or case-specific:** how many modes a given dataset resolves; identifiability of non-stationary (aging) data from a single curve; coverage of profile intervals with correlated noise.

## Pitfalls

- cond(F) read in raw units (A, ln τ and β share no units); ± errors on a ridge; a Wald interval for τ made by exponentiating one for ln τ.
- A profile run from one start: local minima fake a closed profile. Keep Δ ≥ 0 and check from a second start.
- Naming a window-free "best-determined time", or offering good R-hat and ESS as evidence of identifiability.

## Further reading in this skill

- [fim-and-profile-likelihood](references/fim-and-profile-likelihood.md): exact definitions, Fisher information for Gaussian and Poisson noise, Cramér-Rao attainment, profile procedure, thresholds including unknown σ, Wald against profile, JAX sketch. Open before computing or reporting an interval.
- [relaxation-identifiability](references/relaxation-identifiability.md): stretched-exponential ridge, window sweep, reparameterisations, mode-sum non-uniqueness, creep and aging, design step. Open when a relaxation, creep or g₂ fit is the subject.
- [bayesian-contraction-and-priors](references/bayesian-contraction-and-priors.md): contraction, prior-sensitivity protocol, posterior against profile, NumPyro sketch. Open for a Bayesian fit.
- `scripts/stretched_exp_identifiability.py`: the asserted example behind the tables in the references.

## Delegation

Hub: `science-suite:bayesian-inference`. Aging kinetics and waiting-time scaling: [glass-and-collective-dynamics](../glass-and-collective-dynamics/SKILL.md). Computing g₂ or two-time maps: [correlation-computational-methods](../correlation-computational-methods/SKILL.md). Viscoelastic spectra and DMA models: [dma-rheology](../dma-rheology/SKILL.md). Planning interval widths and specimen numbers: the experiment-designer skill's `references/precision-planning.md` in the research-suite plugin.
