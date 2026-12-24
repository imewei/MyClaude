---
name: relaxation-spectrum-inference
disable-model-invocation: true
description: "Infers a relaxation spectrum or kinetic rates with honest uncertainty from rheology, DMA, creep or in situ time series: choosing discrete Maxwell modes, a continuous spectrum H(tau) or a parametric form (stretched exponential, Cole-Cole, Havriliak-Negami) from the data type and the question; Tikhonov or maximum-entropy regularisation versus a Bayesian prior; error models; Kramers-Kronig consistency; mode count by cross-validation; which moments to report; A to B to C kinetics. Use for \"relaxation spectrum\", \"how many Maxwell modes\", \"regularised inversion of G' and G''\", \"Bayesian spectrum\". Ridges in tau and beta go to parameter-identifiability; the point fit to jax-optimization-pro."
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Relaxation Spectrum Inference

Workflow for going from relaxation, oscillatory, creep or kinetics data to a spectrum or rate set whose uncertainty matches what the data fix. The inversion is ill-posed: functionals of the spectrum are determined, individual mode times are determined only given a model. Depth: the two references below; priors, label switching and NUTS in [relaxation-kinetics-inference](../bayesian-inference/references/relaxation-kinetics-inference.md) (hub `science-suite:bayesian-inference`); the grid-NNLS method in [spectrum-inversion-and-uncertainty](../constitutive-equations/references/spectrum-inversion-and-uncertainty.md).

## Expert Agent

- **`continuum-mechanics-engineer`** — rheology and DMA data, what a spectrum means constitutively.
- **`statistical-physicist`** — regularisation as a prior, model comparison, sampler behaviour.

## Scope Boundary

Covered: representation choice, regularisation against a prior, error model, data checks, mode count, what to report, multi-step kinetics. Elsewhere: the point fit and `pcov` ([relaxation-fits](../jax-optimization-pro/references/relaxation-fits.md)); whether a parameter is determined, ridges, window effects ([parameter-identifiability](../parameter-identifiability/SKILL.md), [relaxation-identifiability](../parameter-identifiability/references/relaxation-identifiability.md)); LVE limit and SAOS against LAOS ([dma-rheology](../dma-rheology/SKILL.md)); master curves ([harmonic-response-superposition](../harmonic-response-superposition/SKILL.md)); sampler convergence ([mcmc-diagnostics](../mcmc-diagnostics/SKILL.md)); bond-lifetime meaning ([transient-networks-and-can](../transient-networks-and-can/SKILL.md)).

## Pick the representation

| Data | Representation | Caution |
|---|---|---|
| G(t), step strain | M <= 3 modes, or non-negative spectrum on a log grid | Strain ramp at early times; absolute noise floor at late times |
| G'(w), G''(w) | non-negative spectrum, G' and G'' fitted together | Inside the LVE limit only; the window decides which moments exist |
| J(t), creep | retardation spectrum with J_g and t/eta_0 | Terminal slope needs the window to reach flow; do not interconvert numerically |
| DMA E', E'' | as G*, in E units | `E = 2(1 + nu)G`, state nu; temperature sweeps are not spectra |
| One broad monotone decay | KWW, Cole-Cole or Havriliak-Negami | Define the form for the measured quantity; report the time the window fixes, plus the window |
| Cure or exchange conversion | ODE network, not a spectrum | Amplitudes can be negative; one observable cannot order A -> B -> C |

By question: a count of processes needs a continuous spectrum with its band, and a discrete count only with independent evidence; a time against T or composition needs a parametric form; a functional (eta_0, plateau) needs the spectrum and the window check; a prediction for another protocol needs posterior predictive curves, permutation-invariant. Details and error models: `references/representation-and-error-models.md`.

## Ill-posedness and what it does to the uncertainty

- The kernels are smooth: the G'' kernel `x/(1 + x^2)`, `x = w tau`, has FWHM 2.63 in ln tau (1.14 decades). Peaks closer than about that width are not separated by a model-free recovery. This is a heuristic scale for separating peaks: below it, at ratio 4, the width of the spectrum was still recovered and a single mode was rejected in every draw.
- Script (two modes, 5 % noise, 40 points over four decades): at adjacent-time ratio 4 and 1.5 the regularised spectrum shows one peak. With M = 2 imposed, the 90 % range of ln tau over noise draws is 0.10 to 0.14 at ratio 4, but at least 0.9 at ratio 1.5, where the separation is ln 1.5 = 0.41. Tight times at ratio 4 come from assuming M = 2, not from the data alone.
- eta_0 and the strength were recovered to within about 4 % in the same runs (replicate sd of eta_0 under a fixed M = 2: below 1 %). Report functionals, with spread over model choices, not within one.
- The penalty is a prior: eta_0 is biased low as lam grows (about -1 % to -4 % at the discrepancy value, up to -20 % at ten times it).

## Regularisation or prior

Non-negative Tikhonov, `min ‖(K g - d)/d‖^2 + lam^2 ‖D2 g‖^2` with `g >= 0`, is the MAP estimate of a truncated Gaussian smoothness prior with `lam = sigma/s`. Maximum entropy, a Gaussian-process prior on `log g` (length scale in decades) and a sparse prior on weights are other priors on the same problem (table, with penalty rules: `references/regularisation-and-reporting.md`). Rule used here: discrepancy principle with safety 1.2, using sigma from replicates; it raises if no penalty reaches the noise level, which means a wrong error model or inconsistent data. Always repeat with a second rule and report the spread.

## Protocol

1. Fix the data type, window and error model (relative, magnitude and phase, absolute floor, common-mode scale, correlation). Estimate sigma from replicates.
2. Data checks: amplitude sweep, drift, plateau and terminal regime inside the window, joint-fit residual of a non-negative spectrum (Kramers-Kronig consistency).
3. Fit the spectrum on a log grid one decade past the window, at the discrepancy penalty and at 0.3 and 3 times it; add a second regulariser or a Bayesian prior.
4. Choose the mode count on held-out contiguous blocks or protocols, the smaller M within one standard error, or on delta chi-square calibrated by a parametric bootstrap from the M-mode fit (the naive chi-square reference is not guaranteed for a mode count). No by-eye choice.
5. Posterior predictive check, including an unseen protocol ([relaxation-kinetics-inference](../bayesian-inference/references/relaxation-kinetics-inference.md) section 5).
6. Report as in the table below.

## Short runnable check

numpy and scipy only. The asserted version (mode count, window, consistency test, Cole-Cole spectrum, A -> B -> C exchange) is `scripts/spectrum_inference_check.py`.

```python
import numpy as np
from scipy.optimize import nnls

def kernel(w, tau):                                   # G' rows over G'' rows, per unit strength
    x = np.outer(w, tau)
    return np.vstack([x**2 / (1 + x**2), x / (1 + x**2)])

def inverse(w, d, tau, sigma, safety=1.2):            # d = [G', G''], sigma = relative noise
    K, D2 = kernel(w, tau), np.diff(np.eye(tau.size), 2, axis=0)
    scale, best = d.max(), None
    for lam in np.logspace(-3, 3, 25):                # dimensionless: g is in units of max(d)
        g, _ = nnls(np.vstack([K * scale / d[:, None], lam * D2]), np.r_[np.ones(d.size), np.zeros(len(D2))])
        if np.sqrt(np.mean(((K @ (g * scale) - d) / d) ** 2)) > safety * sigma:
            break
        best = g * scale
    if best is None:
        raise ValueError("discrepancy not reachable: error model or data inconsistent")
    return best

rng = np.random.default_rng(0)
w, tau = np.logspace(-2, 2, 40), 10 ** np.arange(-3, 3.01, 0.1)
t_true, g_true = np.array([0.15, 0.6]), np.array([8e3, 4e3])        # two modes, ratio 4
d = kernel(w, t_true) @ g_true * np.exp(rng.normal(0, 0.05, 2 * w.size))
g = inverse(w, d, tau, 0.05)
assert abs(g.sum() / g_true.sum() - 1) < 0.05 and abs(g @ tau / (g_true @ t_true) - 1) < 0.05   # strength, eta_0
```

## What to report

| Quantity | Report when | Otherwise |
|---|---|---|
| Curve (G*(w) or G(t)) with band, inside the window | always | |
| Strength `sum g` | G' reaches its plateau in the window | not determined; the data give `G'(w_max) <= sum g` (liquid) |
| `eta_0 = sum g tau` | slopes 2 and 1 of G' and G'' seen at the lowest frequency | not determined; the data give `G''(w_min)/w_min <= eta_0` (data above 3 rad/s only: the fitted eta_0 varied over a factor of about 90 in the script, mostly from the 0.3 lam_d fits, the bound was 0.37 of the true value) |
| Strength-weighted mean and sd of ln tau | window brackets the spectrum | state the window |
| `J_e0` | rarely; tail-dominated; with a penalty sweep | omit |
| Individual `g_i`, `tau_i` | M fixed on independent grounds | the interval across M, or omit |

Absolute moduli carry a common-mode scale error (gap, trimming) that no fit reduces.

## Established, heuristic, open

- **Established:** the kernels and moments; ill-posedness of the inversion; Tikhonov as a MAP estimate; the naive chi-square reference for the gain between mode counts is not guaranteed (non-regular problem: the new mode's time is undefined at zero weight); A -> B -> C rates are exchangeable with free responses.
- **Heuristic:** the discrepancy safety factor, the one-standard-error rule, bootstrap calibration of delta chi-square, resolution thresholds, all numbers from the script (one configuration).
- **Open:** how many modes a given dataset resolves; coverage of posterior bands under correlated noise; priors that encode a physical mechanism.

## Pitfalls

| Pitfall | Fix |
|---|---|
| Counting peaks of H as modes | Peak count is not a mode count |
| `tau_i` with an error bar from one M | Interval across M, or the set of fits at the noise level |
| Penalty chosen by eye or by smoothness | A named rule, and the moments at 0.3 and 3 times it |
| sigma taken from the fit residual | Replicates |
| eta_0 or J_e0 reported without the terminal regime | State the window; give the bound `G''(w_min)/w_min`, not the fitted value |
| NNLS on a kinetics curve with an intermediate | ODE network with free-sign amplitudes |
| Cole-Cole modulus used for a liquid | It has no finite eta_0 (`references/representation-and-error-models.md`) |

## Further reading in this skill

- `references/representation-and-error-models.md`: data-type table, parametric forms and their spectra, error models, data checks including the Kramers-Kronig residual, A -> B -> C. Open before choosing a representation or a likelihood.
- `references/regularisation-and-reporting.md`: penalty methods and rules, what the data fix, mode-count measurements, NumPyro and ArviZ sketch with the 1.x API facts. Open before regularising, choosing M, or building the Bayesian model.
- `scripts/spectrum_inference_check.py`: the asserted example behind the numbers (about 1 minute).

## Delegation

Hub: `science-suite:bayesian-inference` for sampling and priors, `science-suite:continuum-mechanics-and-rheology` for the constitutive side. Aging and waiting-time scaling: [glass-and-collective-dynamics](../glass-and-collective-dynamics/SKILL.md). Choosing a functional form from data: [equation-discovery](../equation-discovery/SKILL.md). Using a recovered mode set as memory variables in a time-domain model: [memory-variable-dynamics](../memory-variable-dynamics/SKILL.md). Exchange times from coarse-grained simulation, to compare with a spectrum: [vitrimer-bond-swap-simulation](../vitrimer-bond-swap-simulation/SKILL.md).
