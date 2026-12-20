# Design-phase examples for soft-matter and history-dependent studies

Worked examples for the design checklist in `SKILL.md`. The full design workflow for memory, aging and in situ scattering studies (controls, order, dose, run plans) is in `../../experiment-designer/references/`; this file covers the statistical planning that surrounds it.

Contents: 1 Unit of replication; 2 Quantities that are ratios; 3 Few specimens; 4 Many correlated outcomes; 5 What to pre-register for a memory study.

## 1. Unit of replication: specimens, not scans

Structure: batch, specimen, spot or scan, frame. The claim is about specimens, so the specimen is the experimental unit. Scans on one specimen share its preparation and history, so they are not independent evidence about the claim.

Simulation of two arms with no true difference in `ln(tau)`, four specimens per arm, five scans per specimen, specimen spread 0.15 and scan noise 0.05 (both in `ln(tau)`), 4000 repetitions, seed 0:

```python
import numpy as np
from scipy import stats


def false_positive_rates(n_spec=4, n_scan=5, s_spec=0.15, s_scan=0.05, n_sim=4000, seed=0):
    """Two arms with no true difference in ln(tau). Compare a Welch test on all scans with one on specimen means."""
    rng = np.random.default_rng(seed)
    hit_scans = hit_means = 0
    for _ in range(n_sim):
        arms = []
        for _arm in range(2):
            spec_mean = rng.normal(0.0, s_spec, n_spec)  # specimen-to-specimen spread
            arms.append(spec_mean[:, None] + rng.normal(0.0, s_scan, (n_spec, n_scan)))  # scan noise
        hit_scans += stats.ttest_ind(arms[0].ravel(), arms[1].ravel(), equal_var=False).pvalue < 0.05
        hit_means += stats.ttest_ind(arms[0].mean(1), arms[1].mean(1), equal_var=False).pvalue < 0.05
    return hit_scans / n_sim, hit_means / n_sim
```

Result: testing all scans as independent rejects a true null in 41% of runs at a nominal 5%; testing specimen means rejects in 3.8%. Treating scans as replicates gives intervals that are too narrow and false positives that look like findings. Plan the sample size on the specimen count; use a mixed-effects model with a specimen random effect, or reduce to one value per specimen first.

## 2. Quantities that are ratios

Relaxation times, rates and moduli are positive and usually vary multiplicatively between specimens and conditions. Analyse `ln(tau)` unless there is a reason not to (a heuristic), and state the effect as a ratio with its interval (illustrative numbers: "training lengthened `tau` by a factor of 1.8, 95% interval 1.3 to 2.5"), not as Cohen's `d`. Set the minimum meaningful ratio from the decision the study informs.

## 3. Few specimens

- With three or four specimens per arm, an estimate and its interval carries more information than a significance verdict; show every specimen's value.
- An exact two-sided permutation test of two arms of three specimens each has 20 arrangements, so its smallest possible p-value is 0.10; four per arm gives 70 arrangements and a smallest p-value of about 0.029. A design that cannot reach the planned threshold is a design error to fix before the run.
- A standard deviation from three specimens is known only to between 0.52 and 6.3 times its estimate (95%, 2 degrees of freedom). Plan sample size on an upper bound, or re-plan after the first specimens (`../../experiment-designer/references/precision-planning.md`).

## 4. Many correlated outcomes

A scattering run gives an outcome at many `q` values, waiting times or windows. Do not test each and correct afterwards as if independent. Pre-specify one summary (for example a relaxation time from a joint fit across `q`, or the exponent of its `q` dependence) as the primary outcome, and treat the rest as exploratory or as a family with a stated correction.

## 5. What to pre-register for a memory study

The read-out and its retention metric; the controls (untrained, idle aging, drift, positive, negative); the number of specimens per arm and how they are assigned; the order or counterbalancing rule and the seed; the relaxation model and the comparison with a multi-mode fit, with its criterion; exclusion rules for frames and specimens; the threshold that counts as a change, as a ratio and in units of specimen spread. File it before the first specimen is measured; log amendments with date and reason.
