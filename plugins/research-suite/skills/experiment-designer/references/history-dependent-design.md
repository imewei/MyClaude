# Designs for history-dependent materials

For claims about memory, aging, training or physical learning in polymer networks, nanocomposites, glasses and gels. The response depends on preparation and protocol history, so protocol order, waiting time and the read itself are experimental factors. Technical detail on the materials and on analysis lives in the science-suite hubs (`science-suite:statistical-physics-hub` for aging, glassy dynamics and physical learning; `science-suite:continuum-mechanics-and-rheology` for DMA, rheology and transient networks); this file covers design only.

Contents: 1 Memory claims; 2 Physical-learning claims; 3 Order, counterbalancing and reset; 4 Replicates; 5 Drift and aging controls; 6 History record; 7 Where these go in `08_evidence.md`.

## 1. Memory claims

"Memory" needs every row below. A row you cannot fill is a stated limitation of the claim, not a detail to skip.

| Element | Specify | Alternative it rules out |
|---|---|---|
| Write protocol | variables and levels (strain amplitude, temperature, waiting time, number of cycles), and the zero of age | none; this is the intervention |
| Read-out | a measurement that is not the write protocol, weak enough not to rewrite the state (confirm with a linear-regime check) | reading the training back as "memory"; the read overwriting the state |
| Ordinary-aging control | specimen with the same preparation, elapsed time and temperature, no training | a feature produced by aging alone |
| Drift control | a reference step repeated at fixed intervals in every session | instrument or environment drift |
| Positive control | a specimen class or protocol with documented memory for this read-out | a read-out or pipeline that cannot see memory |
| Negative control | untrained specimen, or the same total exposure with the order scrambled | an effect of total exposure rather than of the specified history |
| Fading | the variable that erases it (waiting time, temperature excursion, noise amplitude, number of reads) at three or more levels, log-spaced for time | a memory that was never tested for loss |

Define the retention metric before the run (for example the read-out feature amplitude divided by its value right after training). A memory that was never seen to fade under any tested condition is untested against fading, not permanent. Typical read-outs, as examples and not a list to copy: an amplitude sweep after training at amplitude `gamma_t`, looking for a feature at `gamma_t`; a two-step temperature history read by relaxation (Kovacs-type); reversal-point returns in a hysteresis loop (return-point memory). Positive controls come from the Stage 4 table, for example a filled elastomer for stress-softening history or a glass for Kovacs-type response, if those match the read-out.

## 2. Physical-learning claims

Separate "the material changed" from "the material learned the task". A modulus shift after training shows the first only.

- **Task and metric.** Fix the input-output mapping, the output quantity and one metric with a direction and a threshold before training.
- **Baselines.** Untrained specimen; time-matched idle specimen (same elapsed time and temperature, separates learning from aging); a conventional-optimisation reference (the best a tuned model or a digitally optimised design of the same material class achieves, as an anchor); training on shuffled or wrong targets with the same protocol length.
- **No-training control.** The idle specimen above, measured with the same test inputs on the same schedule.
- **Out-of-distribution inputs.** Test inputs outside the training set in value range or in kind, plus held-out inputs inside it. Report in-distribution and out-of-distribution metrics separately; improvement on training inputs only is a changed material, not a learned task.
- **Retention and forgetting.** After a second task, re-test the first.

## 3. Order, counterbalancing and reset

Protocol order is a confound whenever history persists. Counterbalancing (Latin square or crossover) assumes the effect of a step washes out before the next. In a memory material carryover can be the effect, so:

- Run several protocols on one specimen only when a reset is verified: a reset protocol (thermal anneal, rejuvenation) followed by a read-out that returns to the reference state within noise.
- Otherwise assign one protocol sequence per fresh specimen, at random, blocked by synthesis batch and preparation day.
- Make order itself a factor: put A then B and B then A on separate specimens, since the difference is a history-dependence result.
- Record the seed and the realised order in the run log.

```python
import numpy as np


def balanced_latin_square(k):
    """Rows are protocol sequences. Even k: each protocol directly follows every other equally often.
    Odd k: the reversed rows are appended (2k sequences) to get the same property."""
    first, lo, hi = [0], 1, k - 1
    while len(first) < k:
        first.append(lo)
        lo += 1
        if len(first) < k:
            first.append(hi)
            hi -= 1
    rows = np.array([[(c + r) % k for c in first] for r in range(k)])
    return rows if k % 2 == 0 else np.vstack([rows, rows[:, ::-1]])


def assign(n_specimens, k, seed):
    """Random assignment of sequences to specimens; every row is used before any repeats."""
    rng = np.random.default_rng(seed)
    sq = balanced_latin_square(k)
    idx = np.concatenate([rng.permutation(len(sq)) for _ in range(-(-n_specimens // len(sq)))])
    return sq[idx[:n_specimens]]
```

Run for `k` from 3 to 6: every ordered pair `(a, b)` occurs equally often.

## 4. Replicates

The specimen is the unit of replication. Structure: batch, specimen, spot or scan, frame. Repeated scans or frames on one specimen estimate instrument and spot noise only; they are not replicates of the claim. Expect specimen-to-specimen variability (cure, crosslink density, thermal history, filler dispersion) to exceed technical noise, and plan `n` from the specimen-level spread (`precision-planning.md`). Analyse with specimen as the random effect, or reduce to one value per specimen first. Treating scans as independent samples gives intervals that are too narrow (demonstration in `../../research-methodology/references/soft-matter-examples.md`). With three to five specimens, show every specimen's value, not only a mean and a bar.

## 5. Drift and aging controls

- **Instrument drift.** Interleave a reference measurement (standard sample, empty cell or a fixed sentinel step) at fixed intervals; decide before the run what drift triggers recalibration or rejection.
- **Specimen aging.** Run an idle control in parallel. When aging is fast against the protocol, compare at equal age, not equal clock time, and say where age is zero.
- **Environment.** Log temperature, and for swollen or solvent-containing networks evaporation or uptake; seal cells.
- **Reads that write.** Establish the linear regime (strain or amplitude sweep) before using a read in the nonlinear regime of the training.

## 6. History record

Per specimen: synthesis batch and date; composition (stoichiometry, catalyst or exchangeable-bond content, filler loading) and gel fraction; cure and anneal temperatures and times; storage conditions and time since the last erase; every mechanical or thermal step with its timestamp and parameters; every read. The run log template is `beamtime-log-template.md` in this folder.

## 7. Where these go in `08_evidence.md`

`evidence_check.py` requires every design-table control to be a method in the Stage 4 table "Standard evaluation methods and baselines", or a `Replaced baseline: <old> -> <new>: <reason of 8 or more words>` line inside the Design table section.

- Field baselines (untrained specimen, scrambled-order protocol, idle or aging control, conventional-optimisation reference) belong in Stage 4's table when the landscape is scanned for this claim type. If Stage 4 is done and lacks them, declare each with a `Replaced baseline:` line that names the Stage 4 baseline it replaces and what the new control still rules out.
- Procedure controls with no literature baseline (drift sentinel, order randomisation, dose test) go under the `## Detailed plan` `### Controls` subsection and in the pilot, not as design-table rows.
- The checker allows exactly one `###` heading in `## Detailed plan` that contains each of: capability map, pre-registered metrics, controls, power analysis, risk register. Name extra subsections without those words (`### Dose budget`, `### Order protocol`, `### Precision planning`).
