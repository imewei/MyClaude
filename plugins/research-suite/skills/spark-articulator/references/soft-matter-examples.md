# Domain notes: soft-matter, rheology and scattering notes

For notes on memory formation, history-dependent response, physical learning, aging, polymer networks and nanocomposites, rheology, or in situ SAXS, WAXS, GISAXS and XPCS. These are questions to ask and seeds to offer. They never rewrite the user's fragments: Stage 1 keeps the user's words, and renaming into community terms is Stage 4's job.

## Questions to ask in Stage 1 (at most three at a time)

Soft-matter notes usually omit the facts that decide whether an effect is real. Ask for them; if the user has none, record the gap as an empty category or an Unknown.

- Specimen: preparation batch, thermal and mechanical history, storage, time since the last anneal or erase, age when measured.
- Protocol: what was applied (training, annealing, shear or strain history, temperature cycle), at what dose, in what order across specimens, and what was read out afterwards by which probe.
- Controls: was any specimen untrained, repeated without training, or measured next to a reference sample?
- Replicates: how many specimens, and how many scans per specimen? Scans of one specimen are not replicates of the effect.
- Instrument: exposure, frame times, attenuation, sample environment, and whether one specimen was exposed repeatedly.
- Resources: beamtime allocated or already used, laboratory rheometer or scattering access, simulation code and compute.

Status tags: use `fact` only for a measured and controlled result. Most such notes are `observation` or `inference`.

Format illustration (invented, not data). The user's words stay as written and the confound goes to the Unknown, not into the fragment:

| ID | Fragment | Category | Status |
|---|---|---|---|
| F3 | the later runs looked different but i ran them in order of increasing amplitude | Observation | observation |

Most consequential unknown for that note: whether run order or amplitude caused the difference.

## Seeds for the ten operations in Stage 3

Offer a seed only where a fragment supports it, and write it as a proposal. Each needs an Evidence required line that names a comparison (for example an age-matched untrained specimen) without inventing data.

| Operation | Seed |
|---|---|
| Challenge | The apparent memory is aging, drift or beam damage under another name. Or: a relaxation once too fast for XPCS is worth trying again with a faster detector. |
| Explain | A configuration written by training (rearranged strands, exchanged bonds) persists because no small-amplitude relaxation mode removes it. |
| Extend | From one stored value to several, or from shear training to thermal training. |
| Integrate | Link bond-exchange kinetics from rheology to aging seen in situ by XPCS. |
| Transfer | Apply a return-point or Kovacs-type protocol from glassy dynamics to the network. For return-point memory, nested strain cycles should bring back the earlier state; bonds that exchange during a cycle could break this. |
| Simplify | Test the claim with rheology alone before any scattering. |
| Generalize | From one network to a family that differs in sticker or exchange lifetime. |
| Reframe | Treat the response as a task with a metric (physical learning) rather than as a property. |
| Predict | The scattering signature a trained specimen should show and an untrained one should not. |
| Intervene | Write a target response with a designed protocol. |

An `(unconventional)` seed: use the read-out as a sensor of a specimen's processing history.
