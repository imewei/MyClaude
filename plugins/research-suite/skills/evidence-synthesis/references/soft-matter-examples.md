# Weighing heterogeneous soft-matter evidence

Use when the studies to combine differ in chemistry, protocol and read-out, have a handful of specimens each, and report different observables: memory formation, aging, physical learning, relaxation, in situ scattering. Definitions of memory, aging, drift and fatigue are single-sourced in `../../falsifiable-claim/references/memory-and-learning-claims.md`. The rules below are working heuristics, not standards.

## 1. Choose the synthesis mode

- Pool (meta-analysis) only when studies share system class, protocol and observable, and report the spread across specimens. That is rare in this field.
- Otherwise synthesise without pooling (the SWiM reporting guideline names this): an evidence table grouped by system class and protocol, with the direction and size per study, the range, and the number of independent groups.
- Do not count votes (how many studies "found memory"). Vote counting ignores effect size, power and control quality.
- Keep experiment, simulation and theory as separate evidence streams. Simulation supports a mechanism, not the existence of the effect in a material; treat it as indirect evidence.

## 2. Extraction table, one row per study

| Column | Record |
|---|---|
| System | chemistry, crosslink or exchange type, filler |
| Protocol | training or aging history, dose, read-out, hold time |
| History | thermal and mechanical history, age at test |
| Controls | untrained, age-matched, drift reference, repeated read or exposure |
| Replicates | specimens versus scans; whether the spread across specimens is reported |
| Effect | value, units and interval, or "not reported" |
| Analysis | fixed beforehand or not; model used; exclusions |
| X-ray work | dose control and damage test |
| Data | raw data and metadata available or not |

## 3. Weigh with a checklist, not a score

Code each study yes, no or unclear: age-matched untrained control; read-out distinct from the training; replicate specimens; spread reported; order randomised or counterbalanced; dose control (X-ray); analysis fixed beforehand; raw data available. Do not sum these into one score, because a score hides which control is missing. A study without an age-matched untrained control cannot support "memory" however large the effect; record it as supporting "change" only.

## 4. When studies disagree

Tabulate what differs before concluding anything: age at test, temperature relative to the glass transition, training dose, read-out delay relative to the longest relaxation time, specimen preparation, read-out type. Age at test and read-out delay explain many apparent conflicts (heuristic).

## 5. Small n and heterogeneity

- Count specimens, not scans. Carry each study's interval, not only its point estimate.
- With few studies the between-study variance is poorly estimated. Report the study-level estimates and their range, or use random effects with the Hartung–Knapp adjustment.
- A high I² is expected here. Use it to look for moderators (system class, protocol, age at test), not to discard studies.
- When quantities span decades, use log-scale effects: the log of the ratio of read-outs, and ln τ for relaxation times. Compare standardised mean differences only within one observable.
- Positive memory and learning reports are favoured for publication, and funnel-plot tests have little power below about 10 studies. Check instead whether negative controls (untrained arms) are shown.

## 6. GRADE vocabulary for materials evidence

GRADE was built for clinical interventions. Use its terms and say that you adapted them.

| Factor | Materials reading |
|---|---|
| Risk of bias | Missing controls on the checklist in section 3 |
| Inconsistency | Disagreement not explained after section 4 |
| Indirectness | Simulation for experiment; a different system class; a read-out other than the quantity claimed |
| Imprecision | Few specimens, wide intervals |
| Publication bias | Null or failed-training results absent from the literature |
| Upgrade | A dose-response relation with the written variable (the read-out tracks it); independent replication by different groups on different preparations |
