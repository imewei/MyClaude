# Model and update rules

Companion to `../SKILL.md`. Exact switching conditions, the interaction families, the avalanche rule, termination, the state-transition graph and what can be proved for cooperative couplings. Numbers marked "run" come from `../scripts/hysteron_stg.py` (numpy only, fixed seeds; the physics checks are asserted, the counts printed and tied to numpy's random stream). "Scratch run" marks a one-off check that is not in the script.

Contents: 1 State and thresholds, 2 Interaction families, 3 Update rule, 4 Termination, 5 State-transition graph, 6 Cooperative couplings (J ≥ 0), 7 Model class outside the script.

## 1. State and thresholds

- State s_i ∈ {0, 1} (down, up), drive u (strain, field, or any scalar protocol variable), local field h_i = u + Σ_j J_ij s_j with J_ii = 0. J_ij is the shift of i's field when j is up.
- Hysteron i is bistable with thresholds β_i < α_i: s_i = 0 flips to 1 when h_i ≥ α_i; s_i = 1 flips to 0 when h_i ≤ β_i. Otherwise it keeps its state. Width w_i = α_i − β_i > 0.
- Equivalent form: thresholds of i in terms of the drive depend on the other states, u_i^+(s) = α_i − Σ_j J_ij s_j (up) and u_i^−(s) = β_i − Σ_j J_ij s_j (down). Both shift by the same amount, so the width never changes. This is the class used by the script.
- Sign convention: J_ij > 0 cooperative (j up makes i flip up earlier), J_ij < 0 frustrated (j up delays i's up-flip and advances its down-flip). "Frustrated" is the hysteron-literature name for a negative pair coupling, not frustration around a loop. With J_ij = 0 for all pairs this is the classical Preisach model.
- Map to ±1 variables σ = 2s − 1: couplings K_ij = J_ij / 2 and thresholds α'_i = α_i − ½ Σ_j J_ij, β'_i = β_i − ½ Σ_j J_ij. The sign of a coupling is the same in both conventions. In the zero-width limit α_i = β_i, with mixed-sign J, the model is an Ising spin glass at zero temperature with single-spin-flip dynamics and a random field, driven by a global field.
- Stability. State s is stable at drive u iff u^−(s) < u < u^+(s), with u^+(s) = min over {i: s_i = 0} of u_i^+(s) (+∞ if all are up) and u^−(s) = max over {i: s_i = 1} of u_i^−(s) (−∞ if all are down). A state with u^−(s) ≥ u^+(s) is never stable and can only appear inside an avalanche. Of the 2^N states, only some are stable at some drive, and fewer are reachable by a protocol (run, N = 10: 51 stable, 18 reachable for a pairwise random-sign instance).
- Saturation: for |u| > max|α, β| + max_i Σ_j |J_ij| the state is unique (all up for u > 0, all down for u < 0). Use ±sat as the reset drive. The script computes it as `sat`.
- Generic parameters have no ties. Equal thresholds from rounded inputs make order and edges ambiguous: the script tracks `min_gap`, the smallest distance of any non-flipping hysteron to its threshold, and the hard-coded examples assert it above 1e-3.

## 2. Interaction families

| Family | J_ij | RPM (return-point memory) | Avalanche order | Remarks |
|---|---|---|---|---|
| none (Preisach) | 0 | exact; wiping-out and congruency also hold | irrelevant (size 1) | `none` in the script |
| cooperative | symmetric or not, all J_ij ≥ 0 | exact (section 6) | irrelevant | avalanches grow with J; congruency fails |
| mean-field | J/N for all pairs, either sign | none violated in 2000 trials at J = +1, −1, −6 (N = 10, run) | irrelevant for J > 0; for J = −1, −3, −6, −12 one instance had 0 order-dependent events of 30 (scratch run, not in the script) | `mf+`, `mf-`. Reason (heuristic): all hysterons see the same effective drive u + J·M/N up to their own state, so one scalar controls the sequence; for J < 0 that drive is monotone in u, so no avalanches are expected and the reachable-state count matched the J = 0 value (16 and 16, scratch run) |
| pairwise random | symmetric, J_ij ~ N(0, σ²), either sign | violated: 15 of 2000 trials (σ = 0.3, N = 10) | matters | spin-glass-like; scale σ ∝ 1/√N to keep the field spread fixed |
| lattice | bonds of a lattice only (ring: ±J per nearest-neighbour bond) | violated: 8 of 2000 (|J| = 0.6, N = 10 ring) | matters | geometry sets which pairs are frustrated; a 2D lattice needs N = L² |
| all frustrated | all J_ij < 0 | violated: 11 of 2000 (σ = 0.3) | matters | the class in which period > 1 appears (section 5) |
| non-reciprocal | J_ij ≠ J_ji | can be violated | avalanches may never end | physical meaning unclear for a passive solid; the script raises when an avalanche does not terminate |

"Violated: k of n" is the count over n random reversal tests (section 3 of `protocols-and-readouts.md`), a property of the stated ensemble and not a theorem. Zero counts for mean-field coupling are a statement about the trials run.

## 3. Update rule

Driving is quasi-static: the drive moves infinitely slowly, so the next switching drive is exact.

1. State s stable at u. For an upward sweep the next event is u^+(s), triggered by the hysteron with the smallest u_i^+(s). For a downward sweep it is u^−(s), the largest u_i^−(s). If the event lies beyond the target drive, stop.
2. Jump to the event drive, flip the triggering hysteron, then relax the avalanche at fixed u: while any hysteron is unstable (overshoot ≥ 0, where overshoot is h_i − α_i for s_i = 0 and β_i − h_i for s_i = 1), flip one of them.
3. Continue from the new stable state.

**Which unstable hysteron flips first.** Choices: largest overshoot (the script default, a deterministic proxy for "the most unstable one is fastest"), smallest overshoot, random, lowest index. Do not flip all unstable hysterons at once: two frustrated hysterons that both overshoot flip together, are both unstable again, and cycle at fixed drive (checked: α = 0, β = −0.5, J_12 = J_21 = −2, u = 0.1, flipping both gives 00 → 11 → 00 → ...; one at a time ends at 10).

**Why the choice matters.**
- For J ≥ 0 a flip only raises the fields of the others (up flip) or lowers them (down flip), so within one avalanche every flip has the same direction and the end state is the same for any order (it is the least stable state above the start for an upward sweep). Run: 0 order-dependent events out of 14 at J ≥ 0, N = 10, and the edges built with the largest-overshoot and smallest-overshoot rules were identical.
- With mixed signs an up flip can push another hysteron past its down threshold, and the end state depends on order. Run, N = 10 pairwise random instance: 2 of 34 events order-dependent (all orders enumerated by `outcomes`), and 2 states had different edges under the two rules. The RPM violation counts under the two rules were 15 and 14 of 2000 (different trials hit, same verdict).
- The hysteron model has no dynamics that could fix the order. Treat the rule as a model assumption: run two rules, report the number of order-dependent events, and say so when a conclusion (a period, a violation) changes with the rule.

Time-stepped drive (small increments with a relaxation after each) reproduces the event-driven result only when no two events fall in one increment. `staircase()` in the script is the independent check; the hard-coded examples agree with it at du = 1e-3.

## 4. Termination

With symmetric J define E(s, u) = −u Σ_i s_i − ½ sᵀJs + Σ_i c_i s_i, c_i = (α_i + β_i)/2. Flipping i up changes E by c_i − h_i ≤ −w_i/2 when h_i ≥ α_i. Flipping i down changes E by h_i − c_i ≤ −w_i/2 when h_i ≤ β_i. Every flip, in any order, lowers E by at least min_i w_i / 2, so no state repeats and an avalanche has at most 2^N flips. The script asserts the inequality on 2000 random (state, drive) pairs. This needs J_ij = J_ji; with J ≠ Jᵀ no such function exists, and run (N = 3, all-negative non-reciprocal J) 1 of 1500 draws had an avalanche that never ends, against 0 of 1500 symmetric draws. Discarding such draws biases any prevalence you report; say how many were dropped.

## 5. State-transition graph

Nodes are the stable states. Each node k has one up edge U[k] (the stable state after the sweep passes u^+(k) and the avalanche ends) and one down edge D[k] (after u^−(k)). Every protocol is a walk on these edges: sweeping up from k to a target drive follows U while u^+ is below the target. The end state of an edge is stable at the event drive, so u^+(U[k]) > u^+(k): a walk terminates.

- Reachable set: closure of the all-down state under U and D. It is much smaller than the stable set (N = 10 runs: 16, 8 and 18 reachable states for J = 0, cooperative and pairwise random-sign instances).
- Cyclic drive between lo and hi from a state stable at lo: F(k) = down-sweep(up-sweep(k)). F maps a finite set into itself, so every start state reaches a limit cycle of F. Its period p is the number of drive cycles after which the state at the bottom repeats (p = 1: the response has the drive's period). The transient is the number of cycles before the state lies on the cycle; the basin is the set of start states draining into it.
- A band can have several limit cycles. They differ in the hysterons that never switch inside the band (thresholds beyond the band), which keep the value written before. Run, N = 10, bands of width ≥ 0.2: at most 5 (J = 0), 3 (cooperative) and 9 (pairwise random) cycles in one band, and in that band a reset from below and a reset from above landed in different cycles in all three instances. Training selects a cycle only together with the preparation it started from.
- Cost. The table of all 2^N states needs 2^N × N floats; the script builds it for N = 18 in 0.3 s because only stable states need an event computation. Past N ≈ 20 enumerate only the reachable set by breadth-first search from the saturated state (`reachable_count`: N = 60 gave 174 states for a cooperative instance with |J| scale 0.04, 682 for a pairwise random-sign instance with scale 0.1). The reachable set can grow exponentially for strong frustration; the function stops at a cap and says so.
- Counting what the graph shows: reachable states, limit cycles per band, period, transient, order-dependent events, avalanche size per edge (1 + number of followers).

## 6. Cooperative couplings (J_ij ≥ 0)

Established as a property of monotone (no-passing) dynamics; the argument below is a sketch and the script tests it numerically.

Facts for J ≥ 0: (i) an upward sweep only flips hysterons up, a downward sweep only down; (ii) the end state of an upward sweep from s_0 is the smallest stable state at the end drive that is ≥ s_0 (componentwise), and the end state of a downward sweep is the largest stable state ≤ s_0. Reason: a flip forced in s is forced in any stable t ≥ s, because fields are nondecreasing in the state.

*RPM.* Let S_a be the state at the maximum u_a reached by an upward sweep through u_b (state Q_b there). Sweep down to u_b: the end state S_b is the largest stable state ≤ S_a, and Q_b is stable and ≤ S_a, so Q_b ≤ S_b. Sweep up to u_a: the end state is the smallest stable state ≥ S_b at u_a. It is ≥ the smallest stable state ≥ Q_b, which is S_a, and ≤ S_a because S_a is stable and ≥ S_b. So the state is S_a again. Excursions with more reversals inside the band follow by the same sandwich at each reversal (sketch, not a full proof).

*Period 1 after one cycle.* Starting at lo in a stable state s_0: s^+ = up(s_0), s_1 = down(s^+), and s_0 ≤ s_1 because s_0 is stable and ≤ s^+. Then up(s_1) ≥ up(s_0) = s^+ and ≤ s^+, so up(s_1) = s^+ and F(s_1) = s_1. Any cooperative system reaches its limit cycle (period 1) after at most one cycle, for every band. Run: period 1 and transient ≤ 1 cycle over 70 bands, N = 10, for J = 0 and a cooperative instance.

Consequence: a transient longer than one cycle, a period above 1, or a failed return-point test each prove that some J_ij < 0 (or a non-monotone ingredient) is present in the system the model describes. This is the discriminating use of the model.

## 7. Model class outside the script

- Interactions that shift the up and down thresholds by different amounts change the width. A hysteron whose shifted up-threshold falls below its down-threshold has no bistable window ("frozen" or monostable) and needs an extra rule for its state. The model class studied for multi-periodic response in the literature (Szulc, Mungan and Regev, J. Chem. Phys. 156, 164506, 2022, arXiv:2111.14155) includes this mechanism; the script does not.
- Thermal or athermal noise, finite drive rate, memory of the hysteron's internal relaxation, and spatial elasticity are not in the model. A hold at fixed drive changes nothing in the script (rate independent, athermal).
- Hysterons as soft spots in an amorphous solid: whether a given solid has hysteron-like units with fixed thresholds and pairwise shifts is an assumption to test with the return-point test and the cycle-transient test, not a given.
