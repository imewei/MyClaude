# Protocols, read-outs and sampling

Companion to `../SKILL.md`. Protocol recipes, the return-point test and its statistics, measures, the route for N too large to enumerate, and the status of results. Numbers marked "run" come from `../scripts/hysteron_stg.py` (seeded; physics checks asserted, counts printed). The search in section 5 and the "scratch run" items are one-off checks outside the script.

Contents: 1 Reset and initial states, 2 Protocols, 3 Return-point test, 4 Measures, 5 Sampling and searching for rare behaviour, 6 Established, heuristic, open, 7 Literature.

## 1. Reset and initial states

- The only history-free preparation is saturation: relax at u = −sat for all-down, at u = +sat for all-up (`sat` from the script). A state drawn by random bits is generally not reachable by any drive protocol (N = 10: 8 to 18 reachable states of 1024) and gives limit cycles that no experiment can prepare. Start from a saturated state and apply a protocol.
- Quantities per hysteron: M = Σ s_i / N (response), the state vector (the memory), the number of flips per sweep step (avalanche size).
- In the athermal, rate-independent model a hold at fixed drive changes nothing. Any dependence of an experiment on hold time is outside this model (noise, creep, internal relaxation); it needs an added rate law, which is not in the script and not tested.

## 2. Protocols

| Protocol | Procedure | Read-out | Notes |
|---|---|---|---|
| Major loop | reset down, sweep to +sat, back to −sat | M(u), flips per step | width of the loop and avalanche statistics; first look at J |
| Nested sub-loops | extrema e_1 > e_3 > ..., e_2 < e_4 < ..., each new extremum strictly between the previous two | state at each extremum | the stored memory is the stack of extrema not yet wiped out; wiping-out: an extremum beyond an earlier one removes it (exact for J = 0) |
| First-order reversal curves (FORC) | reset up, descend to the reversal drive u_r, ascend to +sat, for a grid of u_r | M(u_r, u) | for J = 0 and states in {0, 1}, the threshold density at (α = u, β = u_r) is −∂²M/∂u_r∂u (with ±1 states and M = Σσ the factor ½ appears). Checked numerically for one cell, J = 0, N = 400. With J ≠ 0 this is a FORC distribution, not the threshold density. A negative value cannot occur in a classical Preisach model (density ≥ 0), so negative regions flag interactions or non-Preisach behaviour |
| Return-point test | section 3 | state at the return equals the stored state, or not | the discriminating test for interactions |
| Cyclic training, one band | reset, sweep to lo, cycle between lo and hi, record the state at the bottom of each cycle | period, transient, which cycle | stop when a bottom state repeats (hash the state); cap the cycle count and report a cap hit |
| Cyclic training, several amplitudes | blocks of cycles at A_1, then A_2, ..., read after each block | end cycle after each block | order matters in general; with J = 0 and nested centred loops the later larger amplitude erases the earlier smaller one (wiping-out) |
| Amplitude read-out | train with oscillations 0 → +A_t → −A_t → 0 until the state at u = 0 repeats; from the trained state apply read oscillations at A_r; d_1 = Hamming distance at u = 0 after the first read oscillation from the trained state, d_2 = after the second from the first | d_1(A_r), d_2(A_r) | the model analogue of the rising-amplitude read in [memory-protocols](../../physical-learning-systems/references/memory-protocols.md) section 2; read oscillations beyond the stored amplitude overwrite it, so retrain before each read (the script starts every read from the same trained state). Results in section 4 |
| Order test | train A_1 then A_2, and A_2 then A_1, compare end limit cycles | equal or different | tests commutation of two writes |

Read-out rules that carry over: use a naive control (reset only), a control trained at a different amplitude, and log the largest drive applied. For several-amplitude memories in a noisy sheared-suspension model see section 2 of the same memory-protocols reference; the athermal model here does not generate that effect from noise.

## 3. Return-point test

Definition used by `rpm_trial`. Start at saturation. Choose reversal drives e_1, ..., e_m (m = 1 to 3), each new one strictly between the previous two (the first lower bound is −1.5). Sweep through them and record the state S at e_m. Then make an excursion of 1 to 3 waypoints strictly inside the open interval between e_{m−1} and e_m, and finish with a sweep back to e_m. Return-point memory holds for this trial if the final state equals S. The final approach comes from the interior, so both orientations (return to a maximum from below, return to a minimum from above) occur as m varies.

Statistics.
- Report k violations in n trials, the model ensemble (family, N, scale), and the flip rule. For k = 0 the 95 % upper bound on the rate is about 3/n (rule of three); for k > 0 use a Wilson or Clopper-Pearson interval.
- The script redraws a model every 10 trials, so the rate is an ensemble average; single instances differ widely (some instances never violate, others often). Report both when the question is about one material.
- Run, N = 10, 2000 trials each (largest-overshoot rule | smallest-overshoot rule): J = 0: 0 | 0; cooperative (scale 0.2): 0 | 0; mean-field +1, −1, −6: 0 | 0; pairwise random-sign (scale 0.3): 15 | 14; ring with random-sign bonds (|J| = 0.6): 8 | 8; all-negative pairwise (scale 0.3): 11 | 11. J = 0 with 3000 trials: 0 (upper bound 0.001). N = 60 (300 trials): cooperative (scale 0.04) 0; random-sign (scale 0.1) 27, with 174 and 682 reachable states respectively.
- Concrete violation (hard-coded, `main` section 3 and the snippet in `../SKILL.md`): three hysterons, α = (0.145, −0.205, 0.23), β = (−0.645, −0.755, −0.49), J_12 = −0.76, J_13 = +1.12, J_23 = −0.79 (symmetric). Drive: −sat → 1.2 → −0.8 → 1.2. State at the first 1.2: 111. After the loop: 101. Mechanism (traced): on the way up hysteron 2 flips first (drive −0.205, 1 and 3 down); hysteron 1 flips at 0.905 and 3 follows by the cooperative coupling. With 1 and 3 up, hysteron 2's down threshold is −0.755 + 0.76 + 0.79 = 0.795, so it flips down early on the descent. Its up threshold with 1 and 3 up is −0.205 + 0.76 + 0.79 = 1.345 > 1.2, so it does not return. The flip order on the way up differs from the order on the way back, which is what return-point memory forbids. Minimum threshold gap 0.110; the time-stepped `staircase` agrees.

## 4. Measures

| Measure | Definition | Notes |
|---|---|---|
| RPM violation rate | k / n from section 3 | family, N, scale, rule, redraw rate |
| Reachable states | size of the closure of the saturated state under up/down edges | exact by BFS (`reachable_count`); the quantity to compare with 2^N |
| Limit cycles per band | number of distinct cycles of the cyclic map F among reachable start states stable at lo | depends on lo and hi; report the band |
| Period and transient | period p of the cycle; transient t = cycles before a start state lies on it | p = 1 means the response has the drive's period; for J ≥ 0, p = 1 and t ≤ 1 always (derived in `model-and-update-rules.md` section 6) |
| Basin size | number of reachable start states draining into a cycle | which preparations select which cycle |
| Memory capacity | no unique definition. State which one: (a) number of reachable states, (b) distinct limit cycles in one band, (c) number of training amplitudes whose end cycles a read protocol separates | not the Hopfield figure (patterns as energy minima); for J = 0 the memory is a nested sequence of extrema (see [physical-learning-systems](../../physical-learning-systems/SKILL.md)). Scaling with N is not established here |
| Avalanche size | 1 + number of followers per sweep event; U and D edges in the graph, or counted along a protocol | for J = 0 always 1; J ≥ 0 cascades (run, N = 10, scale 0.2: up to 8); no distribution form is asserted |
| Amplitude read-out | d_1(A_r) and d_2(A_r) from section 2 | for J ≥ 0, d_2 = 0 at every A_r (period 1 after one cycle), so the noise-free model has no kink in the per-cycle irreversibility d_2; the memory of A_t is in d_1. Run, N = 60, A_t = 0.6, A_r = 0.2, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0, 1.3: J = 0 instance d_1 = 1, 2, 1, 1, **0**, 1, 1, 5, 7, 7 and d_2 = 0 throughout (zero exactly at A_t, at most 2 below, 5 to 7 beyond 0.8; the nonzero values below A_t come from hysterons with 0 < α ≤ A_r and −A_t ≤ β < −A_r, which the smaller loop leaves up); cooperative instance (scale 0.01, seed 0): d_1 = 4, 2, 0, 0, 0, 1, 2, 3, 4, 4 and d_2 = 0 throughout (the script asserts d_2 = 0 and that d_1 is not all zero); at scale 0.04 the same protocol leaves all 60 up and d_1 = d_2 = 0 at every A_r, a collectively reversing system with nothing to read, so d_2 = 0 there proves nothing; mixed-sign instance (scale 0.2): d_1 = 1, 1, 2, 0, 0, 3, 4, 3, 5, 10 and d_2 = 5 at A_r = 0.7, a read oscillation that still changes the state |
| Order dependence | fraction of events whose end state depends on the flip order (`order_census`), and number of graph edges that change between two rules | 0 for J ≥ 0 (run: 0 of 14); 2 of 34 for the pairwise random-sign instance |

## 5. Sampling and searching for rare behaviour

Large N, in order of preference.
1. Reachable set by BFS from the saturated state (`reachable_count`). Cost is proportional to the number of reachable states, not 2^N: N = 60 took seconds for 682 states. It stops at a cap.
2. Random protocols for rates (return-point violations, avalanche sizes): draw nested extrema and excursions as in section 3, use a fresh disorder realisation every few trials, and report counts with intervals. N = 60 took 300 trials in under a second.
3. Limit cycles at large N: choose bands from the switching drives (events), start from several preparations (reset down, reset up, a random protocol), iterate the cyclic map with `ramp`, hash the bottom state and stop on repeat with a cycle cap. Report the fraction of preparations that hit the cap.
4. Scale couplings with N: mean-field J/N, random J_ij of scale ∝ 1/√N. With a fixed scale of 0.1 and N = 60 a cooperative instance had only 6 reachable states, against 174 at scale 0.04 (scratch run): strong collective coupling leaves little to enumerate and little to read.

Rare behaviour (period > 1). Multi-period limit cycles are rare in random draws and absent without frustration. A one-off scan with `STG` (not part of the script): N = 4, symmetric all-negative couplings between all pairs, centres uniform in (−1, 1), widths uniform in (0.05, 1), |J_ij| = |N(0, 0.6)|; for each model the bands were taken just either side of every switching drive. Period 2 occurred in 9 of 120 000 models. The same search with couplings only on the four edges of a square ring: 0 of 120 000. N = 3: 0 of 1500 symmetric and 25 of 1500 non-reciprocal all-negative models (in the script). A hard-coded symmetric N = 4 example, with the band edges at least 0.047 from the nearest switching drive, is in `main` section 5: bands [−1.088, 0.452], α = (−0.529, −0.365, −0.533, −0.272), β = (−0.976, −1.135, −1.141, −1.041), all-pairs couplings −0.179, −0.624, −0.083, −0.388, −0.346, −0.428 (pairs 12, 13, 14, 23, 24, 34). Bottom states over five cycles: 0000, 0100, 0000, 0100, 0000. Ten reachable states, one limit cycle (period 2) with a basin of 3 start states, longest transient 1.

Do not treat these as prevalences for any material: they depend on the sampling distribution and the band rule.

## 6. Established, heuristic, open

- **Established (mathematics).** Classical Preisach model (J = 0): rate independence, wiping-out, congruency, return-point memory (see [history-dependent-models](../../nonlinear-dynamics/references/history-dependent-models.md) section 3). Cooperative J ≥ 0: monotone dynamics, avalanche end state independent of order, return-point memory, period 1 after one cycle (sketch in `model-and-update-rules.md` section 6; the property is known as no-passing: Middleton, Phys. Rev. Lett. 68, 670 (1992); that return-point memory follows from no-passing: Sethna et al., Phys. Rev. Lett. 70, 3347 (1993)). Symmetric J: finite avalanches for every order (section 4 there).
- **Established (numerical, models).** Frustrated couplings can break return-point memory, give transients longer than one cycle and limit cycles with period above 1; in the symmetric case period above 1 needed at least four hysterons in this ensemble. Keim and Paulsen (Sci. Adv. 7, eabg7685, 2021) report empirically that period above 1 requires frustrated interactions, is impossible below three hysterons, and that N = 3 with symmetric couplings does not exhibit multiperiodic behaviour (at N = 3 it needs asymmetry and all interactions frustrated). This is an empirical finding, not a proof. Supporting samples: here 0 of 1500 symmetric and 25 of 1500 non-reciprocal all-negative N = 3 draws; an independent review found none with period > 1 among N = 3 symmetric draws (400,000 mixed-sign, 200,000 all-negative, 20,000 all-positive), 22 of 60,000 for N = 4 symmetric mixed-sign, and 12 of 1,500 for non-reciprocal all-negative N = 3.
- **Heuristic.** The flip-order rule as a proxy for dynamics; mean-field coupling of either sign keeping return-point memory (numbers only, plus a one-scalar argument); the scale rules ∝ 1/√N.
- **Open.** Which couplings real amorphous or network materials have and how to measure them; how limit cycles and capacity scale with N and with the coupling distribution; noise and finite rate; whether multi-periodic orbits survive thermal noise in a given material; multiple transient memories in an interacting athermal model (the noise mechanism is in memory-protocols section 2); the mapping from hysterons to scattering observables (SAXS or XPCS change per cycle is a hypothesis, see memory-protocols section 6).

## 7. Literature

- Preisach model, wiping-out, congruency and the representation theorem are summarised in [history-dependent-models](../../nonlinear-dynamics/references/history-dependent-models.md) and [memory-protocols](../../physical-learning-systems/references/memory-protocols.md).
- Memory in matter overview: Keim, Paulsen, Zeravcic, Sastry and Nagel, Reviews of Modern Physics 91, 035002 (2019).
- State-transition graph of the Preisach model and return-point memory: Terzi and Mungan, Physical Review E 102, 012122 (2020).
- Multi-periodic orbits from frustrated interactions: Keim and Paulsen, Sci. Adv. 7, eabg7685 (2021), arXiv:2101.01240. Mechanisms for period 2 in many-hysteron systems: Szulc, Mungan and Regev, J. Chem. Phys. 156, 164506 (2022), arXiv:2111.14155.
- Multiple transient memories with noise, in a model of non-Brownian suspensions under cyclic shear (not a hysteron model): Keim and Nagel, Physical Review Letters 107, 010603 (2011), arXiv:1101.2931.
- Return-point memory from no-passing: Middleton, Phys. Rev. Lett. 68, 670 (1992); Sethna et al., Phys. Rev. Lett. 70, 3347 (1993).
