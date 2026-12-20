---
name: interacting-hysteron-simulation
disable-model-invocation: true
description: "Simulation workflow for ensembles of interacting two-state hysterons as a model of memory in disordered materials: threshold and sign conventions, interaction families (mean-field, pairwise random, lattice), exact quasi-static update and avalanche order, protocols (reversal curves, cyclic training, return-point tests), the state-transition graph for small N, limit cycles, and sampling for large N. Use for \"interacting hysterons\", \"return-point memory violation\", \"state transition graph\", \"multi-periodic orbit\", \"Preisach with interactions\". Experimental write and read protocols go to physical-learning-systems; fitting a Preisach density goes to nonlinear-dynamics."
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Interacting Hysteron Simulation

A hysteron is a two-state unit with an up and a down switching threshold. An ensemble with pairwise couplings is the smallest model in which a material stores many memories at once and the memory can fail to be a stack of extrema. This skill fixes the model and the update rule, then gives the protocols, read-outs and checks that separate what the model guarantees from what it only tends to do.

## Expert Agent

- **`statistical-physicist`** — spin-glass and random-field analogies, avalanche statistics, limit cycles of driven disordered systems.
- **`nonlinear-dynamics-expert`** — periodic orbits and transients of the cyclic map.

## Scope Boundary

Covered: the athermal, rate-independent, quasi-static model with a scalar drive and rigid threshold shifts from pairwise couplings. Experimental write/read protocols, Kovacs and Mullins memory: [physical-learning-systems](../physical-learning-systems/SKILL.md). Fitting a Preisach density to a loop, the rate-independence test: [history-dependent-models](../nonlinear-dynamics/references/history-dependent-models.md). Hysteron model against internal-variable ODE or hereditary kernel: [memory-variable-dynamics](../memory-variable-dynamics/SKILL.md). Aging, elastoplastic soft spots: [glass-and-collective-dynamics](../glass-and-collective-dynamics/SKILL.md). Whether thresholds and couplings are recoverable from data: [parameter-identifiability](../parameter-identifiability/SKILL.md).

## Model and conventions

- State s_i ∈ {0, 1}, drive u, local field h_i = u + Σ_j J_ij s_j (J_ii = 0). Hysteron i flips 0 → 1 when h_i ≥ α_i and 1 → 0 when h_i ≤ β_i, with β_i < α_i; otherwise it keeps its state. In drive units its thresholds are α_i − Σ_j J_ij s_j and β_i − Σ_j J_ij s_j: both shift together, the width stays fixed.
- J_ij > 0 is cooperative (j up helps i up), J_ij < 0 frustrated (j up delays i's up-flip): a negative pair coupling, the hysteron-literature usage, not frustration around a loop. With ±1 states the couplings are J/2 and the thresholds move by ½ Σ_j J_ij; the signs are unchanged.
- State s is stable at u iff u⁻(s) < u < u⁺(s), where u⁺ = min over down hysterons of the up-threshold and u⁻ = max over up hysterons of the down-threshold. In the runs most of the 2^N states were never stable and far fewer were reachable by a protocol.
- A hold at fixed drive changes nothing here. Hold-time dependence in data needs noise or an internal relaxation, which this model does not contain.

| Family | J_ij | Return-point memory (RPM) | Flip order |
|---|---|---|---|
| none (Preisach) | 0 | exact | irrelevant |
| cooperative | all ≥ 0 | exact; period 1 after at most one cycle (derived, references) | irrelevant |
| mean-field | J/N, either sign | 0 violations in 2000 trials at J = +1, −1, −6 (run) | irrelevant for J > 0 |
| pairwise random, lattice, all-frustrated | symmetric, mixed sign or all negative | violated in about 0.4 to 0.8 % of random trials (run, N = 10) | matters |
| non-reciprocal | J ≠ Jᵀ | can be violated | avalanche may never end |

Scale random couplings as 1/√N and mean-field couplings as 1/N so the field spread stays fixed as N grows.

## Update rule

1. Sweep exactly, no time step: from a state stable at u the next switching drive is u⁺(s) upward (smallest α_i − (Js)_i among down hysterons) or u⁻(s) downward (largest β_i − (Js)_i among up hysterons). Stop if it lies beyond the target drive.
2. At the event flip the trigger, then relax the avalanche at fixed u: flip unstable hysterons one at a time (overshoot h_i − α_i for a down hysteron, β_i − h_i for an up hysteron, unstable when ≥ 0). Default: the largest overshoot first.
3. Order. For J ≥ 0 the end state is the same for every order. With mixed signs it is not: run two rules (largest and smallest overshoot first), enumerate all orders when N is small, and report the number of order-dependent events. Never flip all unstable hysterons at once: two frustrated ones flip together, are unstable again, and cycle at fixed drive.
4. Termination. For symmetric J the function E = −uΣs − ½sᵀJs + Σ c_i s_i (c_i the threshold midpoint) falls by at least w_i/2 per flip, so avalanches end in any order. For J ≠ Jᵀ they can loop; the script raises, and discarded draws must be reported.

## Protocol

1. Choose family, N, coupling scale, threshold distribution; fix the seed and the flip rule.
2. Reset by saturation (|u| beyond the largest threshold plus the largest row sum of |J|). Never start from random bits: such states are mostly unreachable.
3. N up to about 18: build the state-transition graph exactly (stable states, one up and one down edge each, reachable set). Larger N: breadth-first search of the reachable set from the saturated state, or random protocols.
4. Run the return-point test (nested extrema, an excursion strictly inside the last band, return) and report k violations in n trials with the ensemble and the rule.
5. Cyclic drive between lo and hi: limit cycles, periods, transients and basins of the cycle map; compare resets from below and from above.
6. Cross-check two code paths (graph walk against direct sweep) and the rule dependence before reading anything physical into a result.

## Decision table: question, protocol, read-out

| Question | Protocol | Read-out |
|---|---|---|
| Does the system have return-point memory? | nested extrema, sub-excursion, return | state or M at the return against the stored one; k/n with interval |
| Which reversal history is stored? | reversal curves: reset up, descend to u_r, ascend | M(u_r, u); −∂²M/∂u_r∂u is the threshold density for J = 0 (states {0,1}); negative values flag a non-Preisach system |
| Is the response periodic with the drive, and which cycle is selected? | cycle [lo, hi] from reset-down and reset-up | period, transient, cycles per band, basin |
| Is a trained amplitude remembered? | train with oscillations 0 → +A → −A → 0 at A_t; read from the trained state at rising A_r, retraining before each read; naive control | d_1 and d_2: Hamming distance at u = 0 after the first read oscillation from the trained state, and after the second from the first, against A_r |
| Do two writes commute? | A_1 then A_2 against A_2 then A_1 | end cycles equal or not |
| Does the update rule change the answer? | two rules and all orders | order-dependent events, changed edges, changed verdict |
| How many memories? | state the definition: reachable states, cycles in a band, separable amplitudes | counts; no unique definition |
| Too large to enumerate? | reachable-set search; random protocols | counts with intervals |

## Short runnable check

Three symmetric hysterons (one cooperative pair, two frustrated pairs); numpy only.

```python
import numpy as np

alpha, beta = np.array([0.145, -0.205, 0.23]), np.array([-0.645, -0.755, -0.49])
J = np.array([[0, -0.76, 1.12], [-0.76, 0, -0.79], [1.12, -0.79, 0]])

def relax(s, u):                      # avalanche at fixed drive u, most-overshooting hysteron first
    while True:
        over = np.where(s == 0, u + J @ s - alpha, beta - u - J @ s)      # >= 0 means unstable
        if over.max() < 0:
            return s
        s = s.copy()
        s[over.argmax()] ^= 1

def ramp(s, u0, u1):                  # exact quasi-static sweep: jump from one switching drive to the next
    s, up = relax(s.astype(int), u0), u1 >= u0
    while True:
        t = np.where(s == 0, alpha - J @ s, np.inf) if up else np.where(s == 1, beta - J @ s, -np.inf)
        i = t.argmin() if up else t.argmax()
        if (t[i] > u1) if up else (t[i] < u1):
            return s
        s = s.copy()
        s[i] ^= 1
        s = relax(s, t[i])

s1 = ramp(np.zeros(3, int), -6.0, 1.2)                    # saturate down, rise to the reversal point 1.2
s2 = ramp(ramp(s1, 1.2, -0.8), -0.8, 1.2)                 # excursion to -0.8, return to 1.2
print(s1, s2)                                             # [1 1 1] [1 0 1]
assert not np.array_equal(s1, s2)                         # return-point memory is violated
```

With J = 0 the same protocol returns the stored state. The full asserted run, `python3 scripts/hysteron_stg.py` (about 15 s), gives: 0 violations for J = 0 and cooperative couplings, period 1 with transient at most 1 cycle in every band; violations, order-dependent avalanches and 2-cycle transients for mixed signs; a period-2 limit cycle for a hard-coded symmetric all-frustrated N = 4 model; for N = 3, no period above 1 in 1500 symmetric draws and 25 in 1500 non-reciprocal ones. Read-out (N = 60, J = 0, A_t = 0.6): d_2 = 0 at every A_r, d_1 = 0 at A_r = A_t, at most 2 below and 5 to 7 above 0.8; for J ≥ 0 d_2 = 0 always, so a kink in the per-cycle irreversibility needs noise or frustration.

## Established, heuristic, open

- **Established.** Preisach properties for J = 0; for J ≥ 0 order-independent avalanches, RPM and period 1 after one cycle (sketch in the reference); finite avalanches for symmetric J. Keim and Paulsen (Sci. Adv. 7, eabg7685, 2021) report empirically that period above 1 needs frustrated couplings and does not occur for N = 3 with symmetric couplings; the samples here agree, which supports but does not prove it.
- **Heuristic.** Overshoot-first as a stand-in for dynamics; mean-field RPM (counts and a one-scalar argument); the 1/√N scaling.
- **Open.** Real couplings of a given material; capacity and cycle counts against N; noise and finite rate; multiple transient memories in interacting hysterons; scattering observables per cycle.

## Pitfalls

- Reading "0 violations in n trials" as a property: it is a statement about the ensemble, with an upper bound of about 3/n.
- Mixing up J and Jᵀ for non-symmetric J (the graph-against-sweep cross-check catches it); rounded thresholds that tie (the script tracks the smallest gap).
- Reporting a period or violation without the flip rule and the number of dropped non-terminating draws.
- Reading beyond the stored amplitude and calling the overwritten state a memory test.
- Treating return-point memory, wiping-out and congruency as one property: cooperative couplings keep RPM and lose congruency.

## Further reading in this skill

- [model-and-update-rules](references/model-and-update-rules.md): exact conventions, families with run counts, rule dependence, termination proof, graph definitions, derivations for J ≥ 0. Open before implementing or changing the update rule.
- [protocols-and-readouts](references/protocols-and-readouts.md): protocol recipes, the return-point test and its statistics, measures, large-N sampling, the search for period above 1, literature. Open before designing a run or reporting a rate.
- `scripts/hysteron_stg.py`: asserted implementation behind every number above.

## Delegation

Hub: `science-suite:statistical-physics-hub`. Experimental memory protocols: [physical-learning-systems](../physical-learning-systems/SKILL.md); the noise-stabilised amplitude memory (Keim and Nagel 2011, sheared-suspension model): [memory-protocols](../physical-learning-systems/references/memory-protocols.md). Aging and relaxation-time evolution: [aging-and-two-time](../glass-and-collective-dynamics/references/aging-and-two-time.md). Stability of the cyclic map: `nonlinear-dynamics-expert`.
