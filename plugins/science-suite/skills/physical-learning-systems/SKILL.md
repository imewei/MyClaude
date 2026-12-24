---
name: physical-learning-systems
disable-model-invocation: true
description: Memory formation and physical learning in soft matter and disordered networks — memory as stored state (return-point memory, hysteron/Preisach models, Kovacs memory, Mullins softening, multiple transient memories), how training/annealing/shear protocols write and read it, and physical learning rules (coupled learning, equilibrium propagation, contrastive Hebbian, directed aging, tuning stiffness or rest length). Use for "memory formation", "history-dependent response", "return-point memory", "physical learning", "train a material". Not software ML (machine-learning, deep-learning-hub); aging kinetics go to glass-and-collective-dynamics.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Physical Learning Systems

Memory and learning as material properties: the physical substrate (bond stiffness, conductance, hysteretic elements, topology) stores and adapts to its own history with no external computer. Covers what is stored, how a protocol writes and reads it, and which local rules train a physical network.

## Expert Agent

- **`statistical-physicist`** — memory, hysteresis, and energy-based learning in disordered and soft-matter systems.
- **`nonlinear-dynamics-expert`** — stability and attractor structure of learned states.

## Scope Boundary

Covered: systems where the *physical substrate itself* (a mechanical network's spring stiffnesses, an electrical network's conductances, a material's internal disorder) is trained and the rule is implemented by physics acting on physical degrees of freedom. "Train" applied to a material is here; applied to a software model it is `science-suite:deep-learning-hub` (backprop, gradient descent: `science-suite:machine-learning`), even when the vocabulary overlaps.

## Memory as Stored State

**Working test.** Two preparations that agree on every instantaneous observable but respond differently to the same later probe differ in stored memory. Claim a memory only with a *write* protocol, a different *read* protocol, and an *erasure/lifetime* rule. A response whose instantaneous value already shows the history (a stress relaxing after a step: Boltzmann fading memory) is history dependence, not memory formation. Kovacs passes the test even in a linear model, because its observable sits at the equilibrium value while hidden slow modes do not. Glasses, granular packings, and amorphous solids keep such a trace in internal degrees of freedom.

| Memory | Written by | Read by | Erased by | Status |
|---|---|---|---|---|
| Return-point memory (RPM) | sequence of field/strain extrema | return to a stored extremum restores the state; first-order reversal curves | excursion beyond the extremum (wiping-out) | exact for non-interacting (Preisach) hysterons; approximate in amorphous solids |
| Transient amplitude memory | N cycles at amplitude γ_t | cycle sweep with rising amplitude; per-cycle irreversibility changes near γ_t | noise-free cycling (all but one or two amplitudes fade); a read past the stored amplitude | noise preserves multiple memories (Keim and Nagel 2011, random-organisation model of a sheared non-Brownian suspension); observed in sheared suspensions and simulated glasses |
| Aging / Kovacs memory | thermal or mechanical history, waiting time | response after a jump: a hump although the observable starts at its equilibrium value | rejuvenation (heating, large strain) | established glass phenomenon; needs a relaxation-time spectrum |
| Mullins softening | maximum strain | reload curve softer until the previous maximum | partly heat, swelling, long rest | established in filled rubber; origin debated (see `science-suite:nanocomposites-and-adaptive-materials`) |
| Topology memory | strain held while bonds exchange | permanent set or a changed reference shape after unloading | exchange time τ(T) | established (see `science-suite:transient-networks-and-can`) |

**One state vs many.** One memory is one stable state (a minimum or limit cycle); several need many bistable elements (hysterons) or a landscape with many minima. Interactions between hysterons can break RPM and make readout order dependent (models and simulation; limited experiments). Capacity of a materials substrate is not the Hopfield figure (about 0.14 N random patterns for N units: a statistical-mechanics result for the Hopfield model by Amit, Gutfreund and Sompolinsky, not for materials).

**Read-out rules.** A rising-amplitude read must pass the stored amplitude to show the kink, and cycles beyond it overwrite the memory: retrain or use a fresh sample for each read, and record the largest amplitude applied. Run a naive control and a control trained at another amplitude; measure lifetime by delaying the read.

## Physical Learning Rules

**Setting.** The physical state s minimises an energy E(s; θ) under imposed boundaries (dissipated power P at fixed voltages for resistor networks). With current sources the state minimises the co-content ½ΣG_eΔV_e² − ΣI_kV_k: same sign, factor ½ only (the ΣI²/G form treats currents as the state and cannot be paired with a voltage nudge); θ are the learning degrees of freedom (conductance G, stiffness k, rest length ℓ₀). Task: outputs s_O should equal targets τ for imposed inputs: minimise L(θ) = ½‖s_O^F − τ‖². Free state F: inputs imposed. Clamped state C: outputs also pushed toward τ by a small amount η.

**Master local rule** (∂_θE taken at fixed s; α learning rate):

```
θ̇_e = (α/η) [ ∂E/∂θ_e |_F − ∂E/∂θ_e |_C ]
```

Each element needs only its own local variables in the two states; no global error backpropagation. Hopfield-style models store patterns as minima of E; contrastive Hebbian learning (from Boltzmann machines) reshapes them by the same free/clamped difference.

| Substrate, E | Rule |
|---|---|
| Resistors, E = P = Σ G_e (ΔV_e)² | ΔG_e = (α/η)[(ΔV_e^F)² − (ΔV_e^C)²] |
| Springs, E = ½ Σ k_e (ℓ_e − ℓ₀,e)² | Δk_e = (α/2η)[(ℓ_e^F − ℓ₀,e)² − (ℓ_e^C − ℓ₀,e)²]; Δℓ₀,e = (α k_e/η)(ℓ_e^C − ℓ_e^F) |
| Hopfield/Boltzmann, E = −Σ_{i<j} W_ij s_i s_j | ΔW_ij = (α/η)(s_i^C s_j^C − s_i^F s_j^F), contrastive Hebbian |

**Two ways to clamp** (they are not the same rule):

- *Energy nudge (equilibrium propagation).* s^C minimises E + (β/2)‖s_O − τ‖²; with η = β the rule equals −α∇_θL as β → 0, with O(β) error (O(β²) if ±β nudges are averaged). Requires a true energy with a unique minimum.
- *Node clamp (coupled learning).* Outputs held at s_O^F + η(τ − s_O^F). To leading order Δθ = α Jᵀ K e with e = τ − s_O^F, J = ∂s_O^F/∂θ and K the Hessian of the output-constrained minimum energy (positive definite). One output: parallel to −∇L. Several outputs: the step is exactly −∇ of the K-weighted error ½eᵀKe (K frozen), which vanishes with L, but K rotates it relative to −∇L. One 12-node graph, 300 random conductance and target draws, two outputs: median cosine with −∇L 0.99, minimum −0.44, 5 steps raised L `[numerical test, not a theorem]`. Use the energy nudge when the exact gradient matters.

**Directed aging** (Pashine, Hexner, Liu and Nagel, Sci. Adv. 2019: EVA-foam packings, networks and holey sheets aged under compression, read out as a lower Poisson's ratio): apply the desired input and output together (clamped state only) and let the network age under that load. This resembles the clamped half of the master rule, which reads k̇_e ∝ −ε_e^C/k_e (ε the bond strain energy) and ℓ̇₀,e ∝ k_e(ℓ_e^C − ℓ₀,e). The paper's simulations use k̇_e ∝ −k_e(ℓ_e − ℓ₀,e)², that is ∝ −ε_e, a factor k_e different and stated as an early-time approximation; they defer rest-length evolution. Directed aging needs no free-state memory but, without the free-state term, is not gradient descent on L. Which rule a given material follows is the hypothesis to test.

**Where the rules fail.**

| Condition | Consequence |
|---|---|
| Needs free and clamped phases and a stored free-phase value per element | passive materials have no such per-bond memory (open); electronic networks avoid storage with twin free and clamped copies that share each learning element (Dillavou et al., arXiv:2311.00537) |
| Hysteretic, multistable, glassy, active or non-reciprocal dynamics | no single energy minimum: F and C may sit in different basins, derivative invalid |
| Small η needed for exactness; signal ∝ η | noise floor sets a minimum η; finite η biases by O(η) |
| Bounded degrees of freedom (G, k > 0) | clip at a floor; capacity set by degrees of freedom vs constraints |
| Needs state relaxation ≪ θ adaptation ≪ experiment | bond exchange near the state relaxation time breaks the quasi-static assumption |

## Established vs Open

- **Established:** Preisach/RPM mathematics; Kovacs and Mullins phenomena; transient amplitude memory (suspensions, simulation); coupled-learning and equilibrium-propagation derivations for quadratic energies; demonstration in analog resistor networks with adjustable conductances (Dillavou, Stern, Liu and Durian, Phys. Rev. Applied 18, 014040, 2022) and in mechanical networks with adjustable rest lengths, where friction and buckling cause deviations from simulation (Altman et al., arXiv:2311.00170); directed aging in foam sheets under compression.
- **Open:** a native mechanism that supplies the free/clamped contrast autonomously; capacity and long-time lifetime of multiple transient memories in experiments; when interacting hysterons break RPM in real materials; learning in bond-exchanging networks or with non-reciprocal or active elements; in situ scattering (SAXS irreversibility per cycle, XPCS two-time maps) as a memory readout.

## Protocol: test a sample for memory

1. Fix the observable and a naive control sample or state.
2. Write: one protocol with logged amplitude, cycle count, rate, temperature.
3. Rest for a logged delay; repeat for several delays.
4. Read with a different protocol (rising-amplitude sweep just past the stored amplitude, Kovacs jump, reload curve). Reading beyond the stored amplitude is destructive: retrain or use a fresh sample per read.
5. Check the effect exceeds the naive and untrained-rest controls; fit a kink location or decay time with honest uncertainty (`science-suite:jax-optimization-pro`, `science-suite:numpyro-core-mastery`).
6. Pair with in situ SAXS/XPCS during write and read ([saxs-waxs-reduction](../saxs-waxs-reduction/SKILL.md) for I(q) and anisotropy; [rheo-xpcs](../rheo-xpcs/SKILL.md) for dynamics under shear; `science-suite:correlation-experimental-data` for g₂ and two-time maps).

## Further reading in this skill

- `references/memory-protocols.md` — Preisach/RPM, Kovacs, Mullins, transient-memory readout, run-tested numpy examples. Open before designing a write/read experiment.
- `references/learning-rules.md` — master-rule derivation, node-clamp result, run-tested resistor and spring checks, failure modes. Open before implementing or critiquing a rule.

## Delegation

Materials that drive or sense themselves: [stimuli-responsive-autonomous-materials](../stimuli-responsive-autonomous-materials/SKILL.md).

Aging kinetics, waiting-time scaling, jamming: `science-suite:glass-and-collective-dynamics`. Attractors and stability of learned states: `nonlinear-dynamics-expert`. Software learning: `science-suite:machine-learning`, `science-suite:deep-learning-hub`. Self-propelled matter: `science-suite:active-matter`.
