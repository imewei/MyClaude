# Memory, history dependence and physical-learning claims

Open this at Stage 6 or 7 when the idea concerns memory formation, history-dependent response, aging, or a material that "learns". It words the claim and names the controls the claim depends on; Stage 8 (`../../experiment-designer/SKILL.md`; design detail in `../../experiment-designer/references/history-dependent-design.md`) builds them into the evidence matrix. Symbols are placeholders and every number is illustrative until a pilot fixes it.

## 1. Operational definitions

| Term | Operational definition | What separates it from a memory claim |
|---|---|---|
| History dependence | The response to a probe depends on the specimen's earlier thermal or mechanical history, not only on its composition and present temperature. | Necessary, not sufficient: a linear viscoelastic material already has it (section 2). |
| Change | Trained specimens differ from matched untrained ones in the read-out. | The weakest claim. It says the material changed, nothing about what was written. |
| Memory (encoded) | A read-out Q that differs from the training protocol P returns a value that differs from the untrained control, and the difference depends on the written variable w (amplitude, duration, rate, temperature, order) so that Q recovers which value was written. The difference outlasts P by a stated hold time. | Parametric specificity: the read-out tracks w. A bare offset between trained and untrained specimens is a change, not an encoded memory. |
| Aging | Monotonic evolution of properties or relaxation times with waiting time t_w since the last erase (quench, rejuvenation), with no training. | Age-matched untrained control: compare at equal t_w, never at equal clock time. |
| Erasure (rejuvenation) | A protocol that returns the read-out to its untrained value. | Defines the zero of memory. Show that it works on a trained specimen before relying on it. |
| Drift | Change in the measured signal from instrument, environment or handling (flux, temperature, alignment, solvent loss, detector), independent of the specimen's state. | A reference standard measured interleaved, repeats of one identical probe, logged monitors. |
| Fatigue, damage | Irreversible change that accumulates with cycles or dose (scission, cavitation, debonding, beam damage) and is not removed by the erase protocol. | Erase-and-rewrite test; cycle- and dose-matched control below the damage threshold. |
| Physical learning | Training changes the state so that a defined task metric improves on inputs not used in training, by more than in matched controls, with the state update done by the material's own dynamics. | Task, metric, baselines and held-out inputs (section 5). State which part of the update, if any, is done by a computer or experimenter; "autonomous" holds only if none is. |

Rate-dependent hysteresis (viscoelastic lag, a Lissajous loop) is not memory: it vanishes when the drive stops. Rate-independent hysteresis (plastic or Preisach-type, return-point memory) leaves a persistent state and can carry memory; test it with the read-out after t_hold.

## 2. The linear-viscoelastic null

In the linear regime a material with relaxation modulus G(t) already remembers its past: σ(t) = ∫ G(t − t′) γ̇(t′) dt′ (Boltzmann superposition; assumes linearity and time-translation invariance, that is, no aging). A multi-mode G(t) can give a non-monotonic response to a multi-step protocol with no change of state. A linear model with a fixed spectrum of two or more modes already produces a Kovacs-type hump (structural relaxation superposed over the temperature history, the same form as this convolution); one mode gives none. The hump therefore shows more than one internal variable, not a nonlinear state memory. Compare the size and asymmetry of the measured hump with the linear multi-mode prediction (`../../theory-scaffold/references/soft-matter-examples.md`, section 2, has a numpy check).

Three consequences for every history-dependent claim:

- If the specimen does not age over the protocol, predict the read-out from the untrained specimen's measured G(t) (a multi-mode fit) and treat that prediction as the baseline.
- Set t_hold well beyond the longest relaxation time τ_max of the untrained linear response, where that time exists. Linear fading memory is gone by then, so a difference that survives indicates a state the linear spectrum does not hold (structure, aging, plasticity). A difference seen at t_hold below τ_max may be superposition only. For a power-law spectrum without aging τ_max is undefined: use the decay that Boltzmann superposition with the untrained G(t) predicts at that t_hold as the baseline, and require the difference to exceed it by Δ_min.
- An aging specimen breaks time-translation invariance: its response depends on when the strain was applied, so one measured G(t) predicts neither the read-out nor the decay. Measure the linear baseline instead. Give an untrained specimen of the same age (same E and t_w) the same protocol at an amplitude inside the linear regime, follow it through the same hold, subtract the age-matched untrained control (section 1), and scale that stress difference up to the training amplitude; this needs linearity only. Scaling multiplies the noise by the same factor, so Δ_min has to cover it. Require the trained-minus-untrained difference to exceed the scaled one by Δ_min. This baseline is for a read-out that is linear in stress. For one that linear response leaves unchanged, such as the amplitude at which the response departs from linear, the linear baseline is no shift: the trained and the age-matched untrained value are equal.

## 3. Writing a memory claim

Name each slot before choosing the claim type.

1. Written variable w, at three or more levels (two levels cannot show tracking).
2. Erase protocol E and rest t_w, which set the age zero.
3. Training P(w): dose (cycles, strain, time, temperature), identical across levels except w.
4. Hold t_hold and how the memory fades (section 6).
5. Read-out Q, different from P in amplitude range, observable or probe, with a stated perturbation cost per read, and a signature F(Q) that encodes w.
6. Controls the claim depends on: age-matched untrained (same E, t_w, hold, number of reads, no P); scrambled or randomised-order training at equal dose; a positive control, a material known to remember (a filled elastomer for maximum-strain memory of the Mullins type, whose softening recovers only partly, so it is a poor test of erasure; a polymer glass for Kovacs-type thermal memory; cyclically sheared suspensions or amorphous solids for training-amplitude memory); a reference standard for drift; a repeated-read or repeated-exposure control; counterbalanced order; erase-and-rewrite for damage.
7. Estimator and thresholds fixed before the run: effect M = F_trained − F_control; spread σ_spec from replicate specimens (specimens, not repeat scans of one); minimum effect Δ_min.

## 4. Worked memory claim (hypothesis type, illustrative numbers)

```markdown
**ID.** K1
**Type.** hypothesis
**Claim.** After erase protocol E and rest t_w, shear training of a reversible polymer network at strain amplitude a_train for N cycles writes a memory that a small-amplitude read-out sweep recovers: the read-out feature F (for example the probe amplitude at which the response departs from its linear value) moves monotonically with a_train over three trained values in trained specimens, does not move in age-matched untrained specimens, and persists for a hold longer than the longest relaxation time τ_max of the untrained linear response (where the specimen ages or τ_max is undefined, the difference exceeds the linear-response baseline of section 2 at the same age and hold by Δ_min; for this F that baseline is no shift).
**Refuted if.** The trained-minus-untrained difference in F at the highest a_train is below 2 σ_spec (σ_spec from at least 5 replicate specimens per condition, each read at the same t_w), or Spearman ρ between a_train and F is below 0.7 across trained specimens, or that difference is below 2 σ_spec after a hold of 5 τ_max (where the specimen ages or τ_max is undefined: does not exceed the baseline by Δ_min after the longest hold claimed).
```

The 2 σ_spec test sits at the highest a_train because the lowest level may be near the untrained value by design; ρ carries the tracking test, and with three tied levels of five specimens its largest attainable value is about 0.945. `**Refuted if.**` has digits, so it satisfies `scripts/claim_check.py` (both claim blocks pass `--stage 7`). Stage 6 still needs the because-clause for the central insight. An illustrative form, a hypothesis and not an established result: training leaves a rearranged configuration of strands and exchanged bonds that no small-amplitude relaxation mode removes, so the memory fades under thermal or large-amplitude agitation and not along the linear relaxation spectrum. A because-clause that names the slow modes of that spectrum as the carrier predicts loss by about τ_max and contradicts the persistence condition in K1.

## 5. Writing a physical-learning claim

1. Task: a map from inputs u (strains or forces at named sites, or flow, amplitude and frequency conditions) to a target response y*(u). An allostery-type task, a prescribed response at target sites when source sites are driven, is one example. Split inputs into training and held-out sets, and include out-of-distribution inputs (values or combinations outside the training range).
2. Metric J fixed before the run, read out the same way in every arm, for example the mean over inputs of ‖y(u) − y*(u)‖² / ‖y*(u)‖².
3. Training rule: inputs, nudges, dose, and which part of the update the material does. In coupled or contrastive schemes the update compares a free state with a state nudged toward the target. Detail is in `science-suite:statistical-physics` (then physical-learning-systems).
4. Arms: untrained (J_0); no-training control at equal age (J_ctrl); scrambled-target control at equal dose; conventional-optimisation reference J_opt (best J reached by gradient-based optimisation of the same tunable parameters in a model of the material under the same constraints, or by computer-in-the-loop search); and a positive control, the same training rule run in simulation, which must learn the task or a laboratory failure cannot be assigned.
5. Cross-training matrix: train on task A and on task B, test both. Learning is task-specific if improvement on the diagonal exceeds the off-diagonal.
6. Report the fraction of gap closed on held-out inputs, f = (J_0 − J_trained) / (J_0 − J_opt), plus retention after t_hold and retrainability (change the target, retrain, J follows). If no J_opt can be computed, say so and claim only improvement over the untrained and control arms.

What falsifies "the network learned the task":

- J_trained is not below J_ctrl by more than 2 σ_spec: aging or drift, not training.
- Scrambled-target training closes the same gap: the material changed; it did not learn the task.
- Improvement on the diagonal of the cross-training matrix does not exceed the off-diagonal by more than 2 σ_spec: the change is not task-specific.
- Improvement on training inputs but none on held-out inputs: the response to the training set was stored, a memory and not a learned function.
- Improvement appears only under the read-out used for training: a measurement artifact.
- Improvement is gone after t_hold: transient adaptation, so the claim narrows to that retention time.

Worked learning claim (hypothesis type, illustrative numbers):

```markdown
**ID.** K2
**Type.** hypothesis
**Claim.** Training an adaptive network with protocol P on task A lowers the held-out metric J from J_0 to J_trained, closing at least half of the gap to the conventional-optimisation reference J_opt and ending more than 2 σ_spec below J_ctrl of the age-matched no-training control; the age-matched no-training control and scrambled-target training each close at most half of the gap that task-A training closes, and in the A/B cross-training matrix the trained task improves by more than 2 σ_spec over the other one.
**Refuted if.** The median fraction of gap closed on held-out inputs over at least 5 replicate specimens is below 0.5, or J_trained is not below J_ctrl by more than 2 σ_spec, or the no-training control or scrambled-target training closes more than half of the gap that task-A training closes, or the improvement on the diagonal of the cross-training matrix does not exceed the off-diagonal by more than 2 σ_spec.
```

## 6. How memory fades

State what removes the memory and how fast: time (retention curve M(t_hold)), temperature (erase above T_erase), agitation (noise amplitude) and reads (decay per read). For the time axis, pre-register the comparison between a stretched exponential M_0 exp[−(t/τ)^β_K] and a multi-mode fit, and report τ with an interval from profile likelihood or a posterior. τ and β_K are strongly correlated, so a covariance-matrix error on τ alone misleads. When specimens differ in β_K, compare the mean time ⟨τ⟩ = (τ/β_K) Γ(1/β_K), exact for the stretched exponential. Fitting and uncertainty: `science-suite:continuum-mechanics-and-rheology` (then constitutive-equations) and `science-suite:bayesian-inference`.

## 7. Nulls not covered above

| Null | Prediction under the null | Discriminating observation |
|---|---|---|
| Protocol order | A→B and B→A differ; "memory" follows order, not w | Randomised or counterbalanced order, and a reverse-order arm |
| Specimen variability | Effect is within the spread between specimens | Replicate specimens from at least two preparations, σ_spec measured in the pilot |
| The read writes | Memory decays with the number of reads | Vary the number of reads; one read per specimen on a subset |
| X-ray dose | Change scales with accumulated dose and appears without training | Repeated-exposure control at equal dose; dose series; fresh-spot comparison |
| Analysis forking | Effect appears only under some preprocessing or fit windows | One analysis plan fixed and dated before the run; report every branch tried |

## 8. Claim type

An effect with a size and a direction is a `hypothesis`. A mechanism claim (the memory is carried by a named state variable, such as a rearranged-strand configuration) is a `hypothesis` with a prediction the alternatives lack, or a `proposition` if derived. A design aim (a material that stores and recalls several memories) is `evaluation-criteria` with thresholds for capacity, retention and retraining cycles.
