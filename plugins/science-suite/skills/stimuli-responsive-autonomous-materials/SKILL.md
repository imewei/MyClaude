---
name: stimuli-responsive-autonomous-materials
disable-model-invocation: true
description: "Design and modeling of responsive and autonomous soft matter: force-activated mechanophores, liquid crystal elastomers, chemo-mechanical and light-driven oscillators, fuel-driven dissipative assembly, and feedback that senses, computes, remembers and acts in the material itself. Use for \"mechanophore\", \"liquid crystal elastomer\", \"BZ gel\", \"self-oscillating\", \"autonomous soft material\", \"distributed control\", or \"embodied intelligence\"."
---

# Stimuli-Responsive and Autonomous Soft Materials

## Expert Agent

- **`nonlinear-dynamics-expert`** — oscillation, bifurcation and synchronization.
- **`continuum-mechanics-engineer`** — constitutive coupling of stimulus and deformation.

## Scope Boundary

Covered: converting stimuli or fuel into mechanical or optical response and feedback. Training and memory rules: [physical-learning-systems](../physical-learning-systems/SKILL.md). Self-propelled particles: [active-matter](../active-matter/SKILL.md).

## Classify before modeling

| Class | Energy | Autonomy | Model |
|---|---|---|---|
| Responsive | stimulus switches a state | none: follows the input | equilibrium free energy plus kinetics |
| Adaptive | stimulus changes future response | history dependent | internal variables or hysterons |
| Autonomous | sustained flux of fuel or light | cycles or decides under constant supply | nonlinear dynamics with feedback |

A claim of autonomy needs a constant environment producing a time-dependent or decision-like output; state the energy source and where it dissipates.

## Building blocks

- **Mechanophores:** force lowers a barrier, k(F) = k₀ exp(FΔx‡/k_BT) (Bell-Evans; k_BT ≈ 4.14 pN nm at 300 K). Spiropyran gives a color change under load (Davis et al., Nature 2009); dioxetanes emit light on scission (Chen et al., Nature Chem. 2012). The force on the mechanophore is not the bulk stress: calibrate activation, and include thermal and optical back-reaction.
- **Liquid crystal elastomers:** network anisotropy couples to nematic order; a monodomain (Küpfer and Finkelmann, 1991) changes length reversibly on heating. Neo-classical freely jointed rods give spontaneous stretch r^(1/3), r = ℓ∥/ℓ⊥ = (1+2Q)/(1−Q). Polydomains crosslinked in the isotropic state are supersoft; those crosslinked in the nematic state are much harder (Biggins et al., PRL 2009). Measure Q by WAXS ([saxs-waxs-reduction](../saxs-waxs-reduction/SKILL.md)).
- **Self-oscillating gels:** a Belousov-Zhabotinsky catalyst bound to the network swells and deswells cyclically (Yoshida et al., 1996; Yashin and Balazs, Science 2006). Minimal chemistry: the Oregonator.
- **Light-driven oscillation:** a laser alternately activating the two faces of a cantilever makes it oscillate (White et al., Soft Matter 2008); self-shadowing under constant light drives travelling waves (Gelebart et al., Nature 2017).
- **Fuel-driven assembly:** structure persists only while fuel is consumed (Boekhoven et al., Science 2015).

## Feedback design

1. Name sensor, transducer, memory element, actuator and the loop that closes them; each must be a material property.
2. Compare timescales: oscillation needs delay or hysteresis in negative feedback; bistability needs positive feedback.
3. Nondimensionalize and find bifurcations before building ([bifurcation-analysis](../bifurcation-analysis/SKILL.md)).
4. For coupled units, coupling strength and range set synchronization or waves ([network-coupled-dynamics](../network-coupled-dynamics/SKILL.md), [pattern-formation](../pattern-formation/SKILL.md)).
5. Snap-through elements as hysterons give stored state and simple logic ([interacting-hysteron-simulation](../interacting-hysteron-simulation/SKILL.md)).
6. Controls: switch off the loop (catalyst-free, shadow-free, fuel-exhausted) and show the behavior vanishes.

## Runnable check

`uv run python scripts/responsive_check.py` (numpy, scipy): Bell factor, LCE stretch, and the Oregonator oscillating at f = 1 and resting at f = 3.

## Not yet checked against primary text [verify]

The source of r = (1+2Q)/(1−Q) and the feedback-design rules; the White 2008 mechanism rests on a later paper.

## Delegation

Chemistry and network synthesis: [polymer-network-synthesis](../polymer-network-synthesis/SKILL.md). Exchange-driven adaptation: [transient-networks-and-can](../transient-networks-and-can/SKILL.md). Coupled PDE or FEM models: [fem-fea](../fem-fea/SKILL.md), [differential-equations](../differential-equations/SKILL.md).
