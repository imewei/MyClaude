---
name: polymer-network-synthesis
disable-model-invocation: true
description: "Design and characterization of dynamic polymer networks and polymer nanocomposites: choosing associative or dissociative exchange chemistry, stoichiometry and gel point, crosslink density and modulus, controlled polymerization routes, grafted nanoparticles, and what NMR, SEC-MALS, FTIR, swelling, DSC, TGA and rheology can establish. Use for \"which dynamic bond\", \"design a vitrimer\", \"gel point\", \"Flory-Stockmayer\", \"target modulus or relaxation time\", \"graft density\", or synthesis controls for a memory or training experiment."
---

# Polymer Network Synthesis and Design

## Expert Agent

- **`continuum-mechanics-engineer`** — turn a target modulus or relaxation spectrum into a network specification.
- **`simulation-expert`** — coarse-grained checks of topology and exchange before synthesis.

## Scope Boundary

Covered: making and verifying the network. Bond-exchange physics and viscoelasticity: [transient-networks-and-can](../transient-networks-and-can/SKILL.md). Coarse-grained exchange simulation: [vitrimer-bond-swap-simulation](../vitrimer-bond-swap-simulation/SKILL.md). Filler mechanics: [nanocomposites-and-adaptive-materials](../nanocomposites-and-adaptive-materials/SKILL.md). Treat hazards (isocyanates, peroxides, azides, pyrophoric initiators) through the lab's own safety procedures.

## Start from the target physics

| Target | Design knob | Verify by |
|---|---|---|
| Plateau modulus G | strand density (stoichiometry, precursor length, dilution) | rheology, swelling |
| Exchange time τ at the use temperature | chemistry, catalyst, neighboring groups, free-group excess | stress relaxation |
| T_g relative to the use temperature | backbone, crosslink density, plasticizer | DSC |
| Scattering contrast | filler or heavy-atom label | trial SAXS |
| Stability over a long protocol | side reactions, oxidation, water | repeat a reference sweep |

Separate τ_exchange from segmental relaxation: choose T − T_g large enough that exchange, not the glass, limits flow, if exchange is the object of study.

## Exchange chemistry

| Motif | Usual mechanism | Notes |
|---|---|---|
| Ester + hydroxyl (transesterification) | associative | catalyst needed, e.g. Zn salts (Montarnal et al., 2011) |
| Vinylogous urethane + amine | associative | catalyst-free transamination (Denissen et al., 2015) |
| Boronic ester | associative (transesterification) or hydrolytic | rate tuned by neighboring groups (Cromwell et al., 2015); water-sensitive |
| Silyl ether | associative | thermally stable (Nishimura et al., 2017) |
| Furan-maleimide Diels-Alder | dissociative | retro-reaction on heating (Chen et al., 2002) |
| Hindered urea | dissociative | reverts to isocyanate + amine (Ying et al., 2014) |
| Disulfide, imine | condition dependent | metathesis, radical, thiolate or hydrolytic paths; establish which |
| Quadruple H-bond (UPy), metal-ligand | dissociative, supramolecular | UPy: Sijbesma et al., 1997 |

Mechanism assignments: Winne et al., Polym. Chem. 2019 (DOI 10.1039/C9PY01260E). An Arrhenius viscosity does not prove associative exchange: dissociative networks with little net dissociation look similar (Elling and Dichtel, 2020). Support the claim with model-compound kinetics and temperature-dependent gel fraction or modulus.

## Network design numbers

- Ideal strand density n = ρ/M_x (mol per volume). Affine G = nRT; phantom G = nRT(1 − 2/f). Loops and dangling ends lower G; entanglements raise it.
- Flory-Stockmayer gel point for A-bearing + B-bearing monomers, r = minority/majority groups ≤ 1: p_c = 1/√(r (f_w − 1)(g_w − 1)), p of the minority group, f_w and g_w weight-average functionalities (Stockmayer, J. Polym. Sci. 1952). Intramolecular loops push the measured gel point higher; the Carothers estimate 2/f_avg also lies higher for a different reason (it predicts infinite M_n).
- Dissociative networks: with K(T) from small-molecule data, T_gel solves p(T) = p_c. `scripts/network_design.py` implements the 1:1 case.
- Chain growth with divinyl crosslinkers deviates strongly from mean field (cyclization, microgels); measure the gel point.

## Synthesis route

| Route | Gives | Watch |
|---|---|---|
| Step growth, thiol-ene, epoxy | networks in one pot | stoichiometry error moves G and p_c |
| RAFT | low dispersity, many monomers | amines and thiols degrade the chain transfer agent |
| ATRP | block and brush architectures | residual copper; ligand competition with metal-binding groups |
| ROMP | strained olefins, high functional-group content | coordinating groups poison catalyst |
| Anionic | narrowest dispersity, model strands | purity and protecting groups |

For controlled radical polymerization, M_n,theory ≈ p([M]₀/[CTA or initiator]₀)M_monomer + M_end; compare with SEC-MALS. Residual acids, bases, tin or copper can catalyze exchange: report them and test a purified control.

## Nanocomposites

- Choose grafting-to (characterized chains, low density) or surface-initiated grafting-from (high density).
- Graft density from TGA: σ = f_p ρ_core R N_A / [3(1 − f_p) M_n] for spheres, f_p the polymer mass fraction after subtracting bare-core mass loss.
- State whether particles carry exchangeable groups: a filler that joins the network differs physically from an inert one.
- Verify dispersion by SAXS ([saxs-waxs-reduction](../saxs-waxs-reduction/SKILL.md)) and microscopy, before and after processing.

## Characterization: what each establishes

| Method | Establishes | Does not establish |
|---|---|---|
| NMR (solution, before gelation) | conversion, end groups, composition | network topology |
| SEC-MALS | absolute M_w, dispersity of soluble precursors | anything about the gel |
| FTIR / Raman in situ | functional-group conversion versus time or T | which bonds are elastically active |
| Gel fraction, swelling | insoluble fraction, strand density via Flory-Rehner | loop content |
| DSC, TGA | T_g, degradation onset, filler content | exchange rate |
| Rheology | gel point (G′, G″ ∝ ω^n, Winter-Chambon), modulus, τ | molecular mechanism |

Flory-Rehner (network formed dry, polymer fraction φ when swollen, solvent molar volume V₁): ln(1−φ) + φ + χφ² = −V₁n (φ^{1/3} − 2φ/f) (affine), or −V₁n (1 − 2/f) φ^{1/3} (phantom). χ must be known independently.

## Controls for memory and learning experiments

1. A permanent network of matched T_g and modulus (separates exchange from plasticity).
2. A catalyst-loading or free-group series (moves τ at nearly fixed structure).
3. Repeat linear spectrum after each protocol (detects chemical drift masquerading as memory).
4. One batch per comparison, or batch as a random effect.
5. Dose test if probed by X-rays: radiation can crosslink or cleave.

## Runnable check

`uv run python scripts/network_design.py` (numpy): gel point, dissociative gel temperature, graft density, with asserts.

## Not yet checked against primary text [verify]

The mechanism column for vinylogous urethane, silyl ether and hindered urea, the Zn-salt catalyst, and the synthesis-route and characterization tables.

## Delegation

Protocols that write and read memory: [physical-learning-systems](../physical-learning-systems/SKILL.md). Spectroscopy of exchange: [dielectric-spectroscopy](../dielectric-spectroscopy/SKILL.md), [xas-xes-spectroscopy](../xas-xes-spectroscopy/SKILL.md). Stimulus-responsive motifs: [stimuli-responsive-autonomous-materials](../stimuli-responsive-autonomous-materials/SKILL.md).
