# Machine-learned potentials for polymers and networks: validation traps and coarse-grained ML

Open this file before training or trusting an ML interatomic potential (MLIP) or a learned coarse-grained (CG) potential
for polymers, associative or exchangeable networks, or soft matter. Classical network set-up is in `md-simulation-setup`;
rates and barriers of bond exchange are in `rare-events-sampling`; mapping CG results onward is in `multiscale-modeling`.

## 1. Where each tool fits in a network program

- Atomistic MLIP (MACE, NequIP, Allegro, ACE, ...): strand chemistry, local mechanics, bond-exchange or dissociation barriers and
  mechanisms, force-extension of single strands. Cost is 10²-10³ times a classical force field, so it does not reach aging,
  terminal relaxation, or XPCS time scales. Use it to parametrise a coarse-grained model (exchange rate, stress dependence).
- Learned CG potential (many-body potential of mean force by force matching with a neural network): network or melt dynamics at
  mesoscale, with the limits of section 4.
- Neither replaces the validation of section 3; a low training error is not a validated potential.

## 2. Traps (with the test that catches each)

1. Locality. A cutoff of 5-6 Å drops electrostatics, dispersion beyond the cutoff, and long-range polarization. Associative
   networks (hydrogen bonds, ionic stickers, metal-ligand) depend on them. Test: density and cohesive energy against
   the reference method or experiment; confirm an explicit long-range or physics baseline term exists if charges matter [verify what your
   architecture offers].
2. Rare configurations are missing from the data. Random 300 K snapshots never visit transition states, stretched bonds near
   rupture, or strained strands. Test: reference single points along the exchange path and along a strand pulled to rupture;
   add them to the training set (active learning with biased sampling, committee disagreement at the saddle). A barrier error `δE`
   changes a rate by `e^(δE/k_B T)`: 1 kcal/mol at 300 K is a factor of about 5.4 (1 eV = 23.06 kcal/mol).
3. Data leakage. Random splits of correlated frames put near-duplicates in train and test. Split by trajectory, molecule or chain,
   composition and chain length; hold out whole conformer families.
4. Low error does not mean stable dynamics. Holes in the surface appear in long runs. Test: NVE energy drift per ns, bond-length
   and close-contact tails, several seeds, ensemble disagreement monitored online with a stop threshold.
5. Soft modes decide polymer physics. Torsion barriers are of order a few `k_B T`; conformer energy errors of more than about
   0.5 kcal/mol (20 meV) distort chain statistics [heuristic]. Test: torsion scans, `⟨R²⟩` or persistence length, density versus
   temperature, and the glass transition from a cooling-rate series (state the rate; `T_g` shifts with it).
6. Transfer from foundation models. Models trained on crystals or small molecules may not describe condensed-phase polymers;
   organic-specific foundation models exist (for example MACE-OFF, released under the Academic Software License: academic use
   only, no commercial use; check its element set and whether charged species are in its training data, for example for ionic stickers
   [verify]).
   Test density, `g(r)` and `S(q)` of the melt before fine-tuning decisions.
7. Stress and virial. Green-Kubo, LAOS, or modulus work from an MLIP needs a model trained with stresses and an engine
   interface that returns the virial. Test: analytic versus finite-difference stress on strained cells; equilibrium pressure.
8. Precision and time step. Run in float64: float32 inference can drift in long NVE runs; check energy conservation at the production time step and precision.
9. Valence and reactivity. An MLIP does not enforce valence; bond breaking appears as a smooth surface and unphysical products
   are possible. Test: count species and connectivity through the run; include both bonded states and intermediates in training.
10. Uncertainty. Ensemble variance underestimates error out of distribution. Calibrate against held-out reference points before
    using a threshold as a stop rule.
11. Units. eV and Å in most MLIP codes versus kcal/mol in classical engines, `ε`, `σ` in coarse-grained work: convert once, explicitly.
12. Reproducibility. Archive seeds, split lists, model hash, engine and plugin versions, and the data provenance.

## 3. Minimum acceptance set for a polymer or network MLIP

| Property | Reference | Pass criterion (set before running) |
|----------|-----------|--------------------------------------|
| Energy and force error per configuration class | held-out reference calculations | per class (bulk, strand, transition state), not one global number |
| Torsion scans, chain stretching | reference method | within the chosen kcal/mol tolerance |
| Density and `g(r)` or `S(q)` versus `T` | experiment or reference force field | within stated tolerance; temperature trend correct |
| Exchange or dissociation barrier | reference method (same CV) | barrier error converted to a rate factor |
| Single-strand force-extension to rupture | reference method | rupture force and extension |
| NVE drift and long-run stability | none | drift below a stated bound; no unphysical contacts |
| Stress versus strain on a small network cell | finite differences | agreement of virial and energy derivative |

## 4. Learned coarse-grained potentials (force matching with a neural network)

- Objective: minimise `⟨ |F_cg(M(r)) − F_ref,mapped|² ⟩` over reference frames, with `F_cg = −∇U_θ` computed by automatic differentiation so
  the force field is conservative. The mapped reference force is the sum of the atomistic forces on the atoms of a site, and its conditional
  mean equals `−∇(PMF)` only if the mapping is linear (centre-of-mass mapping is), each atom belongs to at most one site, and the reference
  forces include the constraint forces (SHAKE/LINCS) unless every constrained group lies inside one site.
- The target is noisy: the instantaneous mapped force contains the fluctuation of the eliminated degrees of freedom, so convergence needs
  many frames; the minimiser is the conditional mean force, a free-energy-type potential at the training state point.
- Add a physical prior (repulsion at short range, bonded terms) so the network cannot collapse at overlaps absent from the data.
- Correct structure does not imply correct dynamics or thermodynamics; validate `g(r)`, bond and angle distributions, pressure,
  and one dynamic observable (diffusion, `G(t)`, `F(q,t)`). Time rescaling is a heuristic (see `multiscale-modeling`).
- Transferability: sample the training states that production will visit (stretched, sheared, swollen). Test on held-out strain and
  composition. A network trained on the unstrained melt is not validated for the loaded network.

```python
# illustrative, not run: needs jax; u_model(params, R) is any scalar-valued CG energy (Equinox or Flax model)
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

def make_loss(u_model):
    def per_frame(params, R, F_ref):                         # R, F_ref: (n_beads, 3)
        F_cg = -jax.grad(u_model, argnums=1)(params, R)       # conservative force by autodiff
        return jnp.mean((F_cg - F_ref) ** 2)
    return lambda params, Rs, Fs: jnp.mean(jax.vmap(per_frame, in_axes=(None, 0, 0))(params, Rs, Fs))
# optimise with optax; hold out whole trajectories for validation; fix the PRNG seed of every split and initialisation
```
