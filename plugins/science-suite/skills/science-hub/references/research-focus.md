# Research focus: adaptive soft-matter networks

Map from questions about memory, aging, and adaptive polymer networks to hubs, sub-skills, and agents. Names only: open the hub first, then read the sub-skill named here. Sub-skills change, so read a sub-skill's current description before relying on a row.

| Question | Hub: sub-skills | Agent |
|---|---|---|
| How does a dynamic network relax (bond exchange, sticky Rouse, vitrimer, gel)? | `continuum-mechanics-and-rheology`: `transient-networks-and-can`, `constitutive-equations` | `continuum-mechanics-engineer` |
| Linear vs nonlinear rheology, relaxation spectrum, master curve (LAOS, G', G'', TTS)? | `continuum-mechanics-and-rheology`: `dma-rheology`, `harmonic-response-superposition` | `continuum-mechanics-engineer` |
| Filler network, percolation, effective modulus, self-healing composite? | `continuum-mechanics-and-rheology`: `nanocomposites-and-adaptive-materials`; percolation statistics: `statistical-physics-hub`: `glass-and-collective-dynamics` | `continuum-mechanics-engineer`, `statistical-physicist` |
| Fit a relaxation curve and report honest uncertainty? | domain hub first; then `ml-and-data-science`: `jax-optimization-pro`; `bayesian-inference`: `numpyro-core-mastery`, `mcmc-diagnostics` | agent of the domain hub |
| Are the tau, beta or mode parameters of my relaxation fit determined by the data (flat profile, huge covariance, prior-dominated)? | `ml-and-data-science`: `parameter-identifiability`; then `jax-optimization-pro`; `bayesian-inference`: `mcmc-diagnostics` | agent of the domain hub |
| Infer a relaxation spectrum or kinetic rates (discrete modes or continuous H(tau), regularised or Bayesian, how many modes, what to report)? | `bayesian-inference`: `relaxation-spectrum-inference`; then `constitutive-equations`, `jax-optimization-pro`; `ml-and-data-science`: `parameter-identifiability` | agent of the domain hub |
| Aging, rejuvenation, Kovacs, waiting-time dependence? | `statistical-physics-hub`: `glass-and-collective-dynamics`, `non-equilibrium-theory` | `statistical-physicist` |
| Memory kernels, fluctuation relations, FDT violation, entropy production? | `statistical-physics-hub`: `stochastic-dynamics`, `non-equilibrium-theory`; `correlation-analysis`: `correlation-math-foundations` | `statistical-physicist` |
| XPCS g2 or two-time map from measured data? | `correlation-analysis`: `correlation-experimental-data`, `correlation-computational-methods` | `statistical-physicist` |
| In situ SAXS, WAXS, or GISAXS series during a protocol? | `correlation-analysis`: `correlation-experimental-data` | `statistical-physicist` |
| Model or fit a GISAXS pattern (Born or DWBA, Yoneda band, BornAgain)? | `correlation-analysis`: `correlation-experimental-data`, `gisaxs-dwba-fitting`; then `ml-and-data-science`: `parameter-identifiability` | `statistical-physicist` |
| XPCS while the sample is sheared or flowing (advective envelope, stroboscopic or start-up two-time maps)? | `correlation-analysis`: `correlation-experimental-data`, `rheo-xpcs` | `statistical-physicist` |
| How is memory written (training, annealing, shear history, return-point memory)? | `statistical-physics-hub`: `physical-learning-systems`, `glass-and-collective-dynamics`; hysteron or Kovacs model as dynamics: `nonlinear-dynamics`; simulate interacting hysterons: `statistical-physics-hub`: `interacting-hysteron-simulation` | `nonlinear-dynamics-expert` |
| Multistability, hysteresis loop, stability of learned states, learning rules on coupled elements? | `nonlinear-dynamics`: `bifurcation-analysis`, `network-coupled-dynamics`, `equation-discovery` | `nonlinear-dynamics-expert` |
| Which memory model (internal-variable ODE, Prony, fractional, hysteron), how to write it as an ODE and identify it? | `nonlinear-dynamics`: `memory-variable-dynamics`; then `equation-discovery`; `ml-and-data-science`: `parameter-identifiability` | `nonlinear-dynamics-expert` |
| Simulate interacting hysterons (return-point violation, state-transition graph, multi-period cycles)? | `statistical-physics-hub`: `interacting-hysteron-simulation`; fit a Preisach density: `nonlinear-dynamics` (`history-dependent-models.md`) | `statistical-physicist`, `nonlinear-dynamics-expert` |
| Physical learning vs digital learning, benchmark against backpropagation? | `statistical-physics-hub`: `physical-learning-systems`; `deep-learning-hub`: `neural-architecture-patterns`, `training-diagnostics` | `neural-network-master` |
| Coarse-grained polymer-network MD (reversible bonds, protocols)? | `simulation-and-hpc`: `md-simulation-setup`; `advanced-simulations`, `statistical-physics-hub`: `multiscale-modeling` | `simulation-expert` |
| Does my bond-swap or exchangeable-bond simulation mean what I think (swap versus Arrhenius exchange, tau_ex versus tau_stress, topology freezing, pre-production checks)? | `advanced-simulations`: `vitrimer-bond-swap-simulation`; then `md-simulation-setup`, `trajectory-analysis`; `continuum-mechanics-and-rheology`: `transient-networks-and-can` | `simulation-expert` |
| S(q) or intermediate scattering function from a trajectory? | `simulation-and-hpc`: `trajectory-analysis`; `advanced-simulations`; `correlation-analysis`: `correlation-physical-systems`, `correlation-computational-methods` | `simulation-expert` |
| Reproducible beamtime campaign, experiment template, data pipeline? | `ml-and-data-science`: `zarr-cloud-arrays`, `data-wrangling-communication`, `experiment-tracking` | `sci-workflow-engineer` |
| Physics-informed fit of a relaxation or constitutive law? | `sciml-and-diffeq`: `neural-pde`, `sciml-modern-stack`; `jax-computing`: `jax-diffeq-pro`; `bayesian-inference`: `bayesian-ude-jax` | `pinn-engineer` |

## Tie-breaks

- The input decides: measured scattering goes to `correlation-analysis`, a simulation trajectory to `simulation-and-hpc`, a named material or protocol to its domain hub before any fitting hub.
- Relaxation time with no named data: ask whether the data are g2 or an intermediate scattering function, or G(t) or G*(omega); route to the hub that owns that data (`correlation-analysis` or `continuum-mechanics-and-rheology`), then `bayesian-inference` for the posterior.
- Aging has two halves: measuring it (g2, two-time map) is `correlation-analysis`; explaining it (waiting-time scaling, FDT violation) is `statistical-physics-hub`.
- "Train" applied to a material is `physical-learning-systems`; applied to a software model it is `deep-learning-hub`. Neither is `reinforcement-learning`.
- Fitting a Preisach density or a single hysteresis or Kovacs law as dynamics is `nonlinear-dynamics`; simulating interacting hysterons (return-point violations, transition graphs, multi-period cycles) is `interacting-hysteron-simulation`; how a protocol writes and reads the memory, and the learning rule, is `physical-learning-systems`.
- Stack: JAX (Diffrax, optax, Optimistix, NumPyro with ArviZ) is `jax-computing`; Julia (SciML, Turing) is `sciml-and-diffeq` and `bayesian-inference`.

## Reference files to open first (skill, then file under its references folder)

- GISAXS reduction: `correlation-experimental-data`, `saxs-waxs-gisaxs-reduction.md`; in situ series and XPCS: `insitu-series.md`, `xpcs-analysis.md`.
- Aging and two-time analysis: `glass-and-collective-dynamics`, `aging-and-two-time.md`.
- Hysteron, return-point, and Kovacs models: `nonlinear-dynamics`, `history-dependent-models.md`; simulate interacting hysterons: `interacting-hysteron-simulation`; protocols and learning rules: `physical-learning-systems`, `memory-protocols.md`, `learning-rules.md`.
- Relaxation forms and spectrum inversion: `constitutive-equations`, `empirical-relaxation-forms.md`, `spectrum-inversion-and-uncertainty.md`; LAOS: `dma-rheology`, `laos-and-ft-rheology.md`.
- S(q) and F(q,t) from simulation: `trajectory-analysis`, `scattering-from-trajectories.md`.
