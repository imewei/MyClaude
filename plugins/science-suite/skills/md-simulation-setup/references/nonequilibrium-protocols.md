# Nonequilibrium protocols for network simulations: shear, LAOS, quench, aging, training

Open this file to design a run whose outcome depends on history: steady or oscillatory shear, temperature quenches and
anneals, aging at fixed waiting time, and training cycles with a memory read-out. Network construction and
bond-exchange setup are in `network-models.md`; observables are in `trajectory-analysis`
(`references/network-dynamics-observables.md`, `references/scattering-from-trajectories.md`); the dissipation
bookkeeping is in `non-equilibrium-theory` (`references/dissipation-and-fluctuation-relations.md`). What a memory is and how
it is written and read in theory: `physical-learning-systems`; aging theory: `glass-and-collective-dynamics`.

## 1. Rules that apply to every protocol

1. Define the starting state operationally: equilibrate until energy and pressure are stationary and a two-time
   function does not depend on waiting time (`equilibrium-statistical-mechanics`). A starting state that is itself aging confounds every
   later measurement.
2. Replicas: run `N_rep` independent histories (new velocity seeds and thermostat seeds; independent network
   realizations if disorder matters). Error bars come from the spread over replicas, never from a single trajectory.
3. Controls: for every protocol that changes something over time, run the same elapsed time with the driving off. Aging during
   a training period is otherwise indistinguishable from training.
4. Record the full protocol in the run directory (timestep, seeds, thermostat, ramp or drive parameters, restart tags).
5. Time unit `τ = σ√(m/ε)`; dimensionless rate groups: `Wi = γ̇ τ_relax`, `ω τ_relax`, cooling rate `|Ṫ| τ_relax / T`.

## 2. Quench and anneal

- Ramp: a thermostat with a linear temperature ramp over the run, e.g. `fix th all langevin 1.0 0.3 1.0 7771` followed
  by `run N` ramps from `T = 1.0` to `0.3` linearly over `N` steps (LAMMPS `Tstart Tstop` semantics). Cooling rate
  `Ṫ = (T_start − T_stop)/(N Δt)`. With constant pressure use `fix npt temp T_start T_stop Tdamp iso P P Pdamp`.
- Waiting time is zero at the end of the ramp. Hold at the final temperature `T_a` for the anneal time `t_a`; write
  restart files at the waiting times you will analyse.
- The glass-transition temperature of a simulated cooling run depends on the cooling rate (roughly logarithmically
  [heuristic]); always report the rate and never compare `T_g` across rates.
- Kovacs-type memory protocol (volume or enthalpy): equilibrate at `T₀`; jump to `T₁ < T₀` and hold until the volume equals the
  equilibrium value of a target `T₂` with `T₁ < T₂ < T₀`; jump to `T₂` and record `δ(t) = (V(t) − V_eq(T₂))/V_eq(T₂)`. A non-monotonic
  `δ(t)` (it starts at 0 by construction, rises to a maximum, then relaxes to zero) is the memory signature; with no memory `δ` stays
  near 0 within noise. Needs many replicas because `δ` is small.
- Rejuvenation: apply a large-amplitude shear or a temperature excursion to reset the waiting time, then compare
  relaxation after the reset with relaxation of an unperturbed sample of the same total age.

## 3. Aging runs and waiting-time dependence

- After the quench write configurations at waiting times `t_w` on a logarithmic grid (`10, 30, 100, ...` in `τ`) and, for each
  `t_w`, at dense lags `t_w + τ_lag` (two-time grid). Chaining several `run` segments with `write_dump` between
  them is robust; `dump_modify ... every` with a variable returning the next dump step is an alternative [verify on your version].
- Measure `C(t_w, t_w + τ_lag)` with the origin fixed at `t_w`. Do not average over time origins inside an aging run: that
  imposes stationarity. Average over replicas (and over the `q`-shell for scattering functions).
- Extract `τ_α(t_w)` (time at which `C = 1/e`, or from a stretched-exponential fit) and plot `log τ_α` against `log t_w`: slope `μ`
  (`μ = 1` is simple aging, `μ < 1` sub-aging [phenomenology]). A saturation of `τ_α` at long `t_w` is the crossover to equilibrium.
- Mechanical aging: apply a small-amplitude oscillatory probe (section 5) at each `t_w` on a copy of the aged state;
  the probe must stay in the linear regime, otherwise it rejuvenates the sample.

## 4. Steady shear (NEMD)

```lammps
# illustrative, not run: syntax checked against the current LAMMPS manual (fix deform, fix nvt/sllod, compute temp/deform)
unfix           nve                                    # remove the nve + langevin pair of the equilibration script:
unfix           th                                     # nvt/sllod integrates and thermostats on its own
change_box      all triclinic
compute         T all temp/deform                      # temperature of the peculiar (non-streaming) velocity
compute         P all pressure T
variable        rate equal 1.0e-3                      # engineering shear rate, 1/tau
fix             def all deform 0 xy erate ${rate} units box remap v
fix             sl all nvt/sllod temp 1.0 1.0 1.0                  # kick yes (default) superimposes the streaming profile once; compatible with erate
thermo_style    custom step temp c_T c_P[1] c_P[2] c_P[3] c_P[4]    # pxx pyy pzz pxy
```

- `remap v` with `fix nvt/sllod` (default `peculiar no`) is the documented combination; the thermostat uses the temperature
  with the streaming profile removed. Replace the earlier Langevin thermostat; do not run two thermostats.
- `deform 0` (N = 0) updates the box on every step; the manual states this is required for accurate NEMD with `fix nvt/sllod`.
  On an older LAMMPS version the `kick` keyword and N = 0 do not exist: use `deform 1` there and omit `kick`.
- LAMMPS reports the pressure tensor `P = −σ`; the shear stress is `σ_xy = −P_xy` (check the sign against the strain
  direction), normal-stress differences `N₁ = σ_xx − σ_yy`, `N₂ = σ_yy − σ_zz`.
- Viscosity `η(γ̇) = σ_xy/γ̇` after the start-up transient; the stress overshoot of a network appears at strain of order one.
  Steady state needs a total strain well beyond the overshoot; check by block averages. Linear regime: `Wi ≪ 1`, and `η(γ̇)` flat.
- Box flips of the sheared triclinic cell (default `flip yes`) are handled by LAMMPS, but unwrap coordinates and subtract the
  affine displacement before computing non-affine MSD or a convected-frame structure factor.
- Bond swap during shear: neighbour lists rebuild at each swap; keep `cutoff` well below `R₀` so a sheared strand is not
  swapped into an overstretched bond; assign the profile-unbiased temperature to the swap fix (`fix_modify sw temp T`) so its
  Boltzmann criterion does not see the streaming velocity as heat.

## 5. Oscillatory shear and LAOS

```lammps
# illustrative, not run: syntax checked against the current LAMMPS manual (fix deform wiggle, fix nvt/sllod kick)
variable        A  equal 2.0                           # tilt amplitude in sigma;  gamma0 = A / L_y
variable        Tp equal 200.0                         # period = 2 pi / omega, in tau
fix             def all deform 0 xy wiggle ${A} ${Tp} units box remap v
fix             sl all nvt/sllod temp 1.0 1.0 1.0 kick no
```

- `wiggle A Tp` oscillates the tilt factor as `T(t) = T₀ + A sin(2π t/Tp)` (amplitude in distance units; `units box` avoids
  lattice-unit ambiguity, the default is `lattice`). Strain amplitude `γ₀ = A/L_y` with `L_y` the box length along `y`; `ω = 2π/Tp`.
- `kick no` is required: `fix nvt/sllod` defaults to `kick yes`, and the manual states the wiggle style of `fix deform` is not
  compatible with it. N = 0 is required for accurate NEMD with `nvt/sllod`; for older LAMMPS versions see section 4.
- Without the kick no streaming profile is imposed at the start. Discard the first few cycles (check by comparing the stress of
  successive cycles); record `σ(t)` and `γ(t)` at 100 or more
  points per cycle for an integer number of cycles.
- Stress noise in a small box is large: average over replicas and cycles; the signal-to-noise ratio of the stress amplitude scales as `γ₀√(V N_cyc N_rep)`.
- Linear-regime probes (`G'`, `G''` independent of `γ₀`): `γ₀` of order 1% to a few percent for a soft network. Nonlinear LAOS
  scans `γ₀` at fixed `ω` and `ω` at fixed `γ₀`. Harmonic analysis and dissipated work per cycle:
  `trajectory-analysis` (`references/network-dynamics-observables.md`) and `non-equilibrium-theory`.

## 6. Training cycles and memory read-out

1. Prepare the aged reference state (section 3) and copy it to restart files.
2. Train: `n_c` strain cycles at amplitude `γ_t` and frequency `ω_t` (section 5). Monitor convergence to a limit cycle: per-cycle
   dissipated energy and the per-cycle irreversibility `Δ_k = ⟨|r_i(kT) − r_i((k−1)T)|²⟩` (stroboscopic non-affine displacements) either
   decay to zero (reversible state) or plateau (diffusive state). Define "trained" by a stated threshold on these.
3. Read out on copies of the trained state, never on the trained trajectory itself:
   a. amplitude sweep: apply single or few cycles at probe amplitudes `γ_p` and plot `Δ(γ_p)` or `w_cyc(γ_p)`; a kink or onset of
      irreversibility near `γ_t` is the memory signature in several amorphous systems (reported; not universal);
   b. linear response: `G'(ω)`, `G''(ω)` after training versus before (stiffening, softening).
4. Controls: (i) same elapsed time at `γ = 0` (aging control), (ii) training at a different `γ_t`, (iii) untrained replicas of the
   same age. For return-point memory with a sequence of amplitudes, record the order and apply it to fresh copies.
5. Report the number of replicas and cycles; a memory claim needs the aging control to differ from the trained curve.

## 7. Pitfalls

- Thermostat bias: a thermostat that counts the streaming kinetic energy as heat cools the peculiar motion and drags particles
  toward zero lab-frame velocity, which distorts the velocity profile and the stress. Use the profile-unbiased temperature
  (`compute temp/deform`).
- Energy bookkeeping: check that heat to the thermostat per cycle equals `V∮σ dγ` (see `non-equilibrium-theory`). For `nvt/sllod`,
  the thermo keywords `ecouple` and `econserve` include this fix's thermostat energy but not the work done to drive the flow (manual), so
  `ecouple` drifts by the heat to the bath and `econserve` is not conserved. The documented alternative for the oscillatory probe is a
  Langevin thermostat with `tally yes` (needed for `ecouple`) whose temperature compute is `compute temp/deform` (`fix_modify th temp T`).
  In LJ units `thermo_modify norm` defaults to yes, so the thermo energies are per atom: the heat per cycle per atom is `∮σ dγ / ρ`.
- Finite-size effects at low `q` and long relaxation times: crosslink-network relaxation can be limited by the box.
- Sequences of runs (`run` then `unfix`/`fix`): re-initialise temperature computes; a mismatch between the thermostat
  temperature compute and the deformation compute changes the dynamics silently.
- Reproducibility: seeds per replica, LAMMPS version, and the full input stored with the data.
