# In situ synchrotron run plan (SAXS, WAXS, GISAXS, XPCS)

Beamtime is limited and a failed shift cannot be repeated, so the run plan fixes dose, sampling, analysis and fallbacks before the beam is on. This file extends `detailed_plan.md` and `multimodal_sequencing.md`; it does not replace them. Detector frames to I(q), q-window and anisotropy: `science-suite:statistical-physics` (then correlation-analysis, saxs-waxs-reduction). Instrument numbers (flux, frame rate, damage thresholds) are not given here: they depend on beamline, sample and photon energy, and come from the capability baseline file and from the tests below. Mark a value `[fill in from the test]` until it is measured.

Contents: 1 Parts and where they go; 2 Dose budget and damage tests; 3 Kinetics sampling; 4 Analysis plan frozen before the run; 5 Fallbacks; 6 Data management and run log; 7 XPCS checks; 8 Capability-map dimensions to add.

## 1. Parts and where they go in `## Detailed plan`

| Part | Subsection |
|---|---|
| Dose, flux and contrast rows | `### Instrument capability map` (add as technique-specific dimensions, section 8) |
| Repeated-exposure and attenuation tests, drift sentinel | `### Controls` |
| What is fit, what counts as a change, exclusion rules, model comparison | `### Pre-registered metrics` |
| Per-spot and per-specimen exposure limits | `### Dose budget` |
| Time grid and age windows | `### Kinetics sampling` |
| Fallback tiers, spare specimens | `### Fallbacks` |
| Metadata, naming, copies | `### Data management` |

Each extra heading must avoid the five reserved words listed in `history-dependent-design.md` section 7.

## 2. Dose budget and damage tests

Beam damage (bond scission, crosslinking, bubbles, loss of solvent) and heating can mimic or erase the effect under study. Treat dose as a variable to control.

1. **Define damage observables** before the run: low-q intensity, peak position and width, Porod or high-q slope, a WAXS peak, transmission, visible change, and for XPCS the relaxation rate.
2. **Repeated-exposure control.** On a fresh spot, expose repeatedly at the planned flux and exposure, spaced as in the real run. Compare the last frame with the first on the damage observables. The sample passes if changes stay under a tolerance written beforehand (in `### Pre-registered metrics`). Repeat for each material class, since sensitivity changes with composition, filler and solvent.
3. **Attenuation series (XPCS).** Measure the relaxation rate at three or more attenuations. If the rate depends on dose rate, the dynamics are beam-influenced; work where it is flat within error, or state the extrapolation to zero dose rate and its assumption.
4. **Spot-to-spot check.** After the run, compare an irradiated spot with a fresh one. This separates damage from heterogeneity.
5. **Heating.** Soft samples conduct heat poorly. Test with a temperature-sensitive feature calibrated in the lab, not by assumption.
6. **Budget.** Record cumulative exposure per spot as flux times attenuated exposure time, and absorbed dose (Gy, J/kg) if you can compute it from photon energy, absorption and density, with the method stated. From the test, set the number of frames per spot and the translation step to a fresh spot. Refresh or translate the sample between exposures for sequences that are long against the damage limit.

## 3. Kinetics sampling

After a step (quench, strain step, temperature jump) or during aging, the response changes over decades, so sample on a log grid: `t_k = t_0 * 10**(k/m)`, `k = 0 ... m*D`, with `m` points per decade and `D = log10(t_max/t_0)` decades. Four to ten points per decade is a common choice; set `m` from the precision test in `precision-planning.md`, not by habit.

- `t_0` is limited by frame time, dead time and trigger or mixing delay; `t_max` by beamtime and the dose limit.
- Cover the expected relaxation time from well below to well above it; a window that only reaches the relaxation time leaves the amplitude and the stretching exponent poorly determined (simulation in `precision-planning.md`).
- Acquire at the fastest planned frame time and bin to a log grid in reduction, when dose and storage allow. Keep the raw frames.
- For aging, set age windows as a fixed fraction of age so each window sees a similar relative change. Define age zero and synchronise detector and protocol-controller clocks; log the offset.

## 4. Analysis plan frozen before the run

Put in `### Pre-registered metrics`, dated and unchanged after the run except by a logged amendment.

- **What is fit:** model forms (for relaxation: stretched exponential against a multi-mode fit, with the selection criterion), fit window, q binning, background, masks, free and fixed parameters (contrast and baseline, if fixed, from which measurement).
- **What counts as a change:** a difference larger than a stated multiple of the largest of repeat scatter, drift-sentinel scatter and specimen-to-specimen spread, in a stated direction.
- **Exclusions:** objective rules for bad frames, beam dumps and detector artefacts; log each exclusion with the reason.
- **Adaptation:** list the decision points at which the plan may change, and what result triggers which change.
- **Uncertainty method:** profile likelihood or Bayesian intervals for relaxation times, and specimen-level aggregation (`history-dependent-design.md` section 4).

## 5. Fallbacks

Tier the plan: must have (the positive control and the one decisive comparison), should have, could have. Name spare specimens, a reduced q range or fewer conditions if the detector fails, a bench measurement (rheology, lab-source scattering) that keeps part of the claim alive, and stop rules for the whole campaign. Run the positive control first: if it fails, stop before spending the rest. Keep 60 to 70 percent of the shifts on the primary measurement (`detailed_plan.md`).

## 6. Data management and run log

- Keep raw frames unaltered, with checksums, and copy them off the acquisition machine during the run. Confirm the facility's transfer path and retention period before the run.
- Store reduction code version, calibration (q axis, geometry), masks and parameters beside every output.
- Metadata per scan: sample identifier, batch, pointer to the specimen history record, temperature and humidity, mechanical or thermal protocol step, photon energy, attenuation, detector and distance, aperture, frame time, number of frames, scan number, timestamps, beam status.
- Log plan against actual for every scan, with the reason for each deviation. The template is `beamtime-log-template.md` in this folder.

## 7. XPCS checks

For homodyne data with fully developed speckle the Siegert relation is `g2(q,tau) = 1 + beta * |g1(q,tau)|**2`, where `beta` is the speckle contrast and `g1` the normalised field correlation. Static scattering mixes in a heterodyne term that changes the shape of `g2 - 1`; fit a model that includes it when static scattering is present.

- **Two-time function.** `C(q; t1, t2) = <I(t1) I(t2)>_pix / (<I(t1)>_pix <I(t2)>_pix)` over pixels in a q bin. The one-time `g2(tau)` is the average of `C(t, t+tau)` over `t`, which is meaningful only if `C` depends on `t2 - t1`.
- **Stationarity check.** (a) Look at `C` for a diagonal band whose width changes with `t`. (b) Fit `g2` in three or more non-overlapping windows and compare relaxation time and exponent against bootstrap intervals over pixels; write the pass tolerance beforehand. (c) Plot mean intensity against time to catch beam decay or sample change. If the dynamics age, report the relaxation time against age, not one `g2`.
- **Beam-induced dynamics.** Attenuation series, section 2.
- **Contrast reference.** Measure `beta` on a static scatterer (for example silica aerogel) in the same optical setup. A fitted `beta` well below it means part of the decay is faster than the first delay, or the speckle is under-resolved.
- **Time-constant convention.** If `g1 = exp(-(tau/tau_1)**alpha)`, then `g2 - 1 = beta * exp(-(tau/tau_2)**alpha)` with `tau_2 = tau_1 * 2**(-1/alpha)`. State which function a quoted relaxation time refers to. `alpha > 1` (compressed) occurs in jammed and gel-like systems; do not assume `alpha <= 1`.
- **Coherence-flux trade-off.** A smaller coherence-defining aperture raises speckle contrast and lowers flux roughly in proportion to its area. Raising flux raises count rate and dose rate together, so the damage tests, not the flux, set the operating point. The signal-to-noise ratio of `g2 - 1` grows with `beta`, with the mean count rate per pixel and with the square root of the number of pixels and frames averaged at low counts per pixel per frame (the growth with count rate saturates once beta times the mean count per pixel reaches about 1). Match speckle size to pixel size through the detector distance: pixels much larger than a speckle wash out the contrast, and pixels much smaller than a speckle spend detector area on correlated pixels; for a fixed detector area and flux (counts per pixel proportional to pixel area, low-count regime) the signal-to-noise ratio scales as pixel size `a` for `a` below the speckle size `s` and as `s**2/a` above it (contrast falls as `(s/a)**2`), so the optimum is a speckle about one pixel wide.

## 8. Capability-map dimensions to add

Add to the required dimensions in `detailed_plan.md` step 1, each with the 3x margin rule: dose per exposure and cumulative dose against the damage limit; coherent flux times contrast against the count rate needed for the target relaxation time; minimum delay against the fastest relaxation expected; q range against the structural feature. Sample environment (temperature, shear or strain control, sealed cell) is a control variable and belongs in the same map.
