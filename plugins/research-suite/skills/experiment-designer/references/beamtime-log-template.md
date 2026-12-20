# Beamtime and experiment log template

A paste-in template for one beamtime or one experiment series. Copy it into the user's own notes. Fill in only what was observed; write `not recorded` for a field that was missed, never a reconstructed value.

Fields follow the run plan in `../../experiment-designer/references/in-situ-run-plan.md` (planned) and `../../experiment-designer/references/history-dependent-design.md` (specimen history).

## Header

- Run or proposal ID, facility, beamline, dates, team present
- Run-plan version and where it is stored (the plan and the analysis plan are fixed before the run; amendments are logged below with date and reason)
- Claim under test, positive control, negative control, dose limit and where it came from (the repeated-exposure test)

## Specimen register

| Sample ID | Batch and synthesis date | Preparation (cure, anneal) | History since last erase (steps, times, temperatures, mechanical protocol) | Age zero defined as | Role (training arm, idle control, positive control, sentinel) |
|---|---|---|---|---|---|

## Scan log

One row per scan. Planned values come from the run plan; actual values come from the instrument.

| Scan no. | Start time and clock source | Sample ID | Protocol step | Planned (q range, exposure, frames, attenuation) | Actual | Instrument state | Cumulative dose at this spot | Deviation and reason | Files |
|---|---|---|---|---|---|---|---|---|---|

Instrument state at the start and at every change: photon energy, aperture and slit sizes, attenuation, detector and distance, frame time and trigger mode, shutter mode, sample temperature and humidity, rheometer or stage settings (strain, rate, gap), beam current and status, and the offset between detector and protocol-controller clocks.

## Events and deviations

Timestamped lines: beam loss, detector fault, sample failure (bubble, leak, drying), realignment, a change of plan and who decided it. State whether each change was a pre-listed decision point.

## Plan versus actual (end of each shift)

- Scans planned, scans done, scans lost, and why
- Tier reached (must have, should have, could have)
- Drift-sentinel and positive-control results, and whether they passed the tolerance written beforehand

## Data and transfer checklist

- Raw frames copied off the acquisition machine, with checksums
- Calibration, masks and reduction version stored beside the outputs
- Metadata complete for every scan (sample ID and scan number match the register)

## After the run

- What the data can support and what it cannot (for example no age-matched idle control for arm B)
- Open questions and the next decision they bear on
