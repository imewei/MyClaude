# Beamtime and experiment log template

A paste-in template for one beamtime or one experiment series. Copy it into the user's own notes. Fill in only what was observed; write `not recorded` for a field that was missed, never a reconstructed value.

Fields follow the run plan in `../../experiment-designer/references/in-situ-run-plan.md` (planned) and `../../experiment-designer/references/history-dependent-design.md` (specimen history).

Conventions, so the log can be checked with `../../beamtime-experiment-log/scripts/check_log.py` (workflow in `../../beamtime-experiment-log/SKILL.md`, a filled example in `../../beamtime-experiment-log/references/example-log.md`):

- Keep the seven `##` headings and both tables with their columns. Write each bullet as `- Label: value` on one line, and replace each `[fill in ...]` marker with the value, `none`, `n/a` (the field does not apply) or `not recorded`.
- Times are ISO 8601 date and time with a UTC offset, then the clock that produced them: `2031-03-14T09:15:00+00:00 controller`.
- One scan-log row for every scan number the instrument issued, aborted scans included. Actual is `as planned` or the realised values; Deviation is `none` or `<what changed>; reason: <why>`.
- Actual `as planned` means exactly the plan: write it alone or as `as planned (<where the plan is>)`. Any change, however small, is written out in Actual and gets a Deviation entry with a reason; `reason: n/a`, `reason: none` and `reason: tbd` are no reason.
- Write cumulative dose as `<value> (spot <index>)`. It does not fall at the same sample and spot unless the row says `reset`.
- Every scan row carries a monitor or transmission value with its unit, and every spot index used in the dose column has its stage coordinates in a bullet under the scan table, so absolute normalisation and dose can be rebuilt months later.

## Header

- Run or proposal ID: [fill in]
- Facility and beamline: [fill in]
- Dates and team present: [fill in]
- Run-plan version: [fill in: version, date frozen, where it is stored and its checksum; the plan and the analysis plan are fixed before the run, and amendments are logged below with date and reason]
- Claim under test: [fill in]
- Positive control: [fill in]
- Negative control: [fill in]
- Dose limit: [fill in: the limit and where it came from (the repeated-exposure test)]
- Capability map: [fill in: where it is stored, and the dimensions below the margin rule]
- Protocol order: [fill in: protocol IDs and the order per specimen; the seed and the realised order if randomised]
- Analysis plan: [fill in: frozen date, file and checksum; what is fit, the change threshold, the exclusion rules]
- Stop and fallback rules: [fill in: tiers (must have, should have, could have), the stop rule, spare specimens]
- Clock offset: [fill in: detector clock minus controller clock, method, time measured; re-measure at the end of each shift]

## Specimen register

Register every specimen before its first scan; add each later history step with its timestamp when it happens.

| Sample ID | Batch and synthesis date | Preparation (cure, anneal) | History since last erase (steps, times, temperatures, mechanical protocol) | Age zero defined as | Role (training arm, idle control, positive control, sentinel) |
|---|---|---|---|---|---|

## Scan log

One row per scan. Planned values come from the run plan; actual values come from the instrument.

| Scan no. | Start time and clock source | Sample ID | Protocol step | Planned (q range, exposure, frames, attenuation) | Actual | Instrument state | Cumulative dose at this spot | Monitor or transmission | Deviation and reason | Files |
|---|---|---|---|---|---|---|---|---|---|---|

Instrument state at the start and at every change: photon energy, aperture and slit sizes, attenuation, detector and distance, frame time and trigger mode, shutter mode, sample temperature and humidity, rheometer or stage settings (strain, rate, gap), beam current and status, and the offset between detector and protocol-controller clocks.

Write each state as a numbered record (IS1, IS2, ...) in a bullet list under the table, and name the record in force in each row.

- IS1: [fill in: from the time and clock, then the items above]

Monitor or transmission: the incident-beam monitor reading and the sample transmission for the scan, each with its unit and the monitor's calibration, or `not recorded`.

Stage coordinates of each spot: one bullet per sample and spot index named in the dose column, for example `S1 spot 1`, with the stage readout, its unit and frame, and the beam footprint.

- S1 spot 1: [fill in: stage coordinates with units, and the beam footprint]

## Events and deviations

Timestamped lines: beam loss, detector fault, sample failure (bubble, leak, drying), realignment, a change of plan and who decided it. State whether each change was a pre-listed decision point.

Start each line with a timestamp as above. Mark a departure from the plan `DEVIATION:` and give `reason:`. Write `- none` if nothing happened.

## Plan versus actual (end of each shift)

- Scans planned: [fill in: scans planned, scans done, scans lost, and why]
- Tier reached: [fill in: must have, should have, could have]
- Drift-sentinel and positive-control results: [fill in: and whether they passed the tolerance written beforehand]

## Data and transfer checklist

- [ ] Raw frames copied off the acquisition machine, with checksums: [fill in: copy locations and the date the checksums were verified]
- [ ] Calibration, masks and reduction version stored beside the outputs: [fill in: and the reference scans by scan number]
- [ ] Metadata complete for every scan (sample ID and scan number match the register): [fill in: or the scans that are incomplete]

## After the run

- Can support: [fill in: what the data can support]
- Cannot support: [fill in: what the data cannot support, for example no age-matched idle control for arm B]
- Exclusions: [fill in: each excluded scan, the rule from the analysis plan, and the reason]
- Re-measure: [fill in: what must be measured again, the claim it protects, and the date to decide]
- Open questions: [fill in: and the next decision they bear on]
