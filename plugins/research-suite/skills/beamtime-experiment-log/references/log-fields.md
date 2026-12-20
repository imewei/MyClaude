# Log fields: what to write and why it matters at reanalysis

Field-level notes for the log in `../../experiment-designer/references/beamtime-log-template.md`, filled as in `example-log.md`. The planned values, dose limit and analysis plan come from `../../experiment-designer/references/in-situ-run-plan.md`; the history record from `../../experiment-designer/references/history-dependent-design.md` section 6. This file does not repeat their content.

Contents: 1 Time and clocks; 2 Pre-run record; 3 Scan row; 4 Events and amendments; 5 Reconciliation; 6 Not recorded and recovered values; 7 What a defect costs.

## 1. Time and clocks

- Write full ISO 8601 date and time with a UTC offset (`2031-03-14T09:15:00+00:00`), then the clock label (`controller`, `detector`, `operator`). A time without a date breaks across midnight; a time without an offset breaks across a daylight-saving change or a team working in two time zones.
- A detector timestamp and a protocol-controller timestamp differ by an offset. Measure it, write value, method and time measured in the Header, and measure it again at the end of each shift and after any restart of either machine. If an age after a protocol step is computed as a difference of two timestamps from different clocks, the age is off by the offset; the relative error at age `t` is offset divided by `t`, so it matters most at the earliest points of a log-spaced grid (`../../experiment-designer/references/in-situ-run-plan.md` section 3).
- Define age zero in the specimen register as an event with a timestamp and a clock (end of an anneal, end of a quench), not as "start of the day", on the same clock as the scan start times or with the offset between the two clocks recorded. Label every time, event lines included; the checker cannot verify that labels match.

## 2. Pre-run record

| Item | Write | Reason |
|---|---|---|
| Run-plan version | version, date frozen, file path, checksum | the run is compared with a fixed plan, not with the plan as remembered |
| Claim, controls, dose limit | the claim under test, positive and negative control, the dose limit and the test it came from | a later reader can see what the run was able to show |
| Capability map | where it is, and the dimensions below the margin rule (`../../experiment-designer/references/detailed_plan.md`, step 1) | high-risk measurements are known before the run |
| Protocol IDs and order | the ID list, the order per specimen, and the seed and realised order if the order was randomised | order is a confound when history persists |
| Analysis plan | frozen date, file, checksum: model, fit window, change threshold, exclusion rules | pre-registration only works if the freeze is dated |
| Stop and fallback rules | tiers (must have, should have, could have), the stop rule, spare specimens | a decision to stop or reduce can be told from a failure |
| Specimen register | batch and synthesis date, preparation, history since the last erase, age zero, role | provenance and history place each specimen on the age axis |

Register every specimen before its first scan. When a history step happens (a temperature excursion, a transfer, a storage change), add it with its timestamp at once.

## 3. Scan row

| Field | Write |
|---|---|
| Scan no. | the number the acquisition system issued, unchanged, ending in digits; aborted and repeated scans keep their numbers |
| Start time and clock source | ISO 8601 with offset, then the clock label; the start of acquisition, not the time the file was saved |
| Sample ID | an ID from the specimen register |
| Protocol step | the step ID from the plan and the mechanical or thermal parameters in force (strain amplitude, rate, temperature) |
| Planned, Actual | planned q range, exposure, frames and attenuation; Actual is exactly `as planned` (or `as planned (<where the plan is>)`) or the realised values. Anything else after `as planned`, such as `as planned except 0.2 s exposure`, is a realised value and needs a Deviation entry |
| Instrument state | the record in force (IS1, IS2, ...); each record lists, at the start and at every change, photon energy, apertures and slits, attenuation, detector and distance, frame time and trigger mode, shutter mode, sample temperature and humidity, stage or rheometer settings, beam status |
| Cumulative dose at this spot | exposure so far at this spot, as flux times attenuated exposure time, with a spot index, written `<value> (spot <index>)`; it does not fall at one sample and spot unless the row says `reset`; absorbed dose in Gy only with its method stated (`../../experiment-designer/references/in-situ-run-plan.md` section 2, step 6). Count a spot as fresh only when the footprint does not overlap earlier exposure |
| Monitor or transmission | the incident-beam monitor reading and the sample transmission for this scan, each with its unit, or `not recorded`. Why: they put counts on an absolute scale and turn exposure time into dose, and neither can be rebuilt from the other fields |
| Deviation and reason | `none`, or what changed and `reason: <why>`; `n/a`, `none` and `tbd` are not reasons |
| Files | file names or prefix, including partial files from aborted scans |

Spot coordinates: one bullet under the scan table for each sample and spot index named in the dose column (`- S1 spot 1: stage x, y, z with units and frame; footprint`). Why: the footprint-overlap rule above can only be checked later, and a dose can only be tied to a place on the specimen, if the coordinates were written down.

Technique additions, written into the instrument-state record: for grazing-incidence scattering the incidence angle; for XPCS the coherence-defining aperture, frame time, number of frames and the detector region used (`../../experiment-designer/references/in-situ-run-plan.md` section 7); for in situ rheology the gap, strain or rate protocol and the temperature.

## 4. Events and amendments

- An event line starts with a timestamp. Use `DEVIATION:` when the run leaves the plan, followed by what changed, `reason:`, who decided, and whether it was a decision point listed beforehand. Beam loss, detector faults, sample failure (bubble, leak, drying) and realignment are events too.
- A change to the run plan or to the frozen analysis plan is an amendment: date, what changed, reason, who decided. The frozen file is not edited; the amendment sits in the Header or the events and is applied from its date. Results seen before the amendment are marked as such.

## 5. Reconciliation

- Scans planned, done and lost, each lost scan with a reason. Tier reached.
- Drift-sentinel and positive-control results against the tolerances written beforehand. Run the positive control first; a failure triggers the stop rule.
- Exclusions: list each excluded scan, the rule (from the frozen analysis plan) and the reason. A rule invented after the result is known is an amendment and a reported choice.
- Data and transfer: raw frames unaltered, copied off the acquisition machine during the run, with checksums verified after the copy (for example `sha256sum` on Linux, `shasum -a 256` on macOS), and the location and retention period of each copy. Calibration, masks and reduction version stored beside the outputs.
- Reference scans: name each by scan number and say which scans it applies to (q-axis standard, background or empty cell, dark frames if used, a static-scatterer contrast reference for XPCS, drift sentinel).
- Re-measure list: each item with the claim it protects and the date by which to decide, because beamtime ends before the analysis does.

## 6. Not recorded and recovered values

- `not recorded` means the observation was not made or not kept. It is a result of the run and is carried into the analysis as an unknown.
- A value recovered later from a primary source (detector file header, controller log, facility archive) is added as a dated amendment line naming the source. The original cell stays `not recorded`, so the log shows what was known at the time.
- Do not fill a cell from memory, from a colleague's recollection or from the neighbouring scan. If it matters to a primary comparison, put it on the re-measure list.

## 7. What a defect costs

For each defect: what it limits, and what the claim can still say.

| Defect | Limits | The claim may still say |
|---|---|---|
| Scans treated as replicates | the effective sample size is the number of specimens, not scans | a specimen-level estimate with its interval (`../../research-methodology/references/soft-matter-examples.md`, section 1) |
| Unrecorded history step | placement of the specimen on the history and age axes | results from specimens with complete histories only |
| Clock offset not logged | ages after a step, especially the earliest points | ages much longer than any plausible offset; state the bound if a later measurement gives one |
| Dose not recorded | separation of damage from effect | comparisons between scans whose dose is recorded; a dose recovered from file headers, entered as an amendment (section 6) |
| Instrument state unknown at a change | attribution of a step in the data | comparisons inside one state record |
| Plan or analysis plan changed without an amendment | the status of the pre-registered metrics | an exploratory result |
| Post hoc exclusions | the reported effect size | both results, with and without the exclusions |
| Monitor or transmission not recorded | absolute normalisation of those scans | shape and relative changes within a series with a steady monitor; a monitor value recovered from file headers, entered as an amendment (section 6) |
| Spot coordinates not recorded | whether two scans shared a spot, so the dose at a spot | per-scan results; dose bounds from the repeated-exposure test on fresh spots |
| Gap in scan numbers | confidence that no scans were dropped | nothing about the missing scans; ask the acquisition system for its list |
