---
name: beamtime-experiment-log
disable-model-invocation: true
description: Workflow for keeping a beamtime or in situ experiment log complete enough to reanalyse months later - pre-run record (plan version, specimen register with history, protocol order, frozen analysis plan, stop rules), per-scan entry, post-run reconciliation and a not-recorded policy - plus a checker for gaps, clock offsets and unexplained deviations. Use for "keep a beamtime log", "what do I record per scan", "reconcile plan versus actual", "can I reanalyse this run", "check my experiment log", "scans as replicates". Run planning goes to experiment-designer, write-up to scientific-communication.
---

# Beamtime and Experiment Log

A log is reanalysable when someone who was not at the run can rebuild, from the log alone, what each scan measured, on which specimen with what history, in which instrument state and on which clock, and where the run left the plan and why. This skill is the workflow around the existing paste-in [beamtime log template](../experiment-designer/references/beamtime-log-template.md); it does not replace it. The plan the log is checked against is written beforehand: [in situ run plan](../experiment-designer/references/in-situ-run-plan.md) (dose, sampling, frozen analysis plan, fallbacks) and [history-dependent designs](../experiment-designer/references/history-dependent-design.md) (controls, order, history record).

## Scope boundary

| Need | Where |
|---|---|
| Plan the run: dose budget, controls, analysis plan, fallbacks | [experiment-designer](../experiment-designer/SKILL.md) |
| Design the study: replicates, order, power, precision | [research-methodology](../research-methodology/SKILL.md) |
| Report the finished run | [scientific-communication](../scientific-communication/SKILL.md) |
| Physics of the analysis (scattering, XPCS, rheology) | science-suite hubs: `science-suite:statistical-physics` (SAXS/WAXS frames to I(q): then correlation-analysis, saxs-waxs-reduction), `science-suite:continuum-mechanics-and-rheology` |

The `research-practice` hub routes here.

## Conventions the checker relies on

The template states them and its bullets are already labelled; replace each `[fill in ...]` marker. They add precision to the template and do not change its headings or columns.

- Keep the template's seven `##` headings and its two tables, columns unchanged.
- Bullets are `- Label: value`, on one line.
- Times are full ISO 8601 date and time with a UTC offset, then the clock that produced them: `2031-03-14T09:15:00+00:00 controller`.
- One scan-log row for every scan number the instrument issued, aborted ones included, so a gap in numbering is a real fault.
- Actual is exactly `as planned` (or `as planned (<where the plan is>)`) or the realised values; any other wording after `as planned`, such as `as planned except 0.2 s exposure`, is a deviation. Deviation is `none` or `<what changed>; reason: <why>`, and `n/a`, `none`, `tbd` or `-` is no reason.
- Cumulative dose is `<value> (spot <index>)`; each row also carries a monitor or transmission value with its unit.
- The value of any field is the observation, `none`, `n/a` (the field does not apply), or `not recorded`. Nothing else.

## Workflow

### 1. Before the beam is on: pre-run record

Fill Header and Specimen register, then freeze them. Point to the plan files instead of copying them, with version, date frozen and checksum.

- Header bullets: `Run or proposal ID`, `Run-plan version`, `Claim under test`, `Positive control`, `Negative control`, `Dose limit` (and where it came from), `Capability map` (flagged high-risk dimensions), `Protocol order` (IDs and the order per specimen, with the seed if randomised), `Analysis plan` (frozen date, file, checksum), `Stop and fallback rules`, `Clock offset` (value, method, time measured).
- Specimen register: every specimen before its first scan, with batch, preparation, history since the last erase (steps, times, temperatures, mechanical protocol), the definition of age zero and its role. A later history step is added with its timestamp when it happens.
- Measure the clock offset between detector and protocol controller, and plan to re-measure it at the end of each shift.

### 2. During the run: one row per scan

Write the row while the scan is fresh. Field-by-field notes are in `references/log-fields.md`.

- Record instrument state as numbered records (IS1, IS2, ...) at the start and at every change, listed under the scan table; each row names the record in force.
- Record cumulative dose at the spot, with a spot index, as the plan defines it. List the stage coordinates of each sample and spot index under the scan table (`- S1 spot 1: stage x, y, z with units`). A dose that falls at the same spot needs a new spot index or the word `reset`.
- Record the monitor or transmission value of each scan with its unit; without it counts cannot be put on an absolute scale later.
- A departure from the plan gets a `DEVIATION:` event line with a timestamp, `reason:`, who decided, and whether it was a decision point listed in the plan.
- A plan or analysis-plan change is a dated amendment with its reason, never a silent edit.

### 3. End of each shift and after the run: reconcile

Complete the template's last three sections with labelled bullets. Labels the checker looks for: `Scans planned`, `Tier reached`, `Sentinel and positive-control results`; `Raw frames`, `Calibration`, `Metadata`; `Exclusions`, `Re-measure`.

- Plan versus actual: scans planned, done and lost; tier reached; drift-sentinel and positive-control results against the tolerance written beforehand.
- `Exclusions`: each excluded scan with the rule number from the analysis plan and the reason. Rules are fixed before the data are seen; excluded files stay on disk.
- Data and transfer: raw frames copied off the acquisition machine with verified checksums, the second copy's location, calibration, masks and reduction version beside the outputs, reference scans (q-axis standard, background, sentinel) by scan number.
- `Re-measure`: what must be measured again, ranked by the claim it protects, and the date by which to decide.
- What the data can and cannot support.

### 4. Check the log

```bash
python3 scripts/check_log.py my-log.md   # run from this skill's folder; exit 0 means no findings
python3 scripts/check_log.py --self-test # asserts on the example log, edited copies of it, a faulty log, and the template (unfilled is flagged, filled passes)
```

Codes: `a` heading, column or labelled bullet missing; `b` empty or placeholder field, malformed row; `c` scan numbers repeated, missing or backwards; `d` timestamp unreadable, without offset or clock source, or out of order; `e` deviation without a reason, or Planned differing from Actual under `none` or `n/a`; `f` sample ID, instrument-state record or spot not in its list, a register ID repeated, or a cumulative dose with no spot index; `g` cumulative dose falling at the same sample and spot without a new spot index or `reset`. Fix a finding by adding the information or writing `not recorded`. A pass shows the log is complete in form; it does not show the values are right. The checker does not verify clock labels, so an age zero stamped on one clock and a scan on another passes unnoticed. [Filled example the checker passes.](references/example-log.md)

## Not-recorded policy

A missed value is written `not recorded`. Never fill it from memory, from a colleague, or from the neighbouring scan: a reconstructed value cannot be told from a measurement afterwards, so it is worse than a gap. If the value is later recovered from a primary source (file header, instrument log), add a dated amendment line that names the source and leave the original cell as it was. Analysis then treats the field as unknown and reports the result with and without the affected scans.

## Failure modes worth naming

| Defect in the log | What it does to a claim |
|---|---|
| Scans of one specimen treated as replicates | Intervals too narrow, false positives; the specimen is the unit (simulation in [soft-matter examples](../research-methodology/references/soft-matter-examples.md), section 1). Each row needs specimen and batch so one value per specimen can be formed |
| A history step not recorded (thermal, mechanical, storage, time since erase) | The specimen's place on the history and age axes is unknown, so training and ordinary aging cannot be separated |
| Clock offset not logged | Age after a protocol step is uncertain by the offset, a relative error offset/age that is largest at the early points of a log-spaced grid |
| Cumulative dose not recorded | Beam damage cannot be separated from the effect, and the repeated-exposure limit cannot be applied to that spot |
| Instrument state not logged at a change | A step in the data cannot be attributed to the specimen rather than the instrument |
| Plan or analysis plan changed after seeing data, no amendment | The metrics are no longer pre-registered; the result is exploratory |
| Exclusions decided after the result is known | Selective reporting; report with and without |
| Planned differs from Actual, deviation `none` | An unlogged deviation: the run may not be the protocol the claim names |
| Monitor or transmission, or spot coordinates, not recorded | Counts cannot be put on an absolute scale, and which scans shared a spot cannot be checked, so normalisation and dose cannot be rebuilt |

A claim built on such a scan is restricted to what the remaining records support, or the scan goes on the re-measure list.

## Handoff

Reduced data and the closed log go to the analysis and write-up: [scientific-communication](../scientific-communication/SKILL.md) for the protocol table and report; a model fit against the log's ages and states goes through the science-suite hubs named above.

## Further reading in this skill

- `references/log-fields.md`: open when filling a field and unsure what to write (formats, dose, instrument-state items, amendments, what each defect costs).
- `references/example-log.md`: open to copy the layout of a complete log; the checker passes it.
- `scripts/check_log.py`: run it before the data leave the run folder and again when the log is closed.
