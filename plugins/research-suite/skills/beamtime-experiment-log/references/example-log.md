# Example log (fictional)

A fictional, generic log in the layout of `../../experiment-designer/references/beamtime-log-template.md`, filled by the conventions in `../SKILL.md`. Every name, date, value and unit below is invented for illustration (exposure units and monitor counts, `mon`, are arbitrary; `T` is a transmission fraction). `python3 ../scripts/check_log.py example-log.md` reports no findings. Copy the layout, not the values.

## Header

- Run or proposal ID: EX-0001 (fictional)
- Facility and beamline: unnamed synchrotron source, unnamed beamline (generic example)
- Dates and team present: 2031-03-14 to 2031-03-15; operator A, operator B
- Run-plan version: v3, frozen 2031-03-10, stored as `plans/run-plan-v3.md` (checksum recorded beside it); amendments: none
- Claim under test: training at strain amplitude A lengthens the relaxation time measured by a weak read-out (P1, P3), relative to an age-matched idle specimen
- Positive control: S3, a specimen class with documented memory for this read-out (plan v3 section 5)
- Negative control: S2, untrained and age-matched to S1
- Dose limit: 40 exposure units per spot, from the repeated-exposure test on a fresh spot before this run (plan v3 section 2)
- Capability map: plan v3 section 1; frame time at the highest q is below the 3x margin and flagged high-risk (mitigation: bin frames in reduction)
- Protocol order: P1 read-out, then P2 training, then P3 read-out; S1 and S3 run P1, P2, P3; S2 idles between P1 and P3 (IDs defined in plan v3 section 4)
- Analysis plan: frozen 2031-03-10 as `plans/analysis-plan-v2.md`; fit model, exclusion rules and change threshold are written there; amendments: none
- Stop and fallback rules: stop and re-plan if S3 fails its tolerance at P3; tiers must have, should have, could have (plan v3 section 5)
- Clock offset: detector clock minus controller clock = +0.8 s, measured with a shared trigger pulse at 2031-03-14T08:45:00+00:00 (controller); re-measure at the end of each shift

## Specimen register

| Sample ID | Batch and synthesis date | Preparation (cure, anneal) | History since last erase (steps, times, temperatures, mechanical protocol) | Age zero defined as | Role (training arm, idle control, positive control, sentinel) |
|---|---|---|---|---|---|
| CAL | n/a | n/a | none | n/a | calibration standard |
| SENT | n/a | n/a | none | n/a | sentinel (static reference) |
| S1 | B1, 2031-02-20 | cured 12 h at 60 C; stored sealed at 25 C | anneal 2 h at 90 C ending 2031-03-13T16:00:00+00:00 (controller); sealed storage at 25 C since; no mechanical step before scan 4 | end of the anneal | training arm |
| S2 | B1, 2031-02-20 | as S1 | as S1; anneal ended 2031-03-13T16:05:00+00:00 (controller) | end of the anneal | idle control |
| S3 | B2, 2031-02-27 | cured 12 h at 60 C; stored sealed at 25 C | as S1; anneal ended 2031-03-13T16:10:00+00:00 (controller) | end of the anneal | positive control |

## Scan log

| Scan no. | Start time and clock source | Sample ID | Protocol step | Planned (q range, exposure, frames, attenuation) | Actual | Instrument state | Cumulative dose at this spot | Monitor or transmission | Deviation and reason | Files |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2031-03-14T09:00:00+00:00 controller | CAL | calibration | q 0.01-0.3 1/nm; 0.1 s x 20; att 3 | as planned | IS1 | 2 (spot 1) | mon 0.24e6; T 0.80 | none | scan0001 |
| 2 | 2031-03-14T09:15:00+00:00 controller | S3 | P1 read-out | q 0.01-0.3 1/nm; 0.1 s x 100; att 3 | as planned | IS1 | 10 (spot 1) | mon 1.20e6; T 0.62 | none | scan0002 |
| 3 | 2031-03-14T09:30:00+00:00 controller | SENT | sentinel step | q 0.01-0.3 1/nm; 0.1 s x 50; att 3 | as planned | IS1 | 5 (spot 1) | mon 0.60e6; T 0.90 | none | scan0003 |
| 4 | 2031-03-14T09:50:00+00:00 controller | S1 | P1 read-out | q 0.01-0.3 1/nm; 0.1 s x 100; att 3 | as planned | IS1 | 10 (spot 1) | mon 1.20e6; T 0.61 | none | scan0004 |
| 5 | 2031-03-14T10:10:00+00:00 controller | S2 | P1 read-out | q 0.01-0.3 1/nm; 0.1 s x 100; att 3 | as planned | IS1 | 10 (spot 1) | mon 1.19e6; T 0.61 | none | scan0005 |
| 6 | 2031-03-14T10:30:00+00:00 controller | S3 | P2 training | amplitude A, 50 cycles; 0.1 s x 100; att 3 | as planned | IS1 | 20 (spot 1) | mon 1.20e6; T 0.62 | none | scan0006 |
| 7 | 2031-03-14T10:48:00+00:00 controller | S1 | P2 training | amplitude A, 50 cycles; 0.1 s x 100; att 3 | 38 of 50 cycles; 0.1 s x 80 | IS1 | 18 (spot 1) | mon 0.97e6; T 0.61 | training stopped after 38 of 50 cycles; reason: stage interlock trip, see event 10:52 | scan0007 |
| 8 | 2031-03-14T11:20:00+00:00 controller | S3 | P3 read-out | q 0.01-0.3 1/nm; 0.1 s x 100; att 3 | as planned | IS2 | 30 (spot 1) | mon 1.20e6; T 0.62 | none | scan0008 |
| 9 | 2031-03-14T11:40:00+00:00 controller | S1 | P3 read-out | q 0.01-0.3 1/nm; 0.1 s x 100; att 3 | as planned | IS2 | 28 (spot 1) | mon 1.20e6; T 0.60 | none | scan0009 |
| 10 | 2031-03-14T12:31:00+00:00 controller | S2 | P3 read-out | q 0.01-0.3 1/nm; 0.1 s x 100; att 3 | aborted after 3 s | IS2 | 13 (spot 1) | mon 0.36e6 (partial); T 0.61 | scan aborted; reason: beam dump at 12:31, see event 12:32 | scan0010 (partial) |
| 11 | 2031-03-14T12:40:00+00:00 controller | S2 | P3 read-out | q 0.01-0.3 1/nm; 0.1 s x 100; att 3 | as planned (file header) | not recorded | not recorded | mon 1.19e6; T 0.61 | none | scan0011 |
| 12 | 2031-03-14T13:05:00+00:00 controller | SENT | sentinel step | q 0.01-0.3 1/nm; 0.1 s x 50; att 3 | as planned | IS2 | 10 (spot 1) | mon 0.60e6; T 0.90 | none | scan0012 |

Instrument state records (start, and every change):

- IS1: from 2031-03-14T09:00:00+00:00 (controller); photon energy 10 keV; aperture 20 um; attenuation 3; detector distance 4.0 m; frame time 0.1 s, internal trigger; shutter open per exposure; sample temperature 25.0 C, sealed cell; rheometer gap 1.00 mm, strain and rate set by protocol step; beam status normal
- IS2: from 2031-03-14T11:05:00+00:00 (controller); as IS1 except rheometer gap re-zeroed after the stage trip, now 1.02 mm

Spot coordinates (one bullet per sample and spot index named in the dose column; controller stage readout):

- CAL spot 1: stage x 10.00 mm, y 5.00 mm, z 0.00 mm; footprint 0.05 mm
- SENT spot 1: stage x 20.00 mm, y 5.00 mm, z 0.00 mm; footprint 0.05 mm
- S1 spot 1: stage x 30.00 mm, y 5.00 mm, z 0.00 mm; footprint 0.05 mm
- S2 spot 1: stage x 40.00 mm, y 5.00 mm, z 0.00 mm; footprint 0.05 mm
- S3 spot 1: stage x 50.00 mm, y 5.00 mm, z 0.00 mm; footprint 0.05 mm

## Events and deviations

- 2031-03-14T08:45:00+00:00 (controller) clock offset measured with a shared trigger pulse, +0.8 s (detector minus controller)
- 2031-03-14T10:52:00+00:00 (controller) DEVIATION: stage interlock trip stopped the training of S1 after 38 of 50 cycles; reason: interlock tripped, cause not determined; decided by operator A; not a pre-listed decision point
- 2031-03-14T11:05:00+00:00 (controller) rheometer gap re-zeroed after the trip; instrument state record IS2 started
- 2031-03-14T12:32:00+00:00 (controller) DEVIATION: scan 10 aborted and repeated as scan 11; reason: beam dump; pre-listed decision point (plan v3 section 5)
- 2031-03-14T12:55:00+00:00 (controller) the instrument state log for scan 11 could not be retrieved; its state and dose are marked not recorded
- 2031-03-14T17:50:00+00:00 (controller) clock offset re-measured with a shared trigger pulse, +0.9 s (end of shift 1)

## Plan versus actual (end of shift 1)

- Scans planned: 11 planned, 12 logged; scan 10 was an aborted attempt repeated as scan 11; scans lost: 0
- Tier reached: must have done (positive control and the S1 versus S2 comparison), with S1 trained for 38 of 50 cycles and the state of scan 11 not recorded; should have and could have not started
- Sentinel and positive-control results: sentinel scans 3 and 12 within the tolerance written in plan v3 section 5 (values in `analysis/sentinel.csv`); S3 at P3 passed its tolerance

## Data and transfer checklist

- [x] Raw frames copied off the acquisition machine: second copy on a separate storage volume, checksums in `raw/SHA256SUMS`, verified 2031-03-14T18:30:00+00:00 (controller)
- [x] Calibration, masks and reduction version stored beside the outputs: q-axis calibration from scan 1; masks `masks/mask_v1`; reduction version `reduce-0.1-example`; reference scans: sentinel 3 and 12; empty-cell background not recorded (not measured in shift 1)
- [x] Metadata complete for every scan: yes except scan 11 (instrument state and dose not recorded); sample IDs and scan numbers match the register

## After the run

- Exclusions: scan 10 only (aborted scan, rule 3 of analysis plan v2); S1 stays in the analysis as trained for 38 of 50 cycles and is reported as such; no other exclusions
- Can support: the positive-control response, and the S1 versus S2 contrast as a single-specimen observation for a 38-cycle training
- Cannot support: any specimen-level claim (one specimen per arm, so scans on a specimen are not replicates); a dependence on training length (one length only); S2's read-out state at scan 11 until it is recovered from the detector header
- Re-measure: S2 at P3 on a fresh specimen if the state of scan 11 cannot be recovered by 2031-03-20; the empty-cell background; S1 training to 50 cycles on a fresh specimen if beamtime allows
- Open questions: the cause of the interlock trip; whether 38 cycles write the memory (decides the next shift)
