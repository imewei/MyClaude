# Premortem failure narrative

Write as past-tense prose. Assume the project has failed two years from now and describe the failure as history. Seed each narrative with a fatal or major objection from `## Reviewer perspectives`, then add failure modes the reviewers did not name.

## Format

Each narrative is 150 to 400 words and covers:

1. **The opening situation.** What the plan looked like when work started.
2. **The first sign of trouble.** What was seen, when, by whom: a measurement that missed the prediction, a milestone that slipped, a sample that misbehaved.
3. **Why the first sign was not acted on.** Often the most informative part: the sign was rationalized, blamed on noise, or postponed.
4. **The compounding phase.** What made it worse over the next months.
5. **The end state.** The paper not written, the wrong paper published, the move to other work.

## Worked example (compressed)

> The RheoX spectral-gap project began well in month 1. The simulation ran, the dimensionless form was clean, and benchtop rheology put the slurry in the expected range. The month-3 beamtime went smoothly.
>
> The first sign of trouble came in the month-3 reduction. The predicted gap collapse was 1.5 (dimensionless); the measured shift was about 0.3. That sat inside the parametric uncertainty of the prediction, so we blamed a volume fraction slightly below target and planned a re-sample.
>
> At the month-7 beamtime a new postdoc prepared samples with a modified protocol, and the data showed no collapse at all. We spent a week showing the samples matched specification, re-ran the simulation with characterized inputs, and still predicted a collapse. We booked month 10 and, in the meantime, tightened the prototype convergence. The month-10 data matched month 7.
>
> By month 14 the group concluded that the gray-box closure had absorbed a theoretical error during training, and the error appeared only on real measurements. By then two people had left and the follow-up proposal rested on a claim nobody could defend. The project closed in month 22 with a paper on the simulation framework alone; another group published a measurement-first paper in month 19 showing the gap exists but arrives later than the early-warning framing needed.

## What this narrative exposes

- The month-3 deviation (0.3 against a predicted 1.5) should have forced a theory review; "within parametric uncertainty" showed the prediction was underconstrained.
- The gray-box closure had no out-of-distribution check before real data (a Stage 8 pilot gap that surfaced late).
- The month-7 debrief spent its effort on sample characterization, the easy check, before revisiting the theory, the hard one.

## Clusters and early signals (the table in `## Premortem`)

| Cluster | Root cause | Cheapest early signal | Change made |
|---|---|---|---|
| Underconstrained prediction | theoretical error | any observable below 50% of predicted magnitude by month 4 | milestone in 08_evidence.md: mandatory theory review, not re-characterization |
| Unvalidated closure | measurement artifact | closure fails an out-of-distribution test in month 2 | pilot row added to 08_evidence.md with a pass criterion before real data |
| Silent continuation | timeline mismatch | no external go/no-go review by month 6 | month-6 review with the outside collaborator, using the one-page summary |

## The discipline

Past tense, specific months, named incidents. Future-conditional phrasing ("we might have") lets the imagination hedge and produces generic warnings. Clusters must differ by root cause; if one cluster carries everything, the narrative was too narrow. Every early signal becomes a milestone or an edit in the earlier artifact, and the `Change made` column records it.
