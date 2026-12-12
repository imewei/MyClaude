# Stage 9: Adversarial review and refinement

Reviewed artifacts: 01_primitives.md through 08_evidence.md (plus T1, T2 or T3 if they exist).

Primary idea: <C-number and title; the C-number equals the Stage 5 Primary. Keep this as its own line, once, before the first heading.>

## Reviewer perspectives

One row per perspective, the single most damaging objection each. Severity is fatal, major or minor. Resolution starts with `scope change:`, `validation step:`, `loop-back to stage N:` or `accepted risk` (never for fatal).

| Perspective | Objection | Severity | Resolution |
|---|---|---|---|
| Domain expert | <Is this problem genuinely important? Strongest objection, naming the row or sentence it attacks> | <fatal, major or minor> | <resolution> |
| Novelty skeptic | <Has this already been done? Cite a work with a locator or write UNVERIFIED> | <fatal, major or minor> | <resolution> |
| Theorist | <Is the conceptual foundation sound?> | <fatal, major or minor> | <resolution> |
| Methodologist | <Can the proposed methods answer the question?> | <fatal, major or minor> | <resolution> |
| Statistician | <Will the evidence support the conclusions?> | <fatal, major or minor> | <resolution> |
| Feasibility reviewer | <Can this realistically be completed?> | <fatal, major or minor> | <resolution> |
| Funding reviewer | <Why should we invest now?> | <fatal, major or minor> | <resolution> |
| Impact reviewer | <What changes if the research succeeds?> | <fatal, major or minor> | <resolution> |

## Fatal flaws

none unresolved

The line above must be exactly `none unresolved`, with nothing after it. If a fatal flaw is still open, replace it with one bullet per flaw, each of the form `- loop-back to stage N: the flaw`; the review can be saved but the `--gate` check fails and the concept note is not built. Delete these instruction lines once filled.

## Loop-backs

One record per earlier artifact this review changes. Required when any objection is fatal or any resolution is a loop-back; otherwise write `none`. Use `done` only after the file has actually been changed; use `pending` for a loop-back still to do (the `--gate` check fails while any record is pending).

- done: Stage <N>, <0N_artifact.md>: <what changed in that file, before to after>
- pending: Stage <N>, <0N_artifact.md>: <what must change>

## Premortem

### Narrative

<Past-tense failure story, 150 to 400 words: the project has failed two years on. Specific months, named incidents, the decision point where the first sign was ignored. Seed it with the fatal and major objections above.>

### Clusters

| Cluster | Root cause | Cheapest early signal | Change made |
|---|---|---|---|
| <name> | <theoretical error, measurement artifact, scale or resource limit, external dependency, timeline mismatch, or other> | <diagnostic visible in month 1 or 2> | <milestone or edit added to 07 or 08> |
| <name> | <root cause> | <early signal> | <change made> |

## Kill switch

<Given $100k and three months to disprove the primary claim, the experiment or edge case you would run, and the result that refutes it. Fold it into the claim's Refuted-if or Fails-if line in 07_architecture.md, or say it is unresolved.>

## Bottleneck route

This is the covered-aims list: one `- Aim N:` line for every aim in the Aims table of 07_architecture.md, and none for an aim it does not have. Delete this line once filled.

- Aim 1: if <technique X> fails to deliver <resolution, convergence or signal>, pivot to <technique Y>, which relaxes assumption <Z>.
- Aim 2: if <X> fails, pivot to <Y>, which relaxes assumption <Z>.
- Aim 3: if <X> fails, pivot to <Y>, which relaxes assumption <Z>.

## Decision

- Decision: <Proceed | Refine | Pivot | Abandon>
- Highest-priority uncertainty: <the one unknown whose resolution most changes the plan; copy this line into `top_uncertainty` in `_state.yaml`>
- Next action: <the single step with the greatest information gain for the least effort>

## Weakest assumption
- Assumption: <one sentence>
- Collapses the idea if wrong: yes | no
- Cheapest test: <one sentence>
- Changes direction if resolved: yes | no
