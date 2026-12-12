# Selection: [idea slug]

<!-- Stage 5, Research strategist role. Hard rejection first, then the weights. A high score never
rescues a hard-rejected candidate. Score only candidates shortlisted in 04_landscape.md. Scores 1 to 5.
Weighted /100 = sum(weight * score / 5). Run rank_ideas.py --landscape 04_landscape.md 05_selection.md to recompute.
Candidate ids must be on the 04 Shortlist, and primary and backups need a PARTIAL or OPEN Pass B verdict; a SOLVED Pass B verdict means Rejected = yes with Unresolved novelty = yes. -->

## Hard rejection
<!-- Every column is worded so yes means the criterion fails. Any yes means Rejected = yes; all no means Rejected = no.
Cite the artifact line or source behind each yes. A Rejected = yes with all no needs a line "- C1 reason: ..." under the table. -->
| Candidate | Essential data inaccessible | Unacceptable ethics | Unresolved novelty | Cannot produce meaningful evidence | Rejected |
|---|---|---|---|---|---|
| [C1] | [yes or no] | [yes or no] | [yes or no] | [yes or no] | [yes or no] |

## Scores
Weights and bands are heuristics. To adapt them, edit the declared weights in the header (they must sum to 100)
and this line, and log why. The checker reads both.
**Bands.** Strong >=80, Promising 65-79, Marginal 50-64, Weak <50

| Candidate | Significance (20) | Novelty (20) | Feasibility (15) | Testability (15) | Mechanistic depth (10) | Resource alignment (10) | Broader impact (10) | Weighted /100 | Band |
|---|---|---|---|---|---|---|---|---|---|
| [C1] | [1-5] | [1-5] | [1-5] | [1-5] | [1-5] | [1-5] | [1-5] | [total] | [band] |

## Score notes
<!-- One line per scored candidate and criterion, in the form "- C1 novelty: reason", naming its evidence from
04_landscape.md. Novelty must agree with the Pass B verdict. -->
- [C1] [criterion]: [one-line justification]

## Portfolio
**Primary.** [C<n>]
**Backup 1.** [C<n>]
**Backup 2.** [C<n> or none]
<!-- Add "**Override reason.** ..." only if the primary is not the top non-rejected candidate by score. -->

## Weakest assumption
- Assumption: [one sentence, about the primary idea]
- Collapses the idea if wrong: [yes | no]
- Cheapest test: [one sentence]
- Changes direction if resolved: [yes | no]
