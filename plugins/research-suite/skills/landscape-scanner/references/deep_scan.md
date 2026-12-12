# Deep mode for Pass B (optional)

Steelmanning, a gap matrix and a Reviewer 2 pass against a candidate's gap. Use it when Pass B returned UNCLEAR for a candidate that still looks best, when two candidates score close in Stage 5 and the literature decides between them, or when the user asks for a survey, steelman notes or a gap matrix. It appends a `## Deep scan` section to `04_landscape.md` after Pass B; it never replaces Pass A or Pass B. It runs in the Literature investigator role, ideally in a fresh sub-agent given only the artifacts.

The product is a synthesis the user could defend in front of someone who wrote one of the cited papers.

## 1. Build a three-layer search plan
Follow `search_strategy.md`. Layer 1 is the foundational papers the subfield cites without rereading. Layer 2 is the recent papers that moved the state of the art on this phenomenon. Layer 3 is adjacent fields that met the phenomenon from another angle. Show the plan before executing; the user can usually name the two or three papers that define the subfield. Log the span in the `Window:` line.

## 2. Steelman every paper
Use `../templates/steelman_note.md`. Three fields are required: the strongest claim in the authors' own most ambitious phrasing, the specific regime or parameter range where it breaks, and the residual uncertainty that bears on the candidate. A break-conditions field that says "fails in extreme cases" has not been steelmanned; dig further or mark the paper "not fully surveyed".

## 3. Build the gap matrix
Use `../templates/gap_matrix.md`. Rows are phenomena or sub-questions, columns are methods, cells say what is known with a citation. Empty cells are candidate gaps; verify each is real, tractable and consequential, and name its gap type.
State the gap as a failure, not an absence: a governing equation that does not apply in this regime, a model that breaks at a boundary. "Nobody has measured this yet" is not a gap; a framework that cannot explain the phenomenon is. Check Layer 3 for the empty cell before declaring it open.

## 4. Reviewer 2 pass against the gap
Use `../../_research-commons/templates/reviewer2_persona.md`. The reviewer argues the gap is not real, not tractable, or not consequential. Append the transcript and write a rebuttal under each argument; the gap stands only when every argument has a rebuttal or has been absorbed as a revision to the candidate. If the critique comes back soft, re-prompt with the harsher calibration in the persona file.

## 5. Synthesis
Two or three paragraphs: what the field knows, what it does not, where the candidate fits. Write them last, after the steelmanning. Update the Pass B verdict if the deep scan changed it.

## Failure modes
- Padding the bibliography with papers not read past the abstract. List fewer, honestly.
- A gap matrix where every cell cites the same two or three papers: the rows and columns are not distinct, or the literature is thinner than it looks.
- A Reviewer 2 pass that produces only nitpicks. It should challenge the gap's existence.
- Skipping Layer 3 because adjacent fields "aren't relevant". They usually are, and the user does not know which until they look.

## Scripts
`../scripts/dedupe_refs.py` deduplicates a `.bib` by DOI. `../scripts/bib_to_steelman.py` turns a `.bib` into steelman stubs.
