# Drafting

Contents: what the reader needs; prose; claim strength; figures; prose passes; Chinese text.

## What the reader needs

A reviewer reads many proposals and looks for reasons to stop. Each section answers one question of theirs.

| Section | The reader asks | It fails when |
|---|---|---|
| Opening | What is unknown, and why does it matter now? | it describes how large or popular the field is |
| Background and gap | Why has nobody settled this? | it lists papers one by one; it says "little is known" without naming what was tried |
| Aims | What exactly will I learn, and could it turn out otherwise? | an aim is an activity ("study", "explore"); aim 2 dies if aim 1 fails |
| Methods | Would this design tell the two explanations apart? | it lists instruments without the comparison, the control or the analysis |
| Risks | Do they know what will go wrong? | every risk is mild and has a perfect fallback |
| Timeline | Does the order follow from the dependencies? | every task takes six months |
| Significance | What changes if it works, and if it does not? | it promises that a field will be transformed |

Methods earn most of the credibility. For each aim give the comparison made, the control, the quantity measured and its expected size, the analysis with its uncertainty, the result that would refute the aim, and what happens then. For a model or simulation also give the governing equations or force field, the sizes and times it reaches beside the real ones in the same units (for reduced units, say what one unit stands for and how many decades are missing), the convergence test, the validation data and the computing cost.

## Prose

Connected paragraphs carry the argument, because the links between statements are the argument. Use a list only for aims, milestones and items the call asks to be listed; use a table for a design matrix or timeline. Start a paragraph with its point, then the evidence, then what it means for this proposal.

Open with the field's own problem. Weak: "In recent years, vitrimers have attracted significant attention." Better: "A vitrimer relaxes stress by exchanging bonds, yet two networks with the same exchange rate can relax a hundred times apart." (Use a real, sourced fact.)

Replace praise with a quantity: not "a novel, highly accurate method" but what it resolves that the present one does not. For an English proposal run `python3 ${CLAUDE_PLUGIN_ROOT}/skills/_research-commons/scripts/style_lint.py <file>`, which flags marketing words and em dashes; a flagged word that is a technical term stays.

## Claim strength

Match the verb to the evidence, and do not hedge what is established.

- Established: plain present tense with a source.
- One study, or an untested extension: "suggests", "is consistent with", with its conditions.
- Our expectation: "we expect", with the reason, and the result that would change our mind.
- Our plan: "we will measure". A plan is certain; its outcome is not. Never "we will prove".

A tag marks a number and does not replace it: `render` removes `{C1}`, so a table cell holding only the tag comes out empty.

## Figures

Suggest a figure only where it replaces explanation: usually the central idea or mechanism, the design, and one plot of an expected signal. Draw it if a calculation here already has the numbers; otherwise mark it `[TO CONFIRM: figure, <what it shows>]`, at most one or two, since every stub makes the text look unfinished. A plot of expected results says "expected" or "model" in its caption.

## Prose passes

Use the installed skills below, each for its own job. Several rewriters over one text blur the meaning, so only one of them rewrites a given passage for style. Skip a missing one and use the rules above.

| When | Skill | Job here |
|---|---|---|
| While drafting, if the user has preliminary results to argue from | `science-research-writing` | Evidence ledger and claim-strength rules; planning the abstract, introduction and methods. It is made for empirical papers: ignore its Results and Discussion steps. With no data yet, `claims.md` already does this job |
| Chinese text to English, or rough English | `sci-ssci-polishing` | Translate or polish section by section without changing the science |
| Once, on the full draft | `academic-humanizer` | Remove template phrasing, in Chinese or English. This is the one style rewrite |
| After it, English only | `avoid-ai-writing:avoid-ai-writing` | `detect` mode only: a list of leftovers to fix by hand. Long to load, so worth it from about 3,000 words |
| Lay summary or public abstract | `humanizer:humanizer` | Plain-language rewrite of those parts, not of the technical sections |

Before each pass copy `draft.md` to `draft.before.md`. Tell the skill to keep every `[@key]`, `{C1}`, `[TO CONFIRM ...]`, number, unit and hedge as it is. Then:

```bash
python3 <skill>/scripts/proposal.py compare draft.before.md draft.md
```

Restore whatever it reports. It cannot see a changed meaning, so also read the edited sentences that carry claims. These passes are for clarity. They are not a way around a funder's rule on AI text, and they do not replace a declaration of AI use.

## Chinese text

- Write in Chinese from the start; do not translate an English draft. Use 规范学术语体, with short sentences that name the actor.
- Avoid "近年来，随着……的快速发展", "具有重要的理论意义和现实意义", "填补了国内外空白", "首次". Say what is unknown and who tried.
- Expected results: "预期"、"拟"、"有望"，not "将证明".
- Render with `--style numeric --lang zh`. Length counts characters.
- Chinese journal articles: always `add-manual`, never `add`, which would print the record's English title and pinyin names. Name the page that was opened (CNKI, Wanfang, the journal site), with `--type journal-article`, and `--doi` if one is printed there. If doi.org does not know that DOI, leave it out and say so in `--checked`.
