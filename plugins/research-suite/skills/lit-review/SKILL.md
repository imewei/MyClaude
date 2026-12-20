---
name: lit-review
description: Structured literature review of a topic, covering search, claim extraction, synthesis and gap identification, with output as a summary, table or annotated bibliography. Use for "review the literature on X", "what does the literature say about X", "survey the field", "annotated bibliography on X", "scan the literature on physical learning in soft matter", "what is known about memory formation in polymer networks". For a novelty or prior-art check on the user's own idea use research-spark; to referee a manuscript use scientific-review.
argument-hint: "[--topic \"query\"] [--scope narrow|broad] [--output summary|table|annotated-bib]"
allowed-tools: ["Read", "Write", "WebSearch", "WebFetch"]
---

# /lit-review — Literature Review

> **SEE ALSO:** For a general literature search without structured claim extraction or PRISMA/GRADE synthesis, use
> `ecc:scientific-thinking-literature-review` or `ecc:deep-research` (if the ecc plugin is installed).
> Use this skill for research-suite's structured topic-scan pipeline (claim extraction, evidence synthesis, gap identification).

Run the steps below in this session; for a large search dispatch agent `research-expert` with the topic, scope and output type. Only for `--scope broad`, also read `${CLAUDE_PLUGIN_ROOT}/skills/evidence-synthesis/SKILL.md` (slash-only, so the Skill tool will not load it).

**Arguments:** $ARGUMENTS

## Usage

```bash
/lit-review --topic "physics-informed neural networks for fluid dynamics" --scope broad --output table
/lit-review --topic "Bayesian UDE parameter estimation" --scope narrow --output annotated-bib
/lit-review --topic "JAX-MD molecular dynamics" --scope narrow --output summary
```

## What This Does

1. Searches for papers matching `--topic`
2. Extracts key claims, methods, and results from top sources
3. Synthesizes evidence and identifies research gaps
4. Formats output as `--output` type

## Output Types

| `--output` | Format |
|---|---|
| `summary` | 3-5 paragraph narrative synthesis |
| `table` | Markdown table: paper, method, key result, limitation |
| `annotated-bib` | BibTeX entries with 2-sentence annotation each |

## Reference

PRISMA flow and GRADE grading apply to `--scope broad` reviews only; read
`${CLAUDE_PLUGIN_ROOT}/skills/evidence-synthesis/SKILL.md` for the procedure. Narrow reviews still run steps 1-4 (search, claim extraction, synthesis, gaps, formatted output) over fewer sources, without formal PRISMA/GRADE.

## Soft-matter and materials topics

For memory, aging, physical learning, vitrimers or associative networks, XPCS or in situ scattering:

- Search by term family, not one phrase. Read `${CLAUDE_PLUGIN_ROOT}/skills/landscape-scanner/references/soft-matter-vocabulary.md` first: it lists term families, words that mean something else in other fields, and adjacent-field vocabulary.
- For `--output table`, add columns for system, protocol (training dose, read-out), controls reported (untrained, age-matched, drift reference), replicate specimens (not scans), dose control for X-ray work, and experiment, simulation or theory. Report those three evidence types separately; do not pool them.
- Cite only papers found in this session, each with a locator (DOI, arXiv id or URL). Mark anything else `unverified` and never complete a reference from memory, including in BibTeX output.
