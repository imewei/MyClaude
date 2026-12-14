# Evidence policy

A paper note is only as good as what was actually read. Grade the evidence first, then write to that grade.

## Levels

| Level | `evidence_level` | What was retrieved | What may be written |
|---|---|---|---|
| E0 | `metadata` | title, journal, authors, identifier | a line in the digest's reading queue with a tentative reason it may matter. No paper note, no findings. |
| E1 | `abstract` | the abstract | findings the abstract states, marked as abstract-level |
| E2 | `partial` | named sections of the article | analysis of those sections, with the missing ones listed |
| E3 | `full` | the whole article, actually read | a full assessment |
| E4 | (note it in the text) | data, code or supporting information | remarks on method and reproducibility |

The helper grades what NetNewsWire returned and never gives more than E1: RSS does not carry full text.
Its grade is a ceiling, not a verdict. Look at the content file yourself:

- An ACS abstract is E1. Elsevier's "Publication date / Source / Author(s)" block is E0.
- Publisher boilerplate, a table-of-contents graphic caption or a "read more" stub is E0, however long.
- A link to a PDF is not E3. Only text you read counts.

If the helper says E1 and the content is boilerplate, treat it as E0 and put the paper in the reading
queue. Going the other way (E2 or E3) needs text you fetched from the publisher with the user's approval,
named in the plan entry as `external_evidence`.

## Relevance and evidence are separate

| | Limited evidence | Full text |
|---|---|---|
| **High relevance** | reading queue or abstract-level note; say more evidence is worth fetching | detailed note |
| **Low relevance** | dismiss | optional short note |

A highly relevant paper with no abstract belongs in the reading queue. Do not drop it and do not invent a
summary for it.

## Priority

The digest groups papers A, B and C. Priority is your judgement of how soon the user should read a
paper. It is not the helper's `score`, which only orders the read budget, and not a probability. Judge
on what the retrieved text shows, in this order: does it bear on a `core` topic (physical learning,
directed aging, material memory, adaptive materials); does it concern the materials and dynamics the
topics name; does it offer a method or theory the user could apply, above all one that links two of
these; how recent is it (least weight).

- **A, must read**: a core topic is the paper's own question or main result, not a passing mention; or,
  outside the core, the result would change how a material or dynamics question in the topics is studied
  or read. Expect few.
- **B, worth reading**: clearly useful otherwise, including an ordinary pairing of a material or dynamics
  question with a suitable method.
- **C, reading queue**: may matter, but only metadata was retrieved or it is not read yet.

Put the letter in the note's `priority` and one line on why in `relevance`. Evidence depth never raises
or lowers priority: it limits what you may write.

## Writing rules

- Keep three voices apart, each under its own heading: what the authors report, what you infer, and what
  you propose as a hypothesis or next experiment. A reader must be able to tell which is which.
- Give a number only with its conditions and units, and only if the retrieved text gives it.
- Write "not reported in the abstract" for a method, limitation or control you did not see. Never fill
  the gap with what such studies usually do.
- Do not infer a mechanism from a correlation the abstract reports, and do not call a result novel on the
  strength of one article.
- A date that could not be parsed stays unknown. Record the discovery date separately; never use it as
  the publication date.
- Leave `doi` and `url` empty when the record had none. Do not construct an identifier from a pattern.
- Paraphrase briefly and point to the source. Do not paste abstracts into the note: the retrieved text is
  kept in the vault's `.raw/research-journal/` capture, which the note's provenance section names.

- A cross-paper statement (support, contradiction, complementary method) needs two distinct works, each
  linked, and is labelled as your interpretation. A preprint and its journal version, or two revisions
  of one preprint, are one work. With fewer than two, write "none today".

## Claims

The helper adds a record to the vault's source ledger for each paper. The claim ledger is written back
with its content unchanged (the plan lists it as replaced because the engine wants both ledgers in an
ingest). No claim is registered, because an abstract-level reading has not checked one. Registering and
assessing claims is claude-obsidian's own ingest work, done on the full text.
