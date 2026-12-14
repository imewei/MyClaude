# claude-obsidian contract

What the engine requires of an ingest, as run against `AgriciDaniel/claude-obsidian` 3.1.0 (commit
`c4caf86`) on a scratch vault. `drj.py plan` builds this for you; read on when it is refused.

## One transaction per run

The engine has no `ingest` command. A bundle goes through `workflow inspect`, then `workflow apply` with
the approval hash that inspect returned. One bundle carries everything the run files:

| Write | Path | Rule |
|---|---|---|
| paper notes | `wiki/sources/<title>.md` | `type: source`; create only |
| raw captures | `.raw/research-journal/<date>/<identity>.md` | the retrieved text; `.raw/` is create-only |
| digest | `wiki/sessions/<date> Research Digest.md` | `type: session`; replaced on a second run the same day |
| catalog | `wiki/index.md` | a link with its `wiki/…` path to every new page |
| log | `wiki/log.md` | one `## [date] ingest \| …` entry above all older entries |
| hot cache | `wiki/hot.md` | at most 500 words and 8 KiB; only the `## Research journal` section is replaced |
| source ledger | `wiki/meta/ledgers/source-ledger.json` | one record per paper |
| claim ledger | `wiki/meta/ledgers/claim-ledger.json` | written back unchanged |

A day with a digest but no new paper is a `save` operation: an ingest must change a ledger.

Every write names the SHA-256 the target had when the bundle was built (or that it was absent). Each
file is read once, so the new content and the expected hash come from the same bytes. If the
vault moved in between, the engine exits 75 and writes nothing: build the plan again.

## Identity in the source ledger

The ledger key is the engine's own `stable_source_id(kind, locator, sha)`, imported from the installed
engine. The locator is `https://doi.org/<doi, lower case>` when there is a DOI, else the arXiv abstract
URL without a version, else the article's own https URL, else a `manual` record. The DOI is lower-cased
because the key is case-sensitive: an ASAP item and its Current Issue twin must land on one key.

A record another tool filed under a publisher URL counts too: the DOI or arXiv id inside each ledger
locator is matched.

The ledger is the record of what is filed. The helper's own state is checked against it at every
`screen`, so a run that died after the vault write and before the state write corrects itself.

## Readiness

`doctor` passes any folder that has `.obsidian/`, `wiki/` and `.raw/`. The helper asks for more: the vault
is adopted (`.claude-obsidian.json` exists, `legacy_layout` false) and both ledgers, the index, the log
and the hot cache exist and read. Failing that, every run command refuses before it retrieves anything.

## What the engine checks, and what it does not

- Checked: write scope (`wiki/` and `.raw/` only: a personal `Journal/` folder is refused), hashes, the
  catalog links, the log entry, the hot-cache limits, the ledger records.
- Not checked by the engine, so the helper checks it: the page `type`, the `status` vocabulary (`seed`,
  `active`, `developing`, `mature`, `evergreen`, `answered`, `provisional`, `contested`, `superseded`,
  `deprecated`, `archived`), the required properties (`title`, `type`, `status`, `created`, `updated`,
  `tags`), and the evidence level against what was retrieved. It also refuses template lines left
  unchanged and empty sections; the user's "Journal reflection" is exempt.
- `storage_valid` in the inspect report is always true; a storage problem shows as exit 2 or 75.

## Tested, and not

Run against the real engine by `scripts/drj_selftest.py` with `DRJ_TEST_ENGINE` set: a two-paper ingest with
captures and digest, a refused metadata-only note, a stale vault (exit 75), a second-day digest-only
save, a vault path with a space and `~`. Not tested: a vault with existing user notes and ledger records,
a non-default catalog or folder layout, iCloud sync conflicts, and `adopt` on a real vault.
