# NetNewsWire MCP contract

What the server's tools return. The skill is built for the fork
[imewei/netnewswire-mcp](https://github.com/imewei/netnewswire-mcp) and was run live against it on
2026-12-25 (`fetch`, `screen` and `read`, 26 feeds, NetNewsWire 7.4.1). It still works with the upstream server
(`jellllly420/netnewswire-mcp` 0.1.4): the helper asks the server which arguments it takes and leaves
out the ones it lacks. Do not mark articles with upstream: it can mark the wrong ones.

## Tools

| Tool | Parameters | Used here |
|---|---|---|
| `list_feeds` | `account?` | setup |
| `get_articles` | `feedUrl?`, `folderName?`, `unreadOnly=false`, `starredOnly=false`, `publishedSince?`, `limit` 1-1000 (default 50; upstream 200) | once per approved feed, by exact `feedUrl` |
| `search_articles` | `query`, `limit` 1-100 (default 20), `feedUrls?` | ten literal phrases per run, in the approved feeds only |
| `read_article` | `articleId`, `feedUrl?` | the read budget, always with `feedUrl` |
| `mark_articles` | `articleIds` 1-200, `action`, `feedUrl?` | only by `mark-read`, always with `feedUrl` |
| `mark_all_read`, `get_current_article`, `subscribe` | | never |

There is no refresh and no paging. `publishedSince` is not used: it filters on the publication date, and a
paper can reach the feed days after that date. Article ids are unique only within a feed, which is why
`feedUrl` goes with every read and mark; it also makes a read about eight times faster. `folderName` covers only the feeds directly
in that folder, which is why retrieval is per feed.

## What comes back

All four tools return JSON as text. Nothing found is a plain sentence, not JSON:
`No articles found matching the criteria.`, `No articles found matching "<query>".`, and for
`read_article` the text `Article not found` marked as an error.

```json
[{"id": "…", "title": "…", "url": "…", "read": false, "starred": false,
  "datePublished": "…", "feed": "…", "feedUrl": "…", "dateArrived": "…", "summary": "…"}]
```

- A missing value is `""`. `summary` is left out when empty and never present in search results.
- `read_article` returns `id, title, url, feed, feedUrl, datePublished, read, starred, authors, summary,
  html, text` (upstream: no `id` or `feedUrl`). For RSS feeds the body is in `html`; `text` is usually empty.
- `datePublished` is AppleScript's date-as-string in the Mac's own locale, without a time zone.
  Every date of the live run parsed; 4 of the 26 feeds carried none at all. The helper parses the English layouts and leaves anything else
  unknown, keeping the raw string.
- The article `id` is NetNewsWire's own: sometimes a URL or a DOI, often neither.
- Results stop at `limit` with no sign that more exist. A feed that returns exactly the limit is
  reported `SATURATED`.
- Search is substring matching on title, body and summary. A phrase is literal: no Boolean operators,
  and `Mori Zwanzig` does not find `Mori–Zwanzig` (**unverified**: case sensitivity).

## How records break (upstream server only)

The fork separates fields with control characters, and the live run had no malformed record. The upstream
bridge joins fields with `|` and records with a line break, and escapes neither.

| In the feed | What arrives | Helper |
|---|---|---|
| `\|` in a title | later fields shift: `url` holds the rest of the title, the date lands in `feed` | `bad-url`: malformed, URL discarded, shifted text still used for topic matching, recovered by `read_article` |
| line break in a title | title cut, `url`, `feed` and date empty | malformed, recovered by `read_article`; read even when the text left matches no topic |
| `\|` or line break in a summary | summary cut | used as far as it goes |
| `\|` in a feed name (`list_feeds`) | `url` is not a URL | feed marked `MALFORMED`, cannot be approved |
| no publication date | `""` | publication date unknown; discovery date recorded separately |
| a value AppleScript cannot read as text | possibly the literal `missing value` (**unverified**) | treated as absent |
| one unreadable article in a feed | the whole `get_articles` call fails | feed `FAILED`, retried next run |

## Identity and text

- A DOI identifies the article only when it is in the record's `id` or `url` (a `nature.com/articles/` link
  holds it without the `10.1038/` prefix), or on the publisher's own
  labelled line (`DOI: …`, `Published online: …; doi:…`) near the start of the text. A DOI anywhere else
  is taken as a cited work or a dataset. The labelled forms are **unverified**: no recorded feed showed one.
- A record with no DOI, arXiv id, PII or URL is keyed by its title, feed and article id, so two cut
  records with the same words stay two.
- HTML is reduced to text with block elements on their own lines, `<sup>` as `^(…)` and `<sub>` as
  `_(…)`: `10^(3) Pa`, never `103 Pa`.

## Coverage status

| Status | Meaning |
|---|---|
| `OBSERVED` | records retrieved, nothing odd seen |
| `STALE_SUSPECTED` | the newest article is older than `stale_after_days`: a warning, not proof the feed is broken |
| `SATURATED` | the limit was reached; older unseen articles may exist |
| `MALFORMED` | at least one record arrived broken |
| `FAILED` | the call failed (a failed search prints `SEARCH_FAILED` with the phrase) |
| `UNKNOWN` | no record carried a readable date, or the feed returned nothing |

"No relevant articles in what was retrieved" is all a run can say. It cannot say that a publisher
released nothing, because the server cannot ask NetNewsWire to refresh.

## New versus seen

The helper keeps the article ids it has screened for each feed and treats everything else as new,
whatever its date, so an old paper that arrives late is still seen. Only a feed's first scan uses dates:
articles older than `initial_lookback_days` are skipped, and ones with an unknown date are kept.

## Fallback: the helper cannot start the server

`drj.py` starts the server itself with `nnw_command` and speaks MCP over stdio (confirmed on
macOS; the program that runs it needs the Automation permission). If that cannot work,
call the tools yourself for a few feeds and hand the results over as files:

- one file per feed for `fetch --from-dir <dir>`: `{"feed_url": "<approved url>", "records": [...]}`
  (or `{"query": "<phrase>", "records": [...]}` for a search);
- one file per article for `read --from-dir <dir>`: `{"id": "<article id>", "article": {...}}`.

Copy the tool's JSON unchanged. This costs context (about 100 tokens a record), so lower `feed_limit`
and scan tier A only.
