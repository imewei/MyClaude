"""NetNewsWire MCP access and record normalisation for daily-research-journal (stdlib only).

The upstream server joins fields with "|" and records with newlines and escapes neither, so a
record can arrive shifted or cut. The imewei fork does not have that fault, but `nnw_command` may
point at either: nothing here trusts a record to be whole.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import select
import subprocess
import time
from datetime import datetime
from html.parser import HTMLParser
from typing import Any, Self
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

from drj_topics import fold

TRACKING = re.compile(
    r"^(utm_.*|fbclid|gclid|mc_cid|mc_eid|af|rss|dgcid)$", re.IGNORECASE
)
DOI = re.compile(r"\b10\.\d{4,9}/[^\s\"<>|?#&]+")
# ACS and RSC link to /article/doi/<DOI>/<article number>/<title>: only the first part is the DOI
LINK_TAIL = re.compile(
    r"(/article/doi/10\.\d{4,9}/[^\s?#]+?)/\d{4,}(?:/[^/\s?#]*)?/?(?=[?#]|$)"
)
# Nature's links carry no DOI, but the article code in them is the DOI's suffix
NATURE = re.compile(
    r"https?://(?:www\.)?nature\.com/articles/([sd]\d{5}-\d{3}-\d{4,}-[0-9a-z])(?![\w-])[^\s?#]*",
    re.IGNORECASE,
)
ARXIV = re.compile(
    r"arxiv\.org[:/](?:abs/|pdf/)?(\d{4}\.\d{4,5})(v\d+)?", re.IGNORECASE
)
PII = re.compile(r"/pii/([SB][0-9X]{16})", re.IGNORECASE)
# A DOI in running text may be a cited work or a dataset: only the publisher's own label counts.
OWN_DOI = re.compile(
    r"(?:^[ \t]*DOI|Published online:[^\n]{0,80}?\bdoi)[ \t]*:\s*(?:https?://(?:dx\.)?doi\.org/)?"
    r"(10\.\d{4,9}/[^\s\"<>|?#&]+)",
    re.IGNORECASE | re.MULTILINE,
)
BLOCK_TAGS = frozenset(
    "address article aside blockquote br caption dd div dl dt figcaption figure footer h1 h2 h3 h4 h5 h6 header hr li ol p pre section table tr ul".split()  # noqa: SIM905
)
DOI_HEADER = 400  # characters: a publisher's own DOI line opens the text, a data citation does not
HTMLISH = re.compile(r"</[a-z][a-z0-9]*>|<br\s*/?>", re.IGNORECASE)
SCRIPTS = {"sup": "^(", "sub": "_("}
DATE_FORMATS = (
    "%A, %B %d, %Y at %I:%M:%S %p",
    "%A, %B %d, %Y at %H:%M:%S",
    "%B %d, %Y at %I:%M:%S %p",
    "%B %d, %Y at %H:%M:%S",
    "%A, %d %B %Y at %H:%M:%S",
    "%d %B %Y at %H:%M:%S",
    "%B %d, %Y",
    "%d %B %Y",
    "%Y-%m-%d",
)
BIBLIO = re.compile(
    r"(Publication date|Source|Author\(s\)|Volume|DOI|Published online)\s*:[^\n]*?(?=\s{2,}|\n|$|Source:|Author\(s\):)",
    re.IGNORECASE,
)


class NnwError(RuntimeError):
    """The NetNewsWire MCP server failed or returned something unusable."""


class NnwClient:
    """Minimal MCP stdio client (newline-delimited JSON-RPC), one server process per run."""

    def __init__(self, command: list[str], timeout: float = 330.0) -> None:
        if not command:
            raise NnwError("nnw_command is not configured")
        self.timeout = timeout
        self._id = 0
        self._buf = b""
        try:
            self.proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except OSError as e:
            raise NnwError(
                f"cannot start the NetNewsWire MCP server {command}: {e}"
            ) from e
        try:
            self._request(
                "initialize",
                {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "daily-research-journal", "version": "0.2"},
                },
            )
            self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            self.tools: dict[str, dict[str, Any]] = {
                t["name"]: t.get("inputSchema", {}).get("properties", {})
                for t in self._request("tools/list", {}).get("tools", [])
            }
        except BaseException:
            self.__exit__()  # no `with` block is entered yet, so nothing else would reap it
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.proc.kill()
        self.proc.wait()

    def _send(self, message: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write(json.dumps(message).encode() + b"\n")
        except OSError as e:
            raise NnwError(f"the NetNewsWire MCP server closed its input: {e}") from e

    def _line(self, deadline: float) -> bytes:
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        while b"\n" not in self._buf:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                raise NnwError(
                    f"no answer from the NetNewsWire MCP server within {self.timeout:.0f} s"
                )
            chunk = os.read(fd, 65536)
            if not chunk:
                raise NnwError("the NetNewsWire MCP server exited")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return line

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._id += 1
        self._send(
            {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}
        )
        deadline = time.monotonic() + self.timeout
        while True:
            line = self._line(deadline).strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError as e:
                raise NnwError(
                    f"the NetNewsWire MCP server wrote a line that is not JSON: {line[:120]!r}"
                ) from e
            if message.get("id") != self._id:
                continue  # a notification or a request from the server
            if "error" in message:
                raise NnwError(f"{method} failed: {message['error']}")
            result = message.get("result")
            if not isinstance(result, dict):
                raise NnwError(f"{method} returned no result object")
            return result

    def accepts(self, tool: str, argument: str) -> bool:
        """Whether this server's tool takes the argument: upstream has fewer than the fork."""
        return argument in self.tools.get(tool, {})

    def max_limit(self) -> int:
        """The most records get_articles returns; asking for more is an error."""
        return int(
            self.tools.get("get_articles", {}).get("limit", {}).get("maximum", 200)
        )

    def call(self, tool: str, **arguments: Any) -> str:
        """Call one tool and return its text. Raises NnwError when the tool reports an error."""
        result = self._request("tools/call", {"name": tool, "arguments": arguments})
        text = "".join(
            c.get("text", "")
            for c in result.get("content", [])
            if isinstance(c, dict) and c.get("type") == "text"
        )
        if result.get("isError"):
            raise NnwError(f"{tool}: {text.strip()[:300]}")
        return text


def parse_records(text: str) -> list[dict[str, Any]]:
    """Records of get_articles or search_articles. Nothing found comes back as a sentence."""
    if text.lstrip().startswith("No articles found"):
        return []
    try:
        data = json.loads(text)
    except ValueError as e:
        raise NnwError(f"article list is not JSON: {text[:120]!r}") from e
    if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
        raise NnwError("article list is not a JSON array of objects")
    return data


def parse_feeds(text: str) -> list[dict[str, Any]]:
    """Flatten list_feeds. A feed whose URL is not a URL is a shifted record: marked malformed."""
    try:
        accounts = json.loads(text)
    except ValueError as e:
        raise NnwError(f"feed list is not JSON: {text[:120]!r}") from e
    feeds = []
    for account in accounts if isinstance(accounts, list) else []:
        groups = [("", account.get("feeds") or [])] + [
            (f.get("name", ""), f.get("feeds") or [])
            for f in account.get("folders") or []
        ]
        for folder, items in groups:
            for f in items:
                url = str(f.get("url", ""))
                feeds.append(
                    {
                        "account": account.get("name", ""),
                        "folder": folder,
                        "name": str(f.get("name", "")),
                        "url": url,
                        "malformed": not re.match(r"https?://\S+$", url)
                        or not f.get("name"),
                    }
                )
    return feeds


def parse_date(raw: str) -> str | None:
    """ISO date, or None when the string is absent or not in a format known here.

    AppleScript writes dates in the Mac's own locale; only English layouts are recognised.
    """
    s = re.sub(r"[  ]", " ", raw or "").strip()
    if not s or s == "missing value":
        return None
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def canonical_url(url: str) -> str:
    """The URL without its fragment and without recognised tracking parameters."""
    parts = urlsplit(url.strip())
    query = urlencode(
        [
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if not TRACKING.match(k)
        ]
    )
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), parts.path, query, "")
    )


def identify(article_id: str, url: str, text: str = "") -> dict[str, Any]:
    """Publication identity from what the record carries; never built from a guess."""
    out: dict[str, Any] = {
        "doi": None,
        "arxiv": None,
        "arxiv_version": None,
        "pii": None,
    }
    plain = html_text(text) if "<" in text else text
    own = OWN_DOI.search(plain)
    if own and own.start() >= DOI_HEADER:
        own = None
    links = [
        NATURE.sub(r"10.1038/\1", LINK_TAIL.sub(r"\1", unquote(s or "")))
        for s in (article_id, url)
    ]
    m = (
        DOI.search(links[0])
        or DOI.search(links[1])
        or (DOI.search(own.group(1)) if own else None)
    )
    if m:
        out["doi"] = re.sub(
            r"/(full|abstract|pdf|epdf)$", "", m.group(0).rstrip(".,;:)]}'")
        ).lower()
    for source in (article_id, url):
        m = ARXIV.search(source or "")
        if m:
            out["arxiv"], out["arxiv_version"] = m.group(1), m.group(2)
            break
    m = PII.search(url or "")
    if m:
        out["pii"] = m.group(1).upper()
    return out


def locator(key: str, url: str) -> tuple[str, str]:
    """(origin kind, locator) for the vault's source ledger."""
    kind, _, value = key.partition(":")
    if kind == "doi":
        return "url", f"https://doi.org/{value}"
    if kind == "arxiv":
        return "url", f"https://arxiv.org/abs/{value}"
    parts = urlsplit(canonical_url(url)) if url else None
    if (
        parts
        and parts.scheme == "https"
        and "@" not in parts.netloc
        and not parts.query
    ):
        return "url", canonical_url(url)
    return "manual", key  # the ledger accepts only plain https URLs as url sources


def normalize(raw: dict[str, Any], feed_url: str | None = None) -> dict[str, Any]:
    """One list record -> candidate fields plus the problems seen in it. The raw record is kept."""

    def field(name: str) -> str:
        v = raw.get(name)
        return "" if v is None or v == "missing value" else str(v).strip()

    title, url, feed = " ".join(field("title").split()), field("url"), field("feed")
    problems = []
    if not title:
        problems.append("missing-title")
    if url and not re.match(r"https?://\S+$", url):
        problems.append(
            "bad-url"
        )  # a "|" in the title shifts the rest of the title into url
    if not url:
        problems.append("missing-url")
    if not feed:
        problems.append("missing-feed")  # with missing-url: a line break cut the record
    if any(raw.get(k) == "missing value" for k in ("title", "url", "feed")):
        problems.append("literal-missing-value")
    good_url = url if "bad-url" not in problems else ""
    summary = field("summary")
    ids = identify(field("id"), good_url, summary)
    # Shifted fields still hold title words: keep them for matching so the article is not lost.
    match_title = (
        title
        if "bad-url" not in problems
        else f"{title} {url} {field('datePublished')} {feed}"
    )
    title_key = fold(re.sub(r"[^\w\s-]", " ", title))
    if ids["doi"]:
        key = f"doi:{ids['doi']}"
    elif ids["arxiv"]:
        key = f"arxiv:{ids['arxiv']}"
    elif ids["pii"]:
        key = f"pii:{ids['pii']}"
    elif good_url:
        key = f"url:{canonical_url(good_url)}"
    else:
        # The article id keeps two broken records with the same (often cut) title apart.
        seed = f"{title_key}\0{feed_url or feed}" + (
            f"\0{field('id')}" if field("id") else ""
        )
        key = "title:" + hashlib.sha256(seed.encode()).hexdigest()[:20]
    return {
        "key": key,
        "nnw_ids": [field("id")] if field("id") else [],
        "title": title,
        "match_title": match_title,
        "title_key": title_key,
        "url": good_url,
        "feed": feed,
        "feed_url": feed_url,
        "date_raw": field("datePublished"),
        "published": parse_date(field("datePublished")),
        "summary": summary,
        "problems": problems,
        "malformed": bool(
            {"bad-url", "missing-title", "literal-missing-value"} & set(problems)
        )
        or {"missing-url", "missing-feed"} <= set(problems),
        **ids,
    }


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._skip += tag in ("script", "style")
        self._mark(tag, SCRIPTS.get(tag))

    def handle_endtag(self, tag: str) -> None:
        self._skip -= tag in ("script", "style") and self._skip > 0
        self._mark(tag, ")" if tag in SCRIPTS else None)

    def _mark(self, tag: str, script: str | None) -> None:
        """Keep line breaks between blocks, cells apart, and 10<sup>3</sup> from reading as 103."""
        if self._skip:
            return
        if script:
            self.parts.append(script)
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_text(html: str) -> str:
    parser = _Text()
    parser.feed(html)
    parser.close()  # flushes a trailing text run
    lines = re.sub(r"[ \t\r\f\v\xa0]+", " ", "".join(parser.parts)).split("\n")
    return "\n".join(line.strip() for line in lines if line.strip())


def article_text(article: dict[str, Any]) -> str:
    """The longest body read_article returned: plain text, the HTML as text, or the summary."""
    summary = str(article.get("summary") or "")
    options = [
        str(article.get("text") or ""),
        html_text(str(article.get("html") or "")),
        html_text(summary) if HTMLISH.search(summary) else summary,
    ]
    return max(options, key=len).strip()


def evidence_level(text: str, title: str) -> str:
    """ "E1" when there is abstract-sized prose beyond title and bibliographic lines, else "E0".

    RSS content never establishes more than an abstract, so nothing higher is returned.
    """
    prose = BIBLIO.sub(" ", text).replace(title, " ")
    return "E1" if len(" ".join(prose.split())) >= 200 else "E0"
