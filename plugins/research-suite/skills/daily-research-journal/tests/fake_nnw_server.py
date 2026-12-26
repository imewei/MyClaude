#!/usr/bin/env python3
"""Stand-in for the NetNewsWire MCP server, for the self-check: answers from a fixture file.

Usage: fake_nnw_server.py FIXTURE.json   (re-read on every call, so a test can change it)
"""

import json
import sys
from pathlib import Path
from typing import Any


def answer(
    fixture: dict[str, Any], name: str, args: dict[str, Any]
) -> tuple[str, bool]:
    if name == "list_feeds":
        return json.dumps(fixture["feeds"], indent=2), False
    if name == "get_articles":
        url = args["feedUrl"]
        if url in fixture.get("errors", {}):
            return fixture["errors"][url], True
        records = list(fixture["articles"].get(url, []))
        for n in range(fixture.get("generate", {}).get(url, 0)):
            day = f"Sunday, December 13, 2026 at 8:{n % 60:02d}:00 AM"
            records.append(
                {
                    "id": f"big-{n}",
                    "title": f"Filler article {n}",
                    "url": f"https://example.org/big/{n}",
                    "read": True,
                    "starred": False,
                    "datePublished": day,
                    "feed": "Big Feed",
                }
            )
        records = records[: args.get("limit", 50)]
        return (
            (json.dumps(records, indent=2), False)
            if records
            else ("No articles found matching the criteria.", False)
        )
    if name == "search_articles":
        records = fixture.get("search", {}).get(args["query"], [])
        if "feedUrls" in args:
            records = [
                r
                for r in records
                if r.get("feedUrl", args["feedUrls"][0]) in args["feedUrls"]
            ]
        return (
            (json.dumps(records, indent=2), False)
            if records
            else (f'No articles found matching "{args["query"]}".', False)
        )
    if name == "read_article":
        read = fixture.get("read", {})
        article = read.get(f"{args.get('feedUrl')} {args['articleId']}") or read.get(
            args["articleId"]
        )
        return (
            (json.dumps(article, indent=2), False)
            if article
            else ("Article not found", True)
        )
    if name == "mark_articles":
        with open(sys.argv[1] + ".marked", "a", encoding="utf-8") as log:
            log.write(json.dumps(args) + "\n")
        bad = len(set(args["articleIds"]) & set(fixture.get("mark_fails", [])))
        text = f"Marked {len(args['articleIds']) - bad} article(s) as {args['action']}."
        return text + (f" {bad} could not be marked." if bad else ""), bool(bad)
    return f"Unknown tool: {name}", True


def tools(fixture: dict[str, Any]) -> list[dict[str, Any]]:
    """The arguments the helper asks about; `"upstream": true` leaves out what only the fork has."""
    fork = not fixture.get("upstream")
    scoped: dict[str, Any] = {"feedUrl": {}} if fork else {}
    schemas = {
        "get_articles": {"feedUrl": {}, "limit": {"maximum": 1000 if fork else 200}},
        "search_articles": {"query": {}, **({"feedUrls": {}} if fork else {})},
        "read_article": {"articleId": {}, **scoped},
        "mark_articles": {"articleIds": {}, "action": {}, **scoped},
    }
    return [{"name": k, "inputSchema": {"properties": v}} for k, v in schemas.items()]


def main() -> None:
    path = Path(sys.argv[1])
    for line in sys.stdin:
        message = json.loads(line)
        if "id" not in message:
            continue
        if message["method"] == "initialize":
            result: dict[str, Any] = {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake-netnewswire", "version": "0"},
            }
        elif message["method"] == "tools/list":
            result = {"tools": tools(json.loads(path.read_text(encoding="utf-8")))}
        else:
            text, is_error = answer(
                json.loads(path.read_text(encoding="utf-8")),
                message["params"]["name"],
                message["params"].get("arguments", {}),
            )
            result = {"content": [{"type": "text", "text": text}], "isError": is_error}
        sys.stdout.write(
            json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}) + "\n"
        )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
