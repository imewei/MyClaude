# CDN and HTTP caching

Put a CDN in front of anonymous, repeatable GETs. Personalised responses stay out of it. The origin's
response headers are the contract, so set them in one place and default to not caching.

## Cache-Control

| Directive | Meaning |
|-----------|---------|
| `max-age=N` | Fresh for N seconds in any cache, browsers included |
| `s-maxage=N` | Overrides `max-age` in shared caches only; also forbids serving stale there (RFC 9111) |
| `stale-while-revalidate=N` | Serve the expired copy for N more seconds while refetching |
| `private` | Browser may store it, shared caches may not |
| `no-store` | Nobody stores it |
| `no-cache` | Stored, but revalidated before every reuse (not "do not cache") |

Do not combine `s-maxage` with `stale-while-revalidate` and expect both: Cloudflare follows the RFC and
stops serving stale, while Varnish still does. For stale serving on any CDN send `max-age` plus
`stale-while-revalidate`, and set a different edge TTL in the CDN's own rules if needed.

## Origin policy and a local test

```python
# origin.py
import itertools
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NEVER = "private, no-store"
renders = itertools.count(1)


def cache_headers(path: str, authenticated: bool, sets_cookie: bool) -> dict[str, str]:
    if authenticated or sets_cookie:
        return {"Cache-Control": NEVER}
    if path.startswith("/assets/"):  # the file name carries a content hash
        return {"Cache-Control": "public, max-age=31536000, immutable"}
    if path == "/products":
        return {"Cache-Control": "public, max-age=2, stale-while-revalidate=30"}
    if path == "/catalog":  # edge only: purge it by tag when the data changes
        return {"Cache-Control": "public, max-age=0, s-maxage=300", "Cache-Tag": "catalog"}
    if path == "/greeting":  # the body depends on this header, so it joins the cache key
        return {"Cache-Control": "public, max-age=60", "Vary": "Accept-Language"}
    return {"Cache-Control": NEVER}  # anything not listed is not cached


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        sets_cookie = self.path == "/login"
        authenticated = "Authorization" in self.headers or "session=" in self.headers.get("Cookie", "")
        body = f"render {next(renders)} {self.headers.get('Accept-Language', '-')}\n".encode()
        self.send_response(200)
        for name, value in cache_headers(self.path, authenticated, sets_cookie).items():
            self.send_header(name, value)
        if sets_cookie:
            self.send_header("Set-Cookie", "session=example; HttpOnly; Secure; SameSite=Lax")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    ThreadingHTTPServer(("", 8000), Handler).serve_forever()
```

```vcl
# default.vcl
vcl 4.1;
backend default { .host = "origin"; .port = "8000"; }
```

```bash
# run.sh: origin.py and default.vcl in the current directory
docker network create cdn-test
docker run -d --name origin --network cdn-test -v "$PWD:/app:ro" python:3.13-alpine python /app/origin.py
docker run -d --name edge --network cdn-test -p 127.0.0.1:8080:80 \
  -v "$PWD/default.vcl:/etc/varnish/default.vcl:ro" varnish:8.0
```

```bash
# test.sh
B=${BASE:-http://127.0.0.1:8080}
get() { curl -fsS "$@"; }
check() { if [ "$1" "$2" "$3" ]; then echo "ok: $4"; else echo "FAIL: $4 ($1 $3)"; exit 1; fi; }

a=$(get $B/products); check "$(get $B/products)" = "$a" "second request is a hit"
sleep 3;            check "$(get $B/products)" = "$a" "expired copy served while revalidating"
sleep 1;            check "$(get $B/products)" != "$a" "refreshed in the background"
en=$(get -H 'Accept-Language: en' $B/greeting)
check "$(get -H 'Accept-Language: fr' $B/greeting)" != "$en" "Vary keeps languages apart"
check "$(get -H 'Accept-Language: en' $B/greeting)" = "$en" "each variant is cached"
check "$(get $B/login)" != "$(get $B/login)" "Set-Cookie response is not cached"
t='Authorization: Bearer example'
check "$(get -H "$t" $B/catalog)" != "$(get -H "$t" $B/catalog)" "authenticated request is not cached"
```

## What must never be cached at the edge

- Responses with `Set-Cookie`: a cached one hands one visitor's session to everyone.
- Responses that depend on who is asking (`Authorization`, session cookie): send `private, no-store`.

Do not rely on the CDN's defaults for either. They differ, and rules that override the TTL undo them:

| Cache | Behaviour |
|-------|-----------|
| Varnish (built-in VCL) | Does not cache `Set-Cookie` responses; passes requests with `Cookie` or `Authorization` |
| nginx `proxy_cache` | Skips `Set-Cookie` responses, but ignores the request's `Authorization`: a `public, max-age` reply to one user is served to all |
| Cloudflare | An explicit edge TTL ("cache everything" rules) strips `Set-Cookie` and caches the body |
| CloudFront | When cookies are forwarded and part of the cache key, it stores `Set-Cookie` with the object and replays it on hits |

## Cache keys and Vary

The key is normally method, host, path and query string. Every value added to it splits the cache.

- Strip tracking parameters and sort the rest, or `?utm_source=` defeats caching.
- Vary only on headers that change the body, and normalise them (a two-letter language, not the raw
  header). `Vary: Cookie` or `Vary: User-Agent` is close to not caching.
- Check the CDN honours `Vary`: Cloudflare only does when a Cache Rule enables it (added in 2026), and
  CloudFront takes the key from its cache policy. Put the header in the key there.
- Behind Varnish, one analytics cookie turns every request into a pass: strip unused cookies in VCL.

## Versioned URLs or purging

Prefer versioned URLs (`app.3f2a9c.js`) for assets: nothing to purge, browsers included, and rollback
is instant. Deploy new files before the HTML that names them, and keep the old ones for a while.

Purge for URLs that must stay stable (HTML, API responses). Tag responses, then purge by tag:

| CDN | Tag header | Purge |
|-----|------------|-------|
| Cloudflare | `Cache-Tag` | `POST /zones/{zone_id}/purge_cache` with `{"tags": ["catalog"]}` |
| Fastly | `Surrogate-Key` | purge-by-key API |
| CloudFront | name set in the distribution's cache tag config | `aws cloudfront create-invalidation --distribution-id <id> --paths "#catalog"` |

A purge does not reach browser caches, so anything you may need to purge gets `max-age=0` plus
`s-maxage` (or a CDN-only header). Purge after the database commit, and keep a finite TTL: a missed
purge then heals itself.
