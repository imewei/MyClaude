# Memcached

Tested with memcached 1.6 and pymemcache 4.0.

## Memcached or Redis

Choose Memcached for a plain look-aside cache of opaque blobs where one multithreaded process per node
should use all cores and losing any node is acceptable. Choose Redis for anything else: data
structures, persistence, replication and failover, pub/sub or streams, scripted atomic updates.

Memcached has **no persistence and no replication**. A restart or a lost node is an empty cache, and
the database takes the whole miss load. Size the database for that, or warm before shifting traffic.

## Defaults that hurt

| Default | Consequence | Fix |
|---------|-------------|-----|
| `-m 64` | 64 MB cache, then LRU eviction | Set `-m` |
| Item limit 1 MB | Larger values are refused, and a refused `set` also drops the old value | Split or compress; `-I 4m` costs memory efficiency |
| Expiry over 2592000 s | Read as a Unix timestamp, so `expire=2_600_000` expires at once | Cap TTLs at 30 days |
| No authentication | Anyone who reaches port 11211 can read and write | Private network only; TLS and auth are opt-in |
| pymemcache `default_noreply=True` | `set` and `add` report success without reading the reply | Pass `default_noreply=False` |

The `noreply` default is the worst one: `add` returns `True` even when the key exists, so a lock built
on it locks nothing. Keys are at most 250 bytes with no spaces or control characters.

## Client with consistent hashing, stampede protection and cas

Sharding is done by the client; nodes do not know each other. `HashClient` uses rendezvous hashing, so
adding a fourth node moves about a quarter of the keys (modulo hashing would move three quarters).
Every application instance needs the same node list and the same hashing, across languages too.

Without server-side scripts, stampede protection is `add` (store only if absent) as the lock, plus a
logical expiry inside the value so losers can serve the stale copy instead of waiting.

```python
# mc_cache.py
import json
import os
import time

from pymemcache.client.hash import HashClient

NODES = os.environ.get("MEMCACHED_NODES", "localhost:11211").split(",")

mc = HashClient(
    NODES,
    use_pooling=True,          # a bare Client is not thread-safe
    default_noreply=False,
    connect_timeout=0.2,
    timeout=0.2,
    retry_attempts=2,
    dead_timeout=30,
    ignore_exc=True,           # a dead node reads as a miss instead of failing the request
)


def get_or_compute(key: str, load, ttl: int = 60, stale: int = 300):
    orphaned = 0
    for _ in range(100):
        raw = mc.get(key)
        entry = json.loads(raw) if raw else None
        if entry and time.time() < entry["fresh_until"]:
            return entry["value"]
        # the lock expires by itself, so a crashed holder cannot block the key for long
        # shortcut: the delete below has no owner check, so keep load() well under the 10 s lock
        if mc.add(f"lock:{key}", b"1", expire=10):
            try:
                value = load()
                body = {"value": value, "fresh_until": time.time() + ttl}
                mc.set(key, json.dumps(body), expire=ttl + stale)
                return value
            finally:
                mc.delete(f"lock:{key}")
        if entry:
            return entry["value"]  # someone else is refreshing: serve stale
        orphaned = orphaned + 1 if mc.get(f"lock:{key}") is None else 0
        if orphaned > 1:
            break                  # no value and no lock twice running: cache unreachable
        time.sleep(0.05)           # cold key: wait for the winner
    return load()                  # bounded wait, then fall through to the source


def append_tag(key: str, tag: str, attempts: int = 100) -> list[str]:
    """Read-modify-write without lost updates: cas stores only if nobody wrote since gets."""
    for _ in range(attempts):
        raw, token = mc.gets(key)
        if raw is None:
            if mc.add(key, json.dumps([tag])):
                return [tag]
            continue
        tags = json.loads(raw) + [tag]
        if mc.cas(key, json.dumps(tags), token):
            return tags
    raise RuntimeError(f"cas contention on {key}")
```

With `ignore_exc` a dead node makes `add` look like a lost race, hence the `orphaned` check: without
it every request waits out the whole loop while the cache is down. It also hides failed writes, so count cache errors and hit rate (`stats`: `get_hits`,
`get_misses`, `evictions`). When a node drops out its keys move to the others; when it returns without
restarting, it can serve values written before the outage. TTLs bound that.

The meta protocol (memcached 1.6) can do the winner election in one round trip:
`mg key v t N30 R10` returns the flag `W` to exactly one client on a miss or when under 10 s of TTL
remain, and `Z` to the rest. Use it if your client library supports meta commands.
