# Write-through and write-behind

Tested with Redis 7, PostgreSQL 18, redis-py 8 and psycopg 3.3.

| | Write-through | Write-behind |
|--|---------------|--------------|
| Request waits for | database and cache | cache only |
| Source of truth | database | cache plus its queue, until flushed |
| Can lose an acknowledged write | no | yes |
| Pick when | readers must see writes at once | write bursts exceed the database, and losing the last moments is tolerable |

Do not use write-behind for money, orders, permissions or anything a user is told is saved.

## Code

```python
# writes.py
import logging
import os

import psycopg
import redis

r = redis.Redis.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379/0"), decode_responses=True)
DSN = os.environ.get("DATABASE_URL", "postgresql://localhost/app")
STREAM, GROUP, TTL = "wb:profile", "flusher", 86_400

SCHEMA = """CREATE TABLE IF NOT EXISTS profiles
(id bigint PRIMARY KEY, name text NOT NULL, version bigint NOT NULL DEFAULT 1)"""
UPSERT = """INSERT INTO profiles (id, name) VALUES (%s, %s)
ON CONFLICT (id) DO UPDATE SET name = excluded.name, version = profiles.version + 1
RETURNING version"""

# --- write-through -----------------------------------------------------------
set_if_newer = r.register_script("""
if tonumber(redis.call('HGET', KEYS[1], 'version') or '0') < tonumber(ARGV[1]) then
  redis.call('HSET', KEYS[1], 'version', ARGV[1], 'name', ARGV[2])
  redis.call('EXPIRE', KEYS[1], ARGV[3])
end
""")


def write_through(db: psycopg.Connection, user_id: int, name: str) -> None:
    # db must be in autocommit mode, so that this block really commits on exit
    with db.transaction():  # database first: if it fails, the cache is untouched
        version = db.execute(UPSERT, (user_id, name)).fetchone()[0]
    key = f"profile:{user_id}"
    try:  # two writers can arrive here out of order; the version check keeps the newest
        set_if_newer(keys=[key], args=[version, name, TTL])
    except redis.RedisError:
        # committed: do not fail the request. The old entry lives until its TTL unless deleted.
        logging.exception("cache update failed for %s", key)
        try:
            r.delete(key)
        except redis.RedisError:
            logging.error("stale entry possible for %s for up to %ss", key, TTL)


# --- write-behind ------------------------------------------------------------
# one script: the cache and the queue change together or not at all
enqueue = r.register_script("""
redis.call('HSET', KEYS[1], 'name', ARGV[1])
redis.call('EXPIRE', KEYS[1], ARGV[3])
return redis.call('XADD', KEYS[2], '*', 'id', ARGV[2], 'name', ARGV[1])
""")


def write_behind(user_id: int, name: str) -> None:
    enqueue(keys=[f"profile:{user_id}", STREAM], args=[name, user_id, TTL])


def setup_group() -> None:
    try:
        r.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
    except redis.ResponseError as e:
        if "BUSYGROUP" not in str(e):
            raise


def flush_once(db: psycopg.Connection, consumer: str = "flusher-1", count: int = 500) -> int:
    """Run exactly one flusher per stream (order) under a stable consumer name (recovery)."""
    for start in ("0", ">"):  # first what was read but never acknowledged, then new entries
        reply = r.xreadgroup(GROUP, consumer, {STREAM: start}, count=count)
        entries = reply[0][1] if reply else []  # default reply shape; protocol=3 returns a dict
        if entries:
            break
    else:
        return 0
    with db.transaction():
        for _, f in entries:
            db.execute(UPSERT, (int(f["id"]), f["name"]))
    ids = [entry_id for entry_id, _ in entries]  # acknowledge only after the commit
    r.pipeline().xack(STREAM, GROUP, *ids).xdel(STREAM, *ids).execute()
    return len(entries)
```

## The data-loss window

Write-behind acknowledges before the database has the value. What survives depends on where the
pending write lives:

| Failure | Queue in process memory | Queue in a Redis stream (above) |
|---------|-------------------------|---------------------------------|
| App or flusher process dies | lost | kept, replayed on restart |
| Redis dies | lost | lost since the last persisted point: up to the last snapshot without AOF, about 1 s with `appendfsync everysec` |
| Redis evicts under memory pressure | not applicable | the stream or cached value can go: use `maxmemory-policy noeviction` |
| Failover to a replica | not applicable | replication is asynchronous, recent writes can be lost |

Replay after a crash between commit and acknowledge applies the batch again, so the database write
must be idempotent (here the same values converge; `version` just advances).

```python
# test_writes.py
import os
import subprocess
import sys

import psycopg

import writes as w

db = psycopg.connect(w.DSN, autocommit=True)
db.execute("DROP TABLE IF EXISTS profiles")
db.execute(w.SCHEMA)
w.r.flushdb()  # test database only
w.setup_group()


def in_db(uid):
    row = db.execute("SELECT name FROM profiles WHERE id = %s", (uid,)).fetchone()
    return row and row[0]


def die_in_child(code):
    proc = subprocess.run([sys.executable, "-c", "import os, psycopg, writes as w\n" + code])
    assert proc.returncode == 9, proc.returncode


# naive write-behind: cache set, then die before the database write
die_in_child("w.r.hset('profile:1', 'name', 'lost'); os._exit(9)")
assert w.r.hget("profile:1", "name") == "lost" and in_db(1) is None

# queued write: the process dies right after the request, the entry survives
die_in_child("w.write_behind(2, 'queued'); os._exit(9)")
assert in_db(2) is None and w.r.xlen(w.STREAM) == 1

# flusher dies after reading, before committing: the entry stays pending
die_in_child("w.r.xreadgroup(w.GROUP, 'flusher-1', {w.STREAM: '>'}); os._exit(9)")
assert in_db(2) is None
assert w.flush_once(db) == 1 and in_db(2) == "queued" and w.r.xlen(w.STREAM) == 0

# flusher dies after committing, before acknowledging: replay is harmless
w.write_behind(3, "twice")
die_in_child("w.r.xack = None\n"
             "w.r.pipeline = lambda *a, **k: os._exit(9)\n"
             "w.flush_once(psycopg.connect(w.DSN, autocommit=True))")
assert in_db(3) == "twice" and w.flush_once(db) == 1 and in_db(3) == "twice"

# write-through: a failed database write leaves the cache alone, an older version cannot win
w.write_through(db, 4, "first")
try:
    w.write_through(db, 4, None)
except psycopg.errors.NotNullViolation:
    pass
assert w.r.hget("profile:4", "name") == "first"
w.set_if_newer(keys=["profile:4"], args=[0, "older", 60])
assert w.r.hget("profile:4", "name") == "first"
print("ok")
```

A permanently failing row blocks its batch forever. Count attempts (`XPENDING` reports the delivery
count) and move the entry to a dead-letter stream. Alert on the age of the oldest stream entry: that
age is the data at risk, and it must stay well under the cache TTL, or a miss reloads the old row.
