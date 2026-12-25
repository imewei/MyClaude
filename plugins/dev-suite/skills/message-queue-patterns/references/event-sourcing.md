# Event sourcing

Store the facts (`Deposited`, `Withdrawn`) as the source of truth and derive current state by replaying
them. It is a persistence choice for one aggregate, not a messaging style: publishing events to a
broker while keeping state in tables is not event sourcing.

**Use it** where the history itself is the requirement (ledgers, audit, "what did we know on date X"),
or new read models must be rebuilt from the past. **Do not** for CRUD, for domains needing uniqueness
or other rules across many aggregates, for personal data that must be erasable (an immutable log then
needs crypto-shredding), or to get pub/sub: a transactional outbox does that
(see [exactly-once.md](exactly-once.md)). Apply it to the one aggregate that needs it, not the system.

## Store: append with expected version, replay, snapshots, upcasting

PostgreSQL is enough. Tested with PostgreSQL 18 and psycopg 3.3.

```python
# eventstore.py
import json

SCHEMA = """
CREATE TABLE IF NOT EXISTS streams (stream_id text PRIMARY KEY, version bigint NOT NULL);
CREATE TABLE IF NOT EXISTS events (
  stream_id text NOT NULL REFERENCES streams, version bigint NOT NULL,
  type text NOT NULL, schema_version int NOT NULL, data jsonb NOT NULL,
  recorded_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (stream_id, version));
CREATE TABLE IF NOT EXISTS snapshots (
  stream_id text PRIMARY KEY, version bigint NOT NULL, state_version int NOT NULL, state jsonb NOT NULL);
"""
SCHEMA_VERSIONS = {"Deposited": 2}  # current version per event type, default 1
UPCASTERS = {("Deposited", 1): lambda d: {**d, "currency": "USD"}}  # v1 had no currency
STATE_VERSION = 1  # bump when apply() or the state shape changes: old snapshots are then ignored


class Conflict(Exception):
    pass


def append(db, stream_id: str, expected_version: int, events: list[tuple[str, dict]]) -> int:
    """db: psycopg connection in autocommit mode. expected_version 0 means a new stream."""
    new_version = expected_version + len(events)
    with db.transaction():
        db.execute("INSERT INTO streams VALUES (%s, 0) ON CONFLICT DO NOTHING", (stream_id,))
        # the row lock serialises writers; a stale or invented version matches no row
        if not db.execute("UPDATE streams SET version = %s WHERE stream_id = %s AND version = %s",
                          (new_version, stream_id, expected_version)).rowcount:
            raise Conflict(f"{stream_id} is not at version {expected_version}")
        for version, (kind, data) in enumerate(events, expected_version + 1):
            db.execute("INSERT INTO events (stream_id, version, type, schema_version, data) "
                       "VALUES (%s, %s, %s, %s, %s)",
                       (stream_id, version, kind, SCHEMA_VERSIONS.get(kind, 1), json.dumps(data)))
    return new_version


def apply(state: dict, kind: str, data: dict) -> dict:
    """Pure: no clock, I/O or validation. History already happened."""
    if kind == "Opened":
        return {"balance": 0}
    sign = {"Deposited": 1, "Withdrawn": -1}[kind]  # unknown types must fail, not be skipped
    return {**state, "balance": state["balance"] + sign * data["cents"]}


def load(db, stream_id: str) -> tuple[dict, int]:
    snap = db.execute("SELECT state, version FROM snapshots WHERE stream_id = %s AND state_version = %s",
                      (stream_id, STATE_VERSION)).fetchone()
    state, version = snap or ({}, 0)
    rows = db.execute("SELECT version, type, schema_version, data FROM events "
                      "WHERE stream_id = %s AND version > %s ORDER BY version", (stream_id, version))
    for version, kind, schema, data in rows:
        while schema < SCHEMA_VERSIONS.get(kind, 1):  # upcast on read; stored events never change
            data, schema = UPCASTERS[kind, schema](data), schema + 1
        state = apply(state, kind, data)
    return state, version


def save_snapshot(db, stream_id: str) -> None:
    state, version = load(db, stream_id)
    db.execute("INSERT INTO snapshots VALUES (%s, %s, %s, %s) ON CONFLICT (stream_id) DO UPDATE SET "
               "version = excluded.version, state_version = excluded.state_version, state = excluded.state",
               (stream_id, version, STATE_VERSION, json.dumps(state)))


def withdraw(db, stream_id: str, cents: int, attempts: int = 50) -> bool:
    for _ in range(attempts):
        state, version = load(db, stream_id)  # decide on a known version
        if state["balance"] < cents:
            return False
        try:
            append(db, stream_id, version, [("Withdrawn", {"cents": cents})])
            return True
        except Conflict:
            continue  # someone else wrote: reload and decide again
    raise Conflict(f"gave up on {stream_id}")
```

```python
# test_eventstore.py
import os
from concurrent.futures import ThreadPoolExecutor

import psycopg

import eventstore as es

DSN = os.environ.get("DATABASE_URL", "postgresql://localhost/app")
db = psycopg.connect(DSN, autocommit=True)
db.execute("DROP TABLE IF EXISTS snapshots, events, streams")  # test database only
db.execute(es.SCHEMA)

es.append(db, "acct-1", 0, [("Opened", {}), ("Deposited", {"cents": 100, "currency": "EUR"})])
for stale in (0, 1, 9):
    try:
        es.append(db, "acct-1", stale, [("Withdrawn", {"cents": 1})])
        raise AssertionError(f"accepted expected_version={stale}")
    except es.Conflict:
        pass


def worker(_):
    with psycopg.connect(DSN, autocommit=True) as own:
        return es.withdraw(own, "acct-1", 10)


with ThreadPoolExecutor(20) as pool:
    assert sum(pool.map(worker, range(20))) == 10  # never overdrawn
assert es.load(db, "acct-1") == ({"balance": 0}, 12)

# an event written before the schema change is upcast on read
db.execute("UPDATE streams SET version = 13 WHERE stream_id = 'acct-1'")
db.execute("""INSERT INTO events (stream_id, version, type, schema_version, data)
              VALUES ('acct-1', 13, 'Deposited', 1, '{"cents": 5}')""")
full = es.load(db, "acct-1")
es.save_snapshot(db, "acct-1")
es.append(db, "acct-1", 13, [("Deposited", {"cents": 2, "currency": "EUR"})])
assert full == ({"balance": 5}, 13) and es.load(db, "acct-1") == ({"balance": 7}, 14)
es.STATE_VERSION = 2  # outdated snapshot is ignored, replay still gives the same answer
assert es.load(db, "acct-1") == ({"balance": 7}, 14)
print("ok")
```

## Rules that hold up over years

- Events are immutable. Fix a wrong one with a compensating event.
- Additive changes need a default on read; a changed meaning is a new event type.
- Snapshot only when replay is measurably slow (hundreds of events per load). A snapshot is a cache.
- Read models are projections built from the log and lag behind it: store each projection's position
  in the same transaction as its rows, and expect to rebuild it. A global sequence number is assigned
  before commit, so a reader that just remembers the highest one seen can skip events; use one writer,
  logical decoding, or re-read a trailing window idempotently.
