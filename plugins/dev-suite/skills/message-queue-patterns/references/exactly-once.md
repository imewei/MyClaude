# Exactly-once

Tested with Kafka 4.4, confluent-kafka 2.16.2 and PostgreSQL 18.

No broker can make an arbitrary side effect happen exactly once. What works is at-least-once delivery
plus an effect that is safe to repeat. Kafka transactions solve one narrower case.

| Mechanism | Guarantees | Does not cover |
|-----------|------------|----------------|
| Idempotent producer | The producer's own retries do not duplicate or reorder within a partition | Your code calling `produce` again, or a restarted producer resending |
| Transactions | Records on several partitions plus consumed offsets commit or abort together; a newer producer with the same `transactional.id` fences the old one | Database writes, emails, HTTP calls, another cluster |
| `read_committed` | Consumer skips aborted and still-open transactions | Redelivery when the consumer fails before committing its offsets |

Defaults differ by client, so set both explicitly. librdkafka (Python, Go, .NET):
`enable.idempotence=false`, `isolation.level=read_committed`. Java: idempotence on,
`read_uncommitted`, so a Java consumer sees aborted records unless told otherwise.

An open transaction holds back every `read_committed` consumer of its partitions until it ends or
`transaction.timeout.ms` (60 s) expires.

## Kafka to Kafka: transactions

```python
# pipeline.py
import os

from confluent_kafka import OFFSET_BEGINNING, Consumer, KafkaException, Producer

BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092")


def make_producer(transactional_id: str) -> Producer:
    # stable per instance, unique among live instances; implies idempotence and acks=all
    producer = Producer({"bootstrap.servers": BOOTSTRAP, "transactional.id": transactional_id})
    producer.init_transactions(30)
    return producer


def make_consumer(group: str, isolation: str = "read_committed") -> Consumer:
    return Consumer({"bootstrap.servers": BOOTSTRAP, "group.id": group, "isolation.level": isolation,
                     "enable.auto.commit": False, "auto.offset.reset": "earliest"})


def rewind(consumer: Consumer) -> None:
    for tp in consumer.committed(consumer.assignment(), timeout=30):
        if tp.offset < 0:
            tp.offset = OFFSET_BEGINNING
        consumer.seek(tp)


def process_batch(consumer: Consumer, producer: Producer, out_topic: str, transform) -> int:
    messages = consumer.consume(100, timeout=1.0)
    if not messages:
        return 0
    producer.begin_transaction()
    try:
        for m in messages:
            if m.error():
                raise KafkaException(m.error())
            producer.produce(out_topic, key=m.key(), value=transform(m.value()))
        # offsets go through the producer, never consumer.commit()
        producer.send_offsets_to_transaction(
            consumer.position(consumer.assignment()), consumer.consumer_group_metadata())
        producer.commit_transaction(30)
    except Exception:
        producer.abort_transaction(30)  # raises if the producer was fenced: let the process die
        rewind(consumer)  # otherwise the next poll continues past the aborted batch
        raise
    return len(messages)
```

## Anything else: transactional outbox plus idempotent consumer

Writing to the database and then publishing loses the event if the process dies between the two;
publishing first announces things that never committed. Put the event in an `outbox` table in the same
database transaction, and let a relay publish it. The relay can send twice, so the consumer records
each event id in the same transaction as its effect (SKILL.md, Idempotency).

```python
# outbox.py
import json
import uuid

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (id uuid PRIMARY KEY, total_cents bigint NOT NULL);
CREATE TABLE IF NOT EXISTS outbox (
  seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  event_id uuid NOT NULL UNIQUE, topic text NOT NULL, key text NOT NULL,
  payload jsonb NOT NULL, published_at timestamptz);
CREATE INDEX IF NOT EXISTS outbox_pending ON outbox (seq) WHERE published_at IS NULL;
CREATE TABLE IF NOT EXISTS processed (consumer text, event_id uuid, PRIMARY KEY (consumer, event_id));
CREATE TABLE IF NOT EXISTS revenue (id int PRIMARY KEY CHECK (id = 1), total_cents bigint NOT NULL);
INSERT INTO revenue VALUES (1, 0) ON CONFLICT DO NOTHING;
"""


def place_order(db, topic: str, total_cents: int) -> None:
    order_id = uuid.uuid4()
    with db.transaction():  # db: psycopg connection in autocommit mode
        db.execute("INSERT INTO orders VALUES (%s, %s)", (order_id, total_cents))
        db.execute("INSERT INTO outbox (event_id, topic, key, payload) VALUES (%s, %s, %s, %s)",
                   (uuid.uuid4(), topic, str(order_id), json.dumps({"total_cents": total_cents})))


def relay_once(db, producer, limit: int = 100) -> int:
    """Run one relay per outbox: several would publish out of order."""
    failed: list = []
    with db.transaction():
        rows = db.execute("SELECT seq, event_id, topic, key, payload::text FROM outbox "
                          "WHERE published_at IS NULL ORDER BY seq LIMIT %s FOR UPDATE",
                          (limit,)).fetchall()
        for _, event_id, topic, key, payload in rows:
            producer.produce(topic, key=key, value=payload, headers={"event-id": str(event_id)},
                             on_delivery=lambda err, _: err and failed.append(err))
        if producer.flush(30) or failed:
            raise RuntimeError(f"not delivered, will resend: {failed[:3]}")
        db.execute("UPDATE outbox SET published_at = now() WHERE seq = ANY(%s)",
                   ([r[0] for r in rows],))
    return len(rows)


def apply_event(db, consumer_name: str, message) -> bool:
    event_id = dict(message.headers())["event-id"].decode()
    with db.transaction():
        claimed = db.execute("INSERT INTO processed VALUES (%s, %s) ON CONFLICT DO NOTHING",
                             (consumer_name, event_id)).rowcount
        if claimed:
            db.execute("UPDATE revenue SET total_cents = total_cents + %s",
                       (json.loads(message.value())["total_cents"],))
    return bool(claimed)  # commit the Kafka offset after this returns, duplicate or not
```

- Poll by `published_at IS NULL`, not "`seq` greater than the last one seen": sequence numbers are
  assigned at insert, so a slow transaction commits a lower number later and would be skipped.
- Change data capture (Debezium's outbox router) replaces the polling relay and reads the log in
  commit order.
- Delete old `outbox` and `processed` rows, keeping `processed` longer than any possible replay.

## Verify it

Test the failures, not the happy path: raise in the middle of a batch and check the output topic has
each result once; read it with `read_uncommitted` to see the aborted records; kill the relay after
`flush` and before the `UPDATE`, rerun it, and check the effect was applied once.
