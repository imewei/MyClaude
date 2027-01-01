---
name: message-queue-patterns
disable-model-invocation: true
description: Implement message queue architectures with Kafka, RabbitMQ, and SQS including event-driven design, message ordering, dead letter queues, consumer groups, and exactly-once processing. Use when designing async communication, event sourcing, or pub/sub systems.
---

# Message Queue Patterns

## Expert Agent

For event-driven architecture, message queue design, and async communication patterns, delegate to:

- **`software-architect`**: Designs event-driven systems with service boundaries and integration patterns.
  - *Location*: `../../agents/software-architect.md`


## Queue vs Topic Comparison

| Feature | Queue (Point-to-Point) | Topic (Pub/Sub) |
|---------|----------------------|-----------------|
| Consumers | Single consumer per message | Multiple subscribers |
| Use case | Task distribution | Event broadcasting |
| Ordering | Per-queue FIFO possible | Per-partition (Kafka) |
| Example | SQS, RabbitMQ queue | Kafka topic, SNS, RabbitMQ exchange |


## Technology Selection

| Requirement | Kafka | RabbitMQ | SQS |
|-------------|-------|----------|-----|
| Throughput | Millions/sec | Thousands/sec | Nearly unlimited (standard); FIFO is limited |
| Ordering | Per-partition | Per-queue | FIFO queues |
| Replay | Yes (retention) | Streams only | No |
| Managed option | MSK, Confluent | CloudAMQP | Native AWS |
| Complexity | High | Medium | Low |

- [rabbitmq.md](references/rabbitmq.md): read when using RabbitMQ (quorum queues, confirms, dead-lettering,
  redelivery limits).
- [exactly-once.md](references/exactly-once.md): read when duplicates or lost events matter: Kafka
  transactions, the transactional outbox.
- [event-sourcing.md](references/event-sourcing.md): read when events are to be the source of truth.


## Kafka Patterns

### Producer

```python
import logging

from confluent_kafka import Producer

config = {
    "bootstrap.servers": "localhost:9092",
    "acks": "all",
    "retries": 3,
    "enable.idempotence": True,
}

producer = Producer(config)

def publish_event(topic: str, key: str, value: bytes) -> None:
    failures, delivered = [], []

    def on_delivery(err, msg):
        delivery_report(err, msg)
        (failures if err else delivered).append(err or msg)

    producer.produce(topic, key=key.encode(), value=value, callback=on_delivery)
    producer.flush(10)  # its return counts the whole producer queue, so judge this record by its own callback
    if failures or not delivered:
        # a flush timeout is an unknown outcome (the message may still be delivered): callers must retry idempotently
        raise RuntimeError(f"Kafka delivery not confirmed: {failures or 'timeout'}")

def delivery_report(err, msg):
    if err:
        logging.error("Delivery failed: %s", err)
    else:
        logging.info("Delivered to %s [%d]", msg.topic(), msg.partition())
```

### Consumer Group

```python
import logging

from confluent_kafka import Consumer

config = {
    "bootstrap.servers": "localhost:9092",
    "group.id": "order-processing",
    "auto.offset.reset": "earliest",
    "enable.auto.commit": False,
}

consumer = Consumer(config)
consumer.subscribe(["orders"])

try:
    while True:
        msg = consumer.poll(timeout=1.0)
        if msg is None:
            continue
        if msg.error():
            logging.error("Consumer error: %s", msg.error())
            continue
        process_message(msg.value())
        consumer.commit(message=msg)
finally:
    consumer.close()
```


## Dead Letter Queue (DLQ)

### Pattern

```text
Main Queue --> Consumer --> Success
                |
                v (after N retries)
             DLQ --> Alert + Manual Review
```

### SQS DLQ Configuration

```json
{
  "RedrivePolicy": "{\"deadLetterTargetArn\":\"arn:aws:sqs:us-east-1:123456789012:orders-dlq\",\"maxReceiveCount\":\"3\"}"
}
```

### DLQ Handling Rules

- [ ] Set max retry count (typically 3-5)
- [ ] Log message ID, topic/partition/offset, and error on DLQ entry (keep the full payload in the DLQ itself; redact sensitive fields in logs)
- [ ] Alert on DLQ depth exceeding threshold
- [ ] Build tooling to inspect and replay DLQ messages
- [ ] Never silently discard failed messages


## Idempotency

### Idempotent Consumer Pattern

```python
import logging

from sqlalchemy.exc import IntegrityError

def process_message(msg: dict, db_session) -> None:
    idempotency_key = msg["idempotency_key"]  # set by the producer; a content hash would drop two genuine, identical messages

    # ProcessedMessage.key needs a UNIQUE constraint: the insert is the atomic claim,
    # so concurrent deliveries cannot both pass it.
    try:
        db_session.add(ProcessedMessage(key=idempotency_key))
        db_session.flush()
    except IntegrityError:  # duplicate key. If the marker has other constraints, inspect e.orig and re-raise anything else
        db_session.rollback()
        logging.info("Duplicate message, skipping: %s", idempotency_key)
        return

    try:
        # Must write through db_session so the effect and the marker commit together;
        # effects outside the database must be idempotent themselves.
        execute_business_logic(msg, db_session)
        db_session.commit()
    except Exception:
        db_session.rollback()
        raise
```


## Event Schema Design

### Schema Evolution Rules

- Add fields with defaults (backward-compatible)
- Never remove or rename required fields
- Use a schema registry (Confluent, AWS Glue) for validation
- Version schemas explicitly in the event type


## Backpressure Strategies

| Strategy | When to Use |
|----------|------------|
| Rate limiting | Protect downstream services |
| Buffering | Absorb temporary spikes |
| Dropping | Non-critical telemetry data |
| Scaling consumers | Sustained high load |
| Circuit breaker | Downstream failures |


## Design Checklist

- [ ] Queue vs topic chosen based on consumer pattern
- [ ] Idempotency enforced at consumer level
- [ ] DLQ configured with alerting
- [ ] Message schema versioned and validated
- [ ] Consumer groups sized for throughput needs
- [ ] Monitoring on queue depth, consumer lag, error rate
- [ ] Backpressure strategy defined for overload scenarios
- [ ] Ordering guarantees match business requirements
