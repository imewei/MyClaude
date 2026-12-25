# RabbitMQ

Tested with RabbitMQ 4.4.2 and pika 1.5.2. Pick it for task queues and routing where a message is
done once handled; pick Kafka when consumers need to replay history.

Publishers send to an exchange, never to a queue: `direct` matches the routing key exactly, `topic`
matches patterns (`order.*`, `order.#`), `fanout` copies to every bound queue. An unmatched message is
dropped silently unless it is published `mandatory`.

Use quorum queues (replicated, durable) for anything that matters; mirrored classic queues were
removed in 4.0.

```bash
# local only: the default guest account and no TLS
docker run -d --name rabbit -p 127.0.0.1:5672:5672 rabbitmq:4-management-alpine
```

```python
# rabbit.py
import os
import threading

import pika

URL = os.environ.get("AMQP_URL", "amqp://localhost/")  # production: amqps:// with its own user


def declare(ch) -> None:
    ch.exchange_declare("orders", "topic", durable=True)
    ch.exchange_declare("orders.dlx", "fanout", durable=True)
    ch.queue_declare("orders.dead", durable=True, arguments={"x-queue-type": "quorum"})
    ch.queue_bind("orders.dead", "orders.dlx")
    ch.queue_declare("orders.work", durable=True, arguments={
        "x-queue-type": "quorum",
        "x-delivery-limit": 3,                # default 20
        "x-dead-letter-exchange": "orders.dlx",
        "x-dead-letter-strategy": "at-least-once",   # default at-most-once can lose it
        "x-overflow": "reject-publish",              # required by at-least-once
        "x-delayed-retry-type": "failed",     # RabbitMQ 4.3+: back off between failed attempts
        "x-delayed-retry-min": 200,
    })
    ch.queue_bind("orders.work", "orders", routing_key="order.*")


class Publisher:
    """Publish and wait for the broker's confirm, one message in flight at a time."""

    def __init__(self, conn: pika.Connection):
        self.ch = conn.channel()
        self._lock, self._done = threading.Lock(), threading.Event()
        self.ch.add_on_return_callback(self._on_return)
        self.ch.confirm_delivery(self._on_confirm)

    def _on_return(self, *_) -> None:  # arrives before the confirm, on the same thread
        self._returned = True

    def _on_confirm(self, frame) -> None:
        self._acked = isinstance(frame.method, pika.spec.Basic.Ack)
        self._done.set()

    def publish(self, key: str, body: bytes, timeout: float = 10) -> None:
        with self._lock:
            self._done.clear()
            self._returned = self._acked = False
            self.ch.basic_publish(
                "orders", key, body,
                pika.BasicProperties(delivery_mode=pika.DeliveryMode.Persistent),
                mandatory=True,  # an unroutable message comes back instead of vanishing
            )
            if not self._done.wait(timeout):
                # outcome unknown: discard this Publisher, then republish (consumers deduplicate)
                raise TimeoutError("no publisher confirm")
            if self._returned:
                raise LookupError(f"no queue bound for {key}")
            if not self._acked:
                raise RuntimeError("broker refused the message")


class Permanent(Exception):
    """Retrying cannot help (bad payload, unknown type)."""


def consume(conn: pika.Connection, handle) -> None:
    """Start consuming; handlers run one at a time on the channel's worker thread."""
    ch = conn.channel()
    ch.basic_qos(prefetch_count=20)  # unlimited by default: one consumer can take the whole backlog

    def on_message(ch, method, props, body):
        try:
            handle(body, props)
        except Permanent:
            ch.basic_reject(method.delivery_tag, requeue=False)  # straight to the dead-letter queue
        except Exception:
            # basic_reject counts toward x-delivery-limit; basic_nack(requeue=True) does not
            ch.basic_reject(method.delivery_tag, requeue=True)
        else:
            ch.basic_ack(method.delivery_tag)  # only after the work is committed

    ch.basic_consume("orders.work", on_message)
```

```python
# test_rabbit.py
import time

import pika

import rabbit

conn = pika.Connection(pika.URLParameters(rabbit.URL))
ch = conn.channel()
rabbit.declare(ch)
for queue in ("orders.work", "orders.dead"):
    ch.queue_purge(queue)  # test broker only
publisher = rabbit.Publisher(conn)

try:
    publisher.publish("invoice.created", b"nobody is bound to this")
    raise AssertionError("unroutable publish was accepted")
except LookupError:
    pass

for body in (b"ok", b"poison", b"flaky"):
    publisher.publish("order.created", body)
seen = []


def handle(body, props):
    seen.append(body)
    if body == b"poison":
        raise rabbit.Permanent
    if body == b"flaky":
        raise TimeoutError


rabbit.consume(conn, handle)
time.sleep(5)
assert seen.count(b"ok") == 1 and seen.count(b"poison") == 1
assert seen.count(b"flaky") == 4, seen  # first delivery plus x-delivery-limit=3 redeliveries
dead = [ch.basic_get("orders.dead", auto_ack=True) for _ in range(2)]
print({body: props.headers["x-death"][0]["reason"] for _, props, body in dead})
conn.close()
```

The test prints `poison` dead-lettered as `rejected` and `flaky` as `delivery_limit`.

## Failure modes

- **Endless redelivery after upgrading to 4.3+.** `basic_nack(requeue=True)` and returns no longer
  count toward the delivery limit. Use `basic_reject` for failures. Watch `x-acquired-count`.
- **Old pika code.** `BlockingConnection` is deprecated since pika 1.5 (removal in 2.0). It sends
  heartbeats only when it gets control, so long handlers get disconnected; `pika.Connection`, used
  above, runs I/O on its own thread.
- **Consumer stops after about 30 minutes on one message.** On quorum queues the delivery
  acknowledgement timeout cancels the consumer (or closes the channel with `PRECONDITION_FAILED` if
  the client cannot be notified) and requeues. Watch with `add_on_cancel_callback` and resubscribe.
- **`PRECONDITION_FAILED` on declare.** The queue exists with other arguments. Set limits and
  dead-lettering by policy so they can change without deleting the queue.
- **Memory or disk alarm** blocks publishers. A confirm that never arrives is an unknown outcome:
  republishing can duplicate, so consumers must be idempotent (see SKILL.md, Idempotency).
- **Backlog** shows in `rabbitmqctl list_queues name messages_ready messages_unacknowledged`; alert on
  the dead-letter queue depth too.
