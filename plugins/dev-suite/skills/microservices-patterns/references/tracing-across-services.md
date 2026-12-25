# Tracing across service boundaries

SDK setup, sampling, backends and queries belong to `distributed-tracing`. This covers only what breaks a trace between services: each hop must inject context on the way out and extract it on the way in.

## HTTP and gRPC

Instrument both sides (`FastAPIInstrumentor`, `HTTPXClientInstrumentor`, the gRPC instrumentors) and W3C `traceparent` travels on its own. For a transport with no instrumentation:

```python
from opentelemetry import trace
from opentelemetry.propagate import extract, inject
from opentelemetry.trace import SpanKind

tracer = trace.get_tracer(__name__)


def handle(method: str, route: str, headers: dict, forward):
    with tracer.start_as_current_span(f"{method} {route}", context=extract(headers), kind=SpanKind.SERVER):
        with tracer.start_as_current_span(method, kind=SpanKind.CLIENT):
            outgoing = {}
            inject(outgoing)  # inject inside the client span, so the next service is its child
            return forward(outgoing)
```

## Message brokers

Headers are the carrier. Auto-instrumentation propagates, but check where your handler's spans end up: with `opentelemetry-instrumentation-aiokafka` 0.67b2 the `receive` span is already closed when `getone()` returns, so spans created while processing start a new, unrelated trace. Extract from the message and open the processing span yourself.

- One message: make the producer context the parent.
- A batch: there is no single parent. Start one span and add a link per message.

```python
# boundary.py
# Broker for local testing: docker run -d --name kafka -p 127.0.0.1:9092:9092 apache/kafka:4.4.0
# uv run --no-project --with aiokafka --with opentelemetry-sdk python boundary.py
import asyncio
import os
import uuid

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from opentelemetry import trace
from opentelemetry.propagate import extract, inject
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Link, SpanKind

spans = InMemorySpanExporter()
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(spans))
trace.set_tracer_provider(provider)
tracer = trace.get_tracer("boundary")
BROKER = os.environ.get("BROKER", "localhost:9092")


async def publish(producer, topic: str, value: bytes):
    with tracer.start_as_current_span(f"send {topic}", kind=SpanKind.PRODUCER):
        carrier = {}
        inject(carrier)
        await producer.send_and_wait(topic, value, headers=[(k, v.encode()) for k, v in carrier.items()])


def context_of(message):
    return extract({k: v.decode("utf-8", "replace") for k, v in message.headers if v is not None})


def process_one(message):
    with tracer.start_as_current_span(f"process {message.topic}", context=context_of(message),
                                      kind=SpanKind.CONSUMER):
        pass  # handler code: its spans join the producer's trace


def process_batch(topic, messages):
    links = [Link(trace.get_current_span(context_of(m)).get_span_context()) for m in messages]
    with tracer.start_as_current_span(f"process {topic}", kind=SpanKind.CONSUMER, links=links):
        pass


async def main():
    topic = f"orders-{uuid.uuid4().hex[:8]}"
    producer = AIOKafkaProducer(bootstrap_servers=BROKER)
    await producer.start()
    for i in range(3):
        with tracer.start_as_current_span("POST /orders", kind=SpanKind.SERVER):
            await publish(producer, topic, b"%d" % i)
    await producer.stop()

    consumer = AIOKafkaConsumer(topic, bootstrap_servers=BROKER, auto_offset_reset="earliest")
    await consumer.start()
    messages = [await asyncio.wait_for(consumer.getone(), 30) for _ in range(3)]
    await consumer.stop()

    process_one(messages[0])
    process_batch(topic, messages)

    done = spans.get_finished_spans()
    sends = [s for s in done if s.name == f"send {topic}"]
    single, batch = [s for s in done if s.name == f"process {topic}"]
    assert single.context.trace_id == sends[0].context.trace_id
    assert single.parent.span_id == sends[0].context.span_id
    assert batch.parent is None
    assert [link.context.span_id for link in batch.links] == [s.context.span_id for s in sends]
    print("propagation ok")


asyncio.run(main())
```

RabbitMQ and others are the same: put the carrier in the message headers, extract it in the consumer.

## Where context gets lost

| Place | Fix |
|---|---|
| Transactional outbox: the relay publishes later, in its own context | Store the injected carrier in the outbox row; `extract` it in the relay before publishing |
| `loop.run_in_executor` and thread pools | Context variables are not copied; use `asyncio.to_thread`, or `contextvars.copy_context().run` |
| Gateway, proxy or serializer that drops unknown headers | Allow `traceparent`, `tracestate`, `baggage` |
| One service still speaks B3 | Set `OTEL_PROPAGATORS=tracecontext,baggage,b3multi` on both sides during migration (needs the B3 propagator package) |

The symptom is two short traces where one long trace was expected; the last span of the first shows which hop dropped the context.

## The public edge

Do not continue context sent by untrusted clients: with parent-based sampling a caller can force every request to be sampled, and join traces it should not. Strip `traceparent` and `baggage` at the edge and start a new trace. `baggage` is forwarded to every downstream call, third parties included, so never put tokens or personal data in it.
