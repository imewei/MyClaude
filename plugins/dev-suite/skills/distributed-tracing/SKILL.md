---
name: distributed-tracing
disable-model-invocation: true
description: Implement distributed tracing with OpenTelemetry, Jaeger, and Tempo including instrumentation, context propagation, sampling strategies, and trace analysis. Use when debugging latency issues, understanding service dependencies, or tracing error propagation across microservices.
---

# Distributed Tracing

## Expert Agent

For distributed tracing implementation, request flow analysis, and latency debugging, delegate to:

- **`sre-expert`**: Implements OpenTelemetry instrumentation, trace analysis, and cross-service debugging.
  - *Location*: `../../agents/sre-expert.md`

Track requests across distributed systems for latency and dependency analysis.

- [grafana-tempo.md](references/grafana-tempo.md): read when deploying Grafana Tempo (3.x), sending spans to it through the OpenTelemetry Collector, setting retention or object storage, or choosing between Tempo and Jaeger.
- [traceql-and-grafana.md](references/traceql-and-grafana.md): read when querying traces with TraceQL or linking traces to logs and metrics in Grafana.

---

## Core Concepts

| Concept | Description |
|---------|-------------|
| Trace | End-to-end request journey |
| Span | Single operation within trace |
| Context | Metadata propagated between services |
| Tags | Key-value pairs for filtering |

## Visualizing Parallelism

Distributed tracing excels at visualizing parallel execution flows (Fan-out/Fan-in).

```
Trace (Request)
  ├→ Span A (Service 1) ──┐
  ├→ Span B (Service 2) ──┼→ Aggregation Span
  └→ Span C (Service 3) ──┘
```

- **Gap Detection**: Identify if "parallel" spans are actually running sequentially (waterfall view).
- **Critical Path**: Determine which parallel branch delays the aggregation.

```
Trace (Request ID: abc123)
  ↓
Span (frontend) [100ms]
  ↓
Span (api-gateway) [80ms]
  ├→ Span (auth-service) [10ms]
  └→ Span (user-service) [60ms]
      └→ Span (database) [40ms]
```

---

## OpenTelemetry Instrumentation

### Python (Flask)

```python
from flask import Flask
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.instrumentation.flask import FlaskInstrumentor

provider = TracerProvider(resource=Resource.create({"service.name": "my-service"}))
# Jaeger ingests OTLP natively (4317 gRPC); the Jaeger Thrift exporter is retired
provider.add_span_processor(BatchSpanProcessor(
    OTLPSpanExporter(endpoint="http://jaeger:4317", insecure=True)
))
trace.set_tracer_provider(provider)

app = Flask(__name__)
FlaskInstrumentor().instrument_app(app)

@app.route('/api/users')
def get_users():
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("get_users") as span:
        span.set_attribute("user.count", 100)
        return fetch_users()
```

### Node.js (Express)

```javascript
// Load this file before the application code
const { NodeSDK } = require('@opentelemetry/sdk-node');
const { OTLPTraceExporter } = require('@opentelemetry/exporter-trace-otlp-http');
const { HttpInstrumentation } = require('@opentelemetry/instrumentation-http');
const { ExpressInstrumentation } = require('@opentelemetry/instrumentation-express');

const sdk = new NodeSDK({
  serviceName: 'my-service',
  traceExporter: new OTLPTraceExporter({ url: 'http://jaeger:4318/v1/traces' }),
  instrumentations: [new HttpInstrumentation(), new ExpressInstrumentation()]
});
sdk.start();
```

---

## Context Propagation

```text
# HTTP Header
traceparent: 00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01
```

```python
# Propagate in requests
from opentelemetry.propagate import inject
headers = {}
inject(headers)
response = requests.get('http://downstream/api', headers=headers)
```

---

## Jaeger Deployment

### Docker Compose

```yaml
services:
  jaeger:
    image: cr.jaegertracing.io/jaegertracing/jaeger:2.23.0
    ports:
      - "16686:16686"  # UI
      - "4317:4317"  # OTLP gRPC
      - "4318:4318"  # OTLP HTTP
      - "6831:6831/udp"  # Thrift compact
      - "14268:14268"  # HTTP collector
```

### Kubernetes

Deploy Jaeger v2 with the OpenTelemetry Operator, as an `OpenTelemetryCollector` resource that runs the `jaegertracing/jaeger` image ([example manifest](https://github.com/jaegertracing/jaeger-operator#jaeger-v2-operator)).

---

## Sampling Strategies

| Strategy | Config | Use Case |
|----------|--------|----------|
| Head, by ratio | SDK `TraceIdRatioBased(0.01)` | Keep 1%, decided at the root |
| Tail | Collector `tail_sampling` processor | Keep errors and slow traces; needs every span of a trace on one collector |
| Remote | `jaeger_remote` sampler | Rates served centrally, per service or endpoint |
| Parent-based | `ParentBased(root=...)` | Follow parent decision |

```python
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
provider = TracerProvider(sampler=ParentBased(TraceIdRatioBased(0.01)))  # 1% of new traces
```

---

## Trace Analysis

TraceQL queries for slow spans, errors by service and structural search: [traceql-and-grafana.md](references/traceql-and-grafana.md).

---

## Log Correlation

```python
import logging
from opentelemetry import trace

logger = logging.getLogger(__name__)

def process_request():
    span = trace.get_current_span()
    trace_id = format(span.get_span_context().trace_id, '032x')
    logger.info("Processing request", extra={"trace_id": trace_id})
```

---

## Best Practices

| Practice | Implementation |
|----------|----------------|
| Sample appropriately | 1-10% in production |
| Add meaningful tags | user_id, request_id |
| Propagate context | All service boundaries |
| Log exceptions | Record errors in spans |
| Monitor overhead | <1% CPU impact |

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| No traces | Check collector endpoint, sampling |
| High latency | Reduce sampling, use batch processor |
| Missing spans | Verify context propagation |

---

## Parallelization Visibility

| Pattern | Trace Characteristic | Debug Strategy |
|---------|----------------------|----------------|
| **Fan-Out** | One parent, many children start same time | Check for "long pole" (slowest child) |
| **Async/Event** | Spans disconnected in time | Use `links` to connect producer/consumer |
| **Batching** | One span covers multiple requests | Add span events for individual items |
| **Pipeline** | Sequential staircase | Look for gaps indicating blocked threads |

---

## Checklist

- [ ] OpenTelemetry instrumentation configured
- [ ] Context propagation in HTTP/gRPC
- [ ] Sampling strategy appropriate for production
- [ ] Jaeger/Tempo collector deployed
- [ ] Log correlation with trace IDs
- [ ] Service dependency graph visible

---

**Version**: 1.0.5
