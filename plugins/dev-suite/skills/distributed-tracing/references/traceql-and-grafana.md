# TraceQL and Grafana correlation

Stack and versions: [grafana-tempo.md](grafana-tempo.md).

## Test data

A checkout request with a slow database query loop and a failing payment call.

```python
# send_traces.py
# uv run --no-project --with opentelemetry-sdk --with opentelemetry-exporter-otlp-proto-http python send_traces.py
import time

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import SpanKind, Status, StatusCode

providers = {}
for name in ("frontend", "checkout", "payment"):
    providers[name] = TracerProvider(resource=Resource.create({"service.name": name}))
    # one exporter each: shutting down a provider also shuts down its exporter
    providers[name].add_span_processor(BatchSpanProcessor(
        OTLPSpanExporter(endpoint="http://localhost:4318/v1/traces")))

t0 = time.time_ns() - 10_000_000_000
MS = 1_000_000


def span(service, name, kind, start_ms, end_ms, parent=None, error=False, **attrs):
    ctx = trace.set_span_in_context(parent) if parent else None
    s = providers[service].get_tracer("demo").start_span(
        name, context=ctx, kind=kind, start_time=t0 + start_ms * MS, attributes=attrs)
    if error:
        s.set_status(Status(StatusCode.ERROR))
    s.end(end_time=t0 + end_ms * MS)
    return s  # still usable as a parent after end()


root = span("frontend", "GET /cart", SpanKind.SERVER, 0, 2600, error=True)
call = span("frontend", "POST checkout", SpanKind.CLIENT, 10, 2590, root, error=True)
srv = span("checkout", "POST /checkout", SpanKind.SERVER, 20, 2580, call, error=True)
for i in range(12):
    span("checkout", "SELECT item", SpanKind.CLIENT, 30 + i * 100, 120 + i * 100, srv,
         **{"db.system.name": "postgresql"})
pay = span("checkout", "POST charge", SpanKind.CLIENT, 1300, 2500, srv, error=True)
span("payment", "POST /charge", SpanKind.SERVER, 1310, 2490, pay, error=True,
     **{"http.response.status_code": 503})
span("frontend", "GET /health", SpanKind.SERVER, 0, 5)

for p in providers.values():
    p.shutdown()  # flushes; a script that exits without it loses spans
```

## Queries that answer questions

| Question | TraceQL |
|---|---|
| Which server spans of checkout are slow? | `{ resource.service.name = "checkout" && kind = server && span:duration > 500ms }` |
| Which whole requests from frontend are slow? | `{ trace:rootService = "frontend" && trace:duration > 2s }` |
| Which downstream calls returned 5xx? | `{ status = error && span.http.response.status_code >= 500 }` |
| Where did the failure originate? (error spans with no failing child) | `{ status = error } !< { status = error }` |
| Which frontend requests failed because payment failed? | `{ resource.service.name = "frontend" && kind = server } >> { resource.service.name = "payment" && status = error }` |
| Which traces look like N+1 queries? | `{ span.db.system.name != nil } \| count() > 10` |
| Error rate by service (metrics) | `{ status = error } \| rate() by (resource.service.name)` |
| p95 latency by operation (metrics) | `{ resource.service.name = "checkout" && kind = server } \| quantile_over_time(span:duration, .95) by (span:name)` |

- `&&` inside one `{}` applies to a single span; `{A} && {B}` means two spans anywhere in the trace.
- Structural operators return the right-hand spans: `>>` descendant, `>` child, `~` sibling; `<<` and `<` go upward.
- `span.http.status_code` is the old attribute name. Current semantic conventions use `http.response.status_code`; many instrumentations still emit the old one unless `OTEL_SEMCONV_STABILITY_OPT_IN=http` is set, so check what your spans carry.
- Unscoped attributes (`.foo`) search resource and span and are slower; scope them.

## HTTP API

Searches go to `/api/search`, `| rate()` style queries to `/api/metrics/query_range`. `start` and `end` are Unix seconds.

```bash
tq() { curl -fsS -G "http://localhost:3200/api/$1" --data-urlencode "q=$2" \
       --data-urlencode "start=$(($(date +%s) - 3600))" --data-urlencode "end=$(date +%s)" "${@:3}"; }

tq search '{ status = error } !< { status = error }' --data-urlencode limit=50 --data-urlencode spss=10
tq metrics/query_range '{ status = error } | rate() by (resource.service.name)' --data-urlencode step=60s
curl -fsS http://localhost:3200/api/v2/traces/<traceID>   # one full trace
```

- Search results are the first matches found, not the slowest or newest. Append `with (most_recent=true)` to a query when recency matters.
- Metrics queries can lag search by a minute or two: an empty series right after sending is not yet evidence of a fault.
- `quantile_over_time` uses power-of-two duration buckets, so it is coarse: a single 2.56 s span reported a p95 of 4.29 s. Use it for trends, not for SLO numbers.

## Grafana data sources

Trace-to-logs and trace-to-metrics are settings on the Tempo data source. Write `$$` where Grafana should receive `$`, because provisioning files expand environment variables.

```yaml
# datasources.yaml
apiVersion: 1
datasources:
  - name: Tempo
    type: tempo
    uid: tempo
    access: proxy
    url: http://tempo:3200
    jsonData:
      tracesToLogsV2:
        datasourceUid: loki
        spanStartTimeShift: "-5m"
        spanEndTimeShift: "5m"
        tags: [{ key: service.name, value: service_name }]   # span attribute -> Loki label
        customQuery: true
        query: '{$${__tags}} | trace_id="$${__trace.traceId}"'
      tracesToMetrics:
        datasourceUid: prometheus
        spanStartTimeShift: "-30m"
        spanEndTimeShift: "30m"
        tags: [{ key: service.name, value: service }]
        queries:
          - name: Request rate
            query: 'sum(rate(traces_spanmetrics_calls_total{$$__tags}[5m]))'
          - name: p95 latency
            query: 'histogram_quantile(0.95, sum by (le) (rate(traces_spanmetrics_latency_bucket{$$__tags}[5m])))'
      serviceMap:
        datasourceUid: prometheus
      nodeGraph:
        enabled: true

  - name: Prometheus
    type: prometheus
    uid: prometheus
    access: proxy
    url: http://prometheus:9090
    jsonData:
      exemplarTraceIdDestinations:
        - { name: traceID, datasourceUid: tempo }            # metric exemplar -> trace

  - name: Loki
    type: loki
    uid: loki
    access: proxy
    url: http://loki:3100
    jsonData:
      derivedFields:                                         # log line -> trace
        - name: trace_id
          matcherType: label
          matcherRegex: trace_id
          url: "$${__value.raw}"
          datasourceUid: tempo
```

- The `{...}` selector may hold indexed labels only. With OTLP ingestion Loki indexes `service_name` and keeps `trace_id` as structured metadata, hence the filter after the selector. If your logs carry the ID inside the line, use `| json | trace_id="..."` or `| logfmt | trace_id="..."`.
- If a mapped tag is absent from the span, `__tags` is empty and the generated query is invalid or matches nothing.
- A wrong `datasourceUid` shows no error at provisioning time: the link is just broken. Check that every `uid` referenced exists.
