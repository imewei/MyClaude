# Grafana Tempo

Tested with Tempo 3.1.2, OpenTelemetry Collector Contrib 0.167.0, Grafana 13.4.1, Prometheus 3.17.0, Loki 3.7.11.

## Tempo or Jaeger

| Pick | When |
|---|---|
| Tempo | Grafana is already the UI; you want cheap retention in object storage with no index database; you query with TraceQL (structure, aggregates, metrics from spans) |
| Jaeger v2 | You want a self-contained trace UI; you already run OpenSearch, Elasticsearch or Cassandra; no object storage available |

Both ingest OTLP, so instrumentation does not depend on the choice.

## What changed in Tempo 3.x

Older examples fail to start or are silently wrong:

- `ingester`, `ingester_client`, `compactor` and `metrics_generator_client` blocks are removed. Retention and compaction now live under `backend_worker.compaction`.
- Microservices mode needs a Kafka-compatible system. Monolithic mode (`-target=all`) does not.
- Scalable monolithic mode (`scalable-single-binary`) is gone.
- Flat `overrides` are rejected; use `overrides.defaults`.
- The metrics-generator `local-blocks` processor is gone; TraceQL metrics work without it.
- Upgrading 2.x to 3.x has no in-place downgrade. `tempo-cli migrate config --mode=monolithic old.yaml` rewrites the config.

## Minimal stack

For local testing: no TLS, no auth, anonymous Grafana admin, ports bound to localhost.

```yaml
# docker-compose.yaml
services:
  tempo:
    image: grafana/tempo:3.1.2
    command: ["-target=all", "-config.file=/etc/tempo.yaml"]
    volumes:
      - ./tempo.yaml:/etc/tempo.yaml:ro
      - tempo-data:/var/tempo          # named volume: the image runs as UID 10001
    ports: ["127.0.0.1:3200:3200"]     # query API

  otel-collector:
    image: otel/opentelemetry-collector-contrib:0.167.0
    command: ["--config=/etc/otelcol.yaml"]
    volumes: ["./otel-collector.yaml:/etc/otelcol.yaml:ro"]
    ports: ["127.0.0.1:4317:4317", "127.0.0.1:4318:4318"]

  prometheus:                          # receives span metrics from Tempo
    image: prom/prometheus:v3.17.0
    command: ["--config.file=/etc/prometheus/prometheus.yml", "--web.enable-remote-write-receiver", "--enable-feature=exemplar-storage"]
    ports: ["127.0.0.1:9090:9090"]

  loki:                                # receives logs, for trace-to-logs
    image: grafana/loki:3.7.11
    ports: ["127.0.0.1:3100:3100"]

  grafana:
    image: grafana/grafana:13.4.1
    environment:
      GF_AUTH_ANONYMOUS_ENABLED: "true"      # local testing only
      GF_AUTH_ANONYMOUS_ORG_ROLE: Admin      # local testing only
    volumes: ["./datasources.yaml:/etc/grafana/provisioning/datasources/datasources.yaml:ro"]
    ports: ["127.0.0.1:3000:3000"]

volumes:
  tempo-data:
```

```yaml
# tempo.yaml
server:
  http_listen_port: 3200

distributor:
  receivers:
    otlp:
      protocols:
        grpc:
          endpoint: 0.0.0.0:4317     # default is localhost: other containers get "connection refused"

storage:
  trace:
    backend: local                   # one node only; use s3/gcs/azure in production
    wal:
      path: /var/tempo/wal
    local:
      path: /var/tempo/blocks

backend_worker:
  compaction:
    block_retention: 336h            # default, 14 days

metrics_generator:                   # RED metrics and service graph; drop both blocks without Prometheus
  storage:
    path: /var/tempo/generator/wal
    remote_write:
      - url: http://prometheus:9090/api/v1/write
        send_exemplars: true

overrides:
  defaults:
    metrics_generator:
      processors: [span-metrics, service-graphs]   # nothing is generated unless listed here
```

```yaml
# otel-collector.yaml
receivers:
  otlp:
    protocols:
      grpc:
        endpoint: 0.0.0.0:4317
      http:
        endpoint: 0.0.0.0:4318

processors:
  memory_limiter:                    # rejects with a retryable error instead of being OOM-killed
    check_interval: 1s
    limit_mib: 400
    spike_limit_mib: 100

exporters:
  otlp_grpc/tempo:                   # `otlp` is the deprecated alias
    endpoint: tempo:4317
    tls:
      insecure: true                 # local testing only
    sending_queue:
      batch: {}                      # exporter-side batching, replaces the batch processor
  otlp_http/loki:
    endpoint: http://loki:3100/otlp
    sending_queue:
      batch: {}

service:
  pipelines:
    traces:
      receivers: [otlp]
      processors: [memory_limiter]
      exporters: [otlp_grpc/tempo]
    logs:
      receivers: [otlp]
      processors: [memory_limiter]
      exporters: [otlp_http/loki]
```

`datasources.yaml` and the test queries are in [traceql-and-grafana.md](traceql-and-grafana.md).

```bash
docker compose up -d
curl --retry 30 --retry-delay 2 --retry-all-errors -fsS http://localhost:3200/ready
```

## Object storage and retention

Replace the `storage` block, start Tempo with `-config.expand-env=true`, and keep credentials in the environment (or omit both keys and use the cloud workload identity):

```yaml
storage:
  trace:
    backend: s3
    s3:
      bucket: tempo-traces              # must already exist
      endpoint: s3.us-east-1.amazonaws.com
      region: us-east-1
      access_key: ${S3_ACCESS_KEY}
      secret_key: ${S3_SECRET_KEY}
      # insecure: true                  # plain HTTP, local S3-compatible stores only
    wal:
      path: /var/tempo/wal              # still on local disk; give it a persistent volume
```

- Retention is global through `backend_worker.compaction.block_retention`. Override one tenant with `compaction.block_retention` under its ID in the file named by `overrides.per_tenant_override_config`.
- The scheduler applies retention hourly, from a block list polled every 5 minutes (`storage.trace.blocklist_poll`), and marked blocks survive another `compacted_block_retention` (1h). Expect deletion hours after expiry, not at it.
- Leave expiry to Tempo: a bucket lifecycle rule deletes objects one at a time behind Tempo's block list, so queries can hit half-deleted blocks. Use lifecycle rules only to abort incomplete multipart uploads.

## Failure modes

| Symptom | Cause | How to see it |
|---|---|---|
| Collector logs `connection refused` to `tempo:4317` | receivers default to localhost | set `endpoint: 0.0.0.0:4317` |
| Export fails with 429 / `RATE_LIMITED` | `overrides.defaults.ingestion.rate_limit_bytes` exceeded | collector errors; `tempo_discarded_spans_total{reason="rate_limited"}` |
| Long-running job loses the tail of its trace, no error anywhere | trace larger than `overrides.defaults.global.max_bytes_per_trace` (default 5 MB). The export still returns 200 with an empty `partialSuccess`, and Tempo logs nothing | only `tempo_discarded_spans_total{reason="trace_too_large"}` on `:3200/metrics`, so alert on it; split the job into linked traces |
| Search returns fewer traces than exist | `/api/search` returns 20 by default and 3 spans per spanset | pass `limit` and `spss` |
| Tempo exits with `field compactor not found` | 2.x config on 3.x | `docker compose logs tempo` |
| No service graph or span metrics | processors not listed in `overrides`, or Prometheus without the remote-write receiver | `tempo_metrics_generator_spans_received_total`, Tempo logs |
