# Service discovery

Tested with grpcio 1.86, Consul 2.1.1 and Kubernetes 1.34 and 1.37 schemas.

## Pick the mechanism

| Situation | Use |
|---|---|
| Everything in one Kubernetes cluster, HTTP/1.1 | ClusterIP Service and its DNS name; no registry, no client library |
| gRPC or HTTP/2 between services | Headless Service plus client-side balancing, or a mesh / L7 proxy |
| Peers need each other's identity (StatefulSet, quorum) | Headless Service |
| VMs and clusters mixed, several datacenters, or no orchestrator | A registry such as Consul |

Server-side discovery (Service, load balancer, mesh sidecar) keeps clients dumb and works for every language. Client-side discovery (client resolves all instances and picks one) removes a hop and balances per request, but every language stack has to implement refresh, health and balancing correctly. A registry is one more stateful cluster to run; inside Kubernetes it duplicates what the API server and DNS already do.

## Kubernetes

```yaml
# orders.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: orders
  namespace: shop
spec:
  replicas: 3
  selector:
    matchLabels: {app: orders}
  template:
    metadata:
      labels: {app: orders}
    spec:
      terminationGracePeriodSeconds: 45      # must exceed preStop plus request drain
      securityContext:
        runAsNonRoot: true
        runAsUser: 10001
        seccompProfile: {type: RuntimeDefault}
      containers:
        - name: orders
          image: registry.example.com/shop/orders:1.4.2
          ports: [{name: http, containerPort: 8080}]
          securityContext:
            allowPrivilegeEscalation: false
            capabilities: {drop: [ALL]}
          startupProbe:                        # holds the other probes back during a slow boot
            httpGet: {path: /livez, port: http}
            failureThreshold: 30
            periodSeconds: 2
          readinessProbe:                      # failing removes the pod from EndpointSlices
            httpGet: {path: /readyz, port: http}
            periodSeconds: 5
          livenessProbe:                       # failing restarts the container
            httpGet: {path: /livez, port: http}
            periodSeconds: 10
          lifecycle:
            preStop:
              sleep: {seconds: 10}             # native action, stable since 1.34
---
apiVersion: v1
kind: Service                # one virtual IP: http://orders.shop.svc.cluster.local
metadata:
  name: orders
  namespace: shop
spec:
  selector: {app: orders}
  ports: [{name: http, port: 80, targetPort: http}]
---
apiVersion: v1
kind: Service                # headless: DNS returns one A record per ready pod
metadata:
  name: orders-headless
  namespace: shop
spec:
  clusterIP: None
  selector: {app: orders}
  ports: [{name: http, port: 8080, targetPort: http}]
```

- `/livez` must not check dependencies. If it does, a database outage restarts every pod and turns one failure into two.
- `/readyz` checking a dependency shared by all replicas empties the Service at once. Check only what differs per instance, and degrade for shared outages.
- On deletion, SIGTERM and removal from EndpointSlices happen in parallel, so proxies keep sending to a pod that is shutting down. The `preStop` sleep covers that gap; then finish in-flight requests before exiting.
- Named ports also get SRV records: `_http._tcp.orders-headless.shop.svc.cluster.local`.
- StatefulSet peers that must find each other before they are ready need `publishNotReadyAddresses: true`.
- Inspect membership with `kubectl get endpointslices -n shop -l kubernetes.io/service-name=orders -o yaml` and read `conditions.ready`, `serving`, `terminating`. The `Endpoints` API is deprecated since 1.33.

## gRPC defeats Service load balancing

kube-proxy balances connections, not requests. gRPC multiplexes all calls over one long-lived HTTP/2 connection, so one client pins to one pod and scaling out adds idle pods. The symptom is very uneven per-pod request rates.

```python
# Client: resolve every pod and balance per call.
import json

import grpc

channel = grpc.insecure_channel(  # plaintext: use TLS credentials outside a trusted network
    "dns:///orders-headless.shop.svc.cluster.local:8080",
    options=[("grpc.service_config", json.dumps({"loadBalancingConfig": [{"round_robin": {}}]}))],
)
```

```python
# Server: recycle connections so clients resolve again and discover new pods.
from concurrent import futures

import grpc

server = grpc.server(
    futures.ThreadPoolExecutor(max_workers=16),
    options=[("grpc.max_connection_age_ms", 30_000),
             ("grpc.max_connection_age_grace_ms", 10_000)],  # time for in-flight calls
)
```

`round_robin` alone is not enough: DNS is not polled, so new pods stay invisible until a connection closes. Re-resolution is also throttled to once per 30 s by default (`grpc.dns_min_time_between_resolutions_ms`). The alternative that needs no client change is a mesh or an L7 proxy (Envoy) that balances requests.

## Stale endpoints and DNS caching

Resolving a name correctly once is the easy part; the failures come from holding the answer.

| Holder | Behavior | Fix |
|---|---|---|
| Connection pools and HTTP keep-alive | A busy connection never re-resolves | Set a maximum connection lifetime, on the client or as server-side connection age |
| JVM | Caches successful lookups (30 s by default) | `networkaddress.cache.ttl` |
| nginx `proxy_pass` to a literal hostname | Resolved once at startup | `resolver`, plus `zone` and `server ... resolve` in the `upstream` block (1.27.3+), or a variable in `proxy_pass` |
| Cluster DNS | The kubeadm Corefile (1.37) answers cluster names with a 30 s TTL and keeps them out of its `cache` plugin; the CoreDNS plugin default is 5 s | Expect up to the TTL in any caching client |

Because staleness cannot be removed, combine it with connect timeouts and retry on a different instance.

## Consul

Still worth it when instances live outside one cluster's API: VMs next to Kubernetes, several datacenters, or services that need health-aware DNS without an orchestrator. It is licensed under BSL 1.1. Register with a health check, and query only passing instances:

```json
{"service": {"name": "orders", "port": 8080,
  "check": {"http": "http://127.0.0.1:8080/readyz", "interval": "5s", "timeout": "2s",
            "deregister_critical_service_after": "10m"}}}
```

```bash
curl -s 'http://127.0.0.1:8500/v1/health/service/orders?passing'
dig @127.0.0.1 -p 8600 orders.service.consul SRV +short   # passing instances only
```

`/v1/catalog/service/orders` also returns failing instances; use the health endpoint for routing. `consul agent -dev` is in-memory with no ACLs or TLS and is for local testing only.
