# OpenSearch

Tested with OpenSearch 3.10.1 and opensearch-py 3.2.0. It forked from Elasticsearch 7.10.2; the
query DSL basics in SKILL.md carry over, the items below do not.

## What breaks when moving code from Elasticsearch

| Area | Elasticsearch | OpenSearch |
|------|---------------|------------|
| Client | `elasticsearch`, `@elastic/elasticsearch` | `opensearch-py`, `@opensearch-project/opensearch`; the Elasticsearch clients refuse to talk to it |
| Python call style | keyword arguments (`query=...`) | request dict in `body=` |
| Lifecycle | ILM, `_ilm/policy` | ISM, `_plugins/_ism/policies`; policies are not convertible by renaming |
| Vector field | `dense_vector` | `knn_vector`, plus index setting `index.knn: true` |
| Vector query | top-level `knn` with `query_vector`, `num_candidates` | `knn` inside `query`, field name as key, `vector` and `k` |
| Point in time | `POST /idx/_pit` | `POST /idx/_search/point_in_time` |

For k-NN use the `faiss` or `lucene` engine; `nmslib` is gone for new indexes. A filter placed inside
the `knn` clause is applied during the graph search; a `bool` filter around it prunes afterwards and
can return fewer than `k` hits.

## Security defaults

The distribution ships with the security plugin on: HTTPS only, authentication required, and since
2.12 the container exits unless `OPENSEARCH_INITIAL_ADMIN_PASSWORD` is set to a strong password. The
bundled certificates are demo certificates, published to everyone: replace them outside local testing.
Trust the CA instead of disabling verification.

```bash
# local single node; 1 GB heap
export OPENSEARCH_INITIAL_ADMIN_PASSWORD="$(python3 -c 'import secrets;print("Aa1!"+secrets.token_urlsafe(18))')"
docker run -d --name os -p 127.0.0.1:9200:9200 -e discovery.type=single-node \
  -e OPENSEARCH_JAVA_OPTS="-Xms1g -Xmx1g" -e OPENSEARCH_INITIAL_ADMIN_PASSWORD opensearchproject/opensearch:3
docker cp os:/usr/share/opensearch/config/root-ca.pem .
```

## Index, hybrid filtering, deep pagination and ISM

Run it against a fresh node: it creates the policy and the first index, so a second run fails.

```python
# opensearch_example.py
import os

from opensearchpy import OpenSearch, helpers

client = OpenSearch(
    hosts=[os.environ.get("OPENSEARCH_URL", "https://localhost:9200")],
    http_auth=("admin", os.environ["OPENSEARCH_INITIAL_ADMIN_PASSWORD"]),  # use a scoped user in an app
    verify_certs=True,
    ca_certs=os.environ.get("OPENSEARCH_CA", "root-ca.pem"),
)

# Attach the policy by index pattern before the first index exists
client.transport.perform_request("PUT", "/_plugins/_ism/policies/logs", body={"policy": {
    "description": "roll over daily, delete after 30 days",
    "default_state": "hot",
    "states": [
        {"name": "hot",
         "actions": [{"rollover": {"min_index_age": "1d", "min_primary_shard_size": "30gb"}}],
         "transitions": [{"state_name": "delete", "conditions": {"min_index_age": "30d"}}]},
        {"name": "delete", "actions": [{"delete": {}}], "transitions": []},
    ],
    "ism_template": [{"index_patterns": ["logs-*"], "priority": 100}],
}})
client.indices.put_index_template(name="logs", body={
    "index_patterns": ["logs-*"],
    "template": {
        "settings": {
            "index.knn": True,
            "number_of_replicas": 0,  # single node only
            "plugins.index_state_management.rollover_alias": "logs",
        },
        "mappings": {"dynamic": "strict", "properties": {
            "id": {"type": "keyword"},
            "message": {"type": "text"},
            "service": {"type": "keyword"},
            "embedding": {"type": "knn_vector", "dimension": 3,
                          "method": {"name": "hnsw", "engine": "faiss", "space_type": "l2"}},
        }},
    },
})
client.indices.create(index="logs-000001", body={"aliases": {"logs": {"is_write_index": True}}})

docs = [{"_index": "logs", "id": str(i), "message": f"request {i} timed out",
         "service": "api" if i % 2 else "web", "embedding": [i, 0.0, 0.0]} for i in range(20)]
helpers.bulk(client, docs, refresh=True)

knn = client.search(index="logs", body={"size": 3, "query": {"knn": {"embedding": {
    "vector": [0.0, 0.0, 0.0], "k": 3, "filter": {"term": {"service": "api"}}}}}})
print("knn:", [h["_source"]["id"] for h in knn["hits"]["hits"]])

# point in time plus search_after: a stable view while paging
pit = client.create_pit(index="logs", params={"keep_alive": "1m"})["pit_id"]
seen, after = 0, None
try:
    while True:
        body = {"size": 7, "query": {"match": {"message": "timed out"}},
                "pit": {"id": pit, "keep_alive": "1m"}, "sort": [{"id": "asc"}]}
        if after:
            body["search_after"] = after
        hits = client.search(body=body)["hits"]["hits"]  # no index: the PIT names it
        if not hits:
            break
        seen, after = seen + len(hits), hits[-1]["sort"]
finally:
    client.delete_pit(body={"pit_id": [pit]})
print("paged:", seen)
```

## ISM behaviour to know

- A policy attaches when an index is created; for existing indexes call `POST _plugins/_ism/add/<index>`.
  Updating a policy does not change indexes already managed: use `_plugins/_ism/change_policy`.
- It runs as a background job every few minutes, so transitions lag. Check
  `GET _plugins/_ism/explain/<index>` for the current step and the error.
- Rollover needs the `rollover_alias` setting above and a write alias (or a data stream).
