# Typesense

Tested with Typesense 30.2 and the Python client 2.2.0. Pick it for user-facing product or site search
where typo tolerance and instant results matter more than a full query DSL. Every index lives in RAM:
size memory to the indexed data.

```bash
# local only: plain HTTP
export TYPESENSE_API_KEY="$(openssl rand -hex 24)"
docker run -d --name typesense -p 127.0.0.1:8108:8108 -v typesense-data:/data typesense/typesense:30.2 \
  --data-dir /data --api-key="$TYPESENSE_API_KEY"
```

## Changed in v30

Synonyms (and curation rules, formerly overrides) are no longer per collection. They live in global
`synonym_sets` and `curation_sets` that a collection links by name. `/collections/<c>/synonyms` is
gone, and API keys scoped to `synonyms:*` must be reissued with `synonym_sets:*`.

## Schema, search, facets, autocomplete, synonyms, reindex

Collections are versioned (`products_v1`) and the application only ever queries the alias
(`products`), so a new schema can be built beside the live one and switched atomically.

```python
# typesense_example.py
import os
import time

import typesense
from typesense.exceptions import ObjectNotFound

client = typesense.Client({
    "nodes": [{"host": os.environ.get("TYPESENSE_HOST", "localhost"),
               "port": os.environ.get("TYPESENSE_PORT", "8108"),
               "protocol": os.environ.get("TYPESENSE_PROTOCOL", "http")}],  # https outside local tests
    "api_key": os.environ["TYPESENSE_API_KEY"],
    "connection_timeout_seconds": 10,
})

client.synonym_sets["product-synonyms"].upsert({"items": [
    {"id": "tv", "synonyms": ["tv", "television"]},
]})


def build(name: str, docs: list[dict]) -> None:
    client.collections.create({
        "name": name,
        "fields": [
            {"name": "title", "type": "string"},
            {"name": "brand", "type": "string", "facet": True},
            {"name": "price", "type": "float", "facet": True},
            {"name": "popularity", "type": "int32"},
        ],
        "default_sorting_field": "popularity",
        "synonym_sets": ["product-synonyms"],
    })
    # import answers 200 even when documents fail: check every result
    failed = [r for r in client.collections[name].documents.import_(docs, {"action": "upsert"})
              if not r["success"]]
    if failed:
        raise RuntimeError(f"{len(failed)} documents rejected: {failed[:3]}")


def publish(alias: str, new: str) -> None:
    try:
        old = client.aliases[alias].retrieve()["collection_name"]
    except ObjectNotFound:
        old = None
    client.aliases.upsert(alias, {"collection_name": new})  # atomic switch
    if old and old != new:
        client.collections[old].delete()  # keep it a while instead if you want instant rollback


def search(**params) -> dict:
    return client.collections["products"].documents.search(params)


docs = [
    {"id": "1", "title": "Wireless Headphones", "brand": "Acme", "price": 99.0, "popularity": 50},
    {"id": "2", "title": "Television Stand", "brand": "Globex", "price": 45.0, "popularity": 10},
    {"id": "3", "title": "Wired Headset", "brand": "Acme", "price": 25.0, "popularity": 30},
]
version = int(time.time())
build(f"products_{version}", docs)
publish("products", f"products_{version}")

# typo tolerance: "hedphones" is one edit from "headphones"
typo = search(q="hedphones", query_by="title", num_typos=1)
print([h["document"]["id"] for h in typo["hits"]])

faceted = search(q="*", facet_by="brand", filter_by="price:<=100", sort_by="price:asc", per_page=10)
print([(c["value"], c["count"]) for c in faceted["facet_counts"][0]["counts"]])

# autocomplete: the last word is matched as a prefix by default; keep the response small
auto = search(q="wire", query_by="title", per_page=5, include_fields="id,title", num_typos=1)
print([h["document"]["title"] for h in auto["hits"]])

print([h["document"]["title"] for h in search(q="tv", query_by="title")["hits"]])  # synonym

# zero-downtime reindex: build beside the live collection, then repoint the alias
build(f"products_{version + 1}", docs + [
    {"id": "4", "title": "Headphone Case", "brand": "Globex", "price": 12.0, "popularity": 5}])
publish("products", f"products_{version + 1}")
print(search(q="*")["found"], client.aliases["products"].retrieve()["collection_name"][-10:] == str(version + 1))
```

## Behaviour to tune

| Parameter | Default | Note |
|-----------|---------|------|
| `num_typos` | 2 | Set 0 or `false` per field for SKUs, codes, emails |
| `min_len_1typo` / `min_len_2typo` | 4 / 7 | Shorter words get no correction |
| `prefix` | `true` | Turn off for exact-word search |
| `drop_tokens_threshold` | 1 | With no hits, words are dropped, so loosely related results appear; 0 disables |
| `max_facet_values` | 10 | Raise for long facet lists |
| `per_page` | 10 | At most 250 |

- Writes made while a reindex runs go to the old collection. Write to both, or replay changes since the
  export started, before switching the alias.
- Never ship the admin key to a browser. Create a search-only key (`actions: ["documents:search"]`), and
  for tenants derive a scoped key from it with an embedded `filter_by`.
- Do not paste user text into `filter_by`: it is an expression. Validate against allowed values, or
  wrap string values in backticks after rejecting backticks in the input.
- One node has no failover; high availability needs three.
