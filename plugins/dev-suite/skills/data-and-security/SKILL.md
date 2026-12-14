---
name: data-and-security
description: Meta-orchestrator for data layer and security patterns. Routes to database, SQL, caching, search, authentication, and secrets management skills. Use when designing database schemas, optimizing SQL queries, implementing caching, building search, adding authentication, or managing secrets.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Data and Security

Orchestrator for data layer design and application security. Routes to the appropriate specialized skill based on the storage type, query concern, or security domain.

## Expert Agent

- **`software-architect`**: Specialist for data modeling, storage selection, and security architecture.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/software-architect.md`
  - *Capabilities*: Schema design, query optimization, caching topology, auth protocol selection, and secrets lifecycle management.

## Core Skills

### [Database Patterns](../database-patterns/SKILL.md)
Relational and NoSQL schema design, migrations, indexing strategy, and connection pooling.

### [SQL Optimization Patterns](../sql-optimization-patterns/SKILL.md)
Query plans, index tuning, N+1 elimination, and partitioning for high-throughput workloads.

### [Caching Patterns](../caching-patterns/SKILL.md)
Cache-aside, write-through, TTL strategy, and Redis/Memcached configuration.

### [Search Patterns](../search-patterns/SKILL.md)
Elasticsearch/OpenSearch index design, query DSL, and relevance tuning.

### [Auth Implementation Patterns](../auth-implementation-patterns/SKILL.md)
OAuth2, OIDC, JWT, session management, and RBAC authorization.

### [Secrets Management](../secrets-management/SKILL.md)
Vault, AWS Secrets Manager, environment injection, and secret rotation strategies.

## Routing Decision Tree

```
What is the data or security concern?
|
+-- Schema design / migrations / connection pools?
|   --> dev-suite:database-patterns
|
+-- Slow queries / index tuning / N+1?
|   --> dev-suite:sql-optimization-patterns
|
+-- Cache invalidation / TTL / Redis config?
|   --> dev-suite:caching-patterns
|
+-- Full-text search / facets / autocomplete / relevance?
|   --> dev-suite:search-patterns
|
+-- Login / OAuth2 / JWT / RBAC?
|   --> dev-suite:auth-implementation-patterns
|
+-- Secrets injection / rotation / Vault?
|   --> dev-suite:secrets-management
|
+-- None of the above / concern is ambiguous or spans multiple areas?
    --> Delegate to software-architect for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Routing Table

| Trigger                                  | Sub-skill                      |
|------------------------------------------|--------------------------------|
| ORM, migrations, indexes, pooling        | dev-suite:database-patterns              |
| EXPLAIN, slow query, N+1, partition      | dev-suite:sql-optimization-patterns      |
| Redis, TTL, cache-aside, invalidation    | dev-suite:caching-patterns               |
| Elasticsearch, OpenSearch, full-text, DSL | dev-suite:search-patterns                |
| OAuth2, OIDC, JWT, RBAC, session         | dev-suite:auth-implementation-patterns   |
| Vault, AWS SM, .env, secret rotation     | dev-suite:secrets-management             |

## Checklist

- [ ] Identify the storage type (relational / NoSQL / cache / search) before routing
- [ ] Verify SQL queries have execution plan analysis before deploying to production
- [ ] Confirm cache TTLs are set based on data freshness requirements, not defaults
- [ ] Check that auth tokens have appropriate expiry and rotation policies
- [ ] Validate secrets are never committed to version control or logged
- [ ] Ensure search indexes are tested for recall and precision before going live
