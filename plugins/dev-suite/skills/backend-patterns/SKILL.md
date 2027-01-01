---
name: backend-patterns
description: Use when designing a REST or GraphQL API (FastAPI, Node.js), adding a message queue or event stream (RabbitMQ, Kafka, SQS) with idempotent consumers and dead-letter queues, or designing retries, circuit breakers and error responses.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Open the target the tree selects before looking for inputs or answering.** This hub routes; the method, and which inputs it needs, are in the target. Read each sub-skill by its path.

# Backend Patterns

Orchestrator for backend development across Node.js and Python ecosystems. Routes to the appropriate specialized skill based on the server technology, protocol, or messaging pattern required.

## Expert Agent

- **`software-architect`**: Specialist for system design, API contracts, and distributed backend architecture.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/software-architect.md`
  - *Capabilities*: Service decomposition, API versioning, protocol selection, and scalability design.

## Core Skills

### [API Design Principles](../api-design-principles/SKILL.md)
REST resource modeling, versioning strategies, pagination, and contract-first design.

### [Message Queue Patterns](../message-queue-patterns/SKILL.md)
Producer/consumer workflows, dead-letter queues, and at-least-once delivery guarantees.

### [Error Handling Patterns](../error-handling-patterns/SKILL.md)
Exception hierarchies, Result types, retry with exponential backoff, circuit breakers, and structured error responses.

## Routing Decision Tree

```text
What is the backend concern?
|
+-- REST or GraphQL API design / OpenAPI / versioning / contract?
|   --> dev-suite:api-design-principles
|
+-- Async messaging / queues / events (RabbitMQ, Kafka, SQS) / idempotent consumers / dead letters?
|   --> dev-suite:message-queue-patterns
|
+-- Exception design / retry / circuit breaker / error responses?
|   --> dev-suite:error-handling-patterns
|
+-- None of the above / concern is ambiguous or spans multiple areas?
    --> Delegate to software-architect for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Checklist

- [ ] Identify the runtime (Node.js vs Python) before selecting a sub-skill
- [ ] Confirm the communication protocol (REST / GraphQL / WebSocket / queue)
- [ ] Verify authentication and authorization are addressed in API design
- [ ] Check that async patterns handle backpressure and cancellation
- [ ] Validate message queue consumers implement idempotency
- [ ] Ensure error responses follow a consistent schema across all endpoints
