---
name: architecture-and-infra
description: Use when designing system architecture or service boundaries, splitting a monolith into microservices, managing a monorepo (Nx, Turborepo), building a CLI tool, writing a Dockerfile, Kubernetes manifest or Helm chart, provisioning cloud infrastructure with Terraform, or planning a legacy migration. To carry out a migration on a codebase use /modernize.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Open the target the tree selects before looking for inputs or answering.** This hub routes; the method, and which inputs it needs, are in the target. Read each sub-skill by its path.

# Architecture and Infrastructure

Orchestrator for software architecture and infrastructure design. Routes to the appropriate specialized skill based on the structural concern, deployment target, or toolchain requirement.

## Expert Agent

- **`software-architect`**: Specialist for system decomposition, infrastructure design, and cross-cutting architectural concerns.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/software-architect.md`
  - *Capabilities*: Layered architecture, service mesh, monorepo strategy, container orchestration, and cloud-native patterns.

## Core Skills

### [Architecture Patterns](../architecture-patterns/SKILL.md)
Clean architecture, hexagonal design, domain-driven design, and CQRS/event sourcing.

### [Microservices Patterns](../microservices-patterns/SKILL.md)
Service decomposition, inter-service communication, sagas, and resilience patterns.

### [Monorepo Management](../monorepo-management/SKILL.md)
Nx, Turborepo, and pnpm workspaces for large-scale multi-package repositories.

### [Systems & CLI Engineering](../systems-cli-engineering/SKILL.md)
CLI design, systems programming, IPC, and low-level performance optimization.

### [Containerization Patterns](../containerization-patterns/SKILL.md)
Docker multi-stage builds, compose orchestration, and image optimization.

### [Cloud Provider Patterns](../cloud-provider-patterns/SKILL.md)
AWS, GCP, and Azure infrastructure-as-code, managed services, and cost optimization.

### [Modernization & Migration](../modernization-migration/SKILL.md)
Strangler Fig, framework migration playbooks, and database schema evolution.

## Routing Decision Tree

```text
What is the architectural concern?
|
+-- Layering, boundaries, ports and adapters, DDD, CQRS?
|   --> dev-suite:architecture-patterns
|
+-- Service decomposition / sagas / distributed transactions / circuit breakers between services?
|   --> dev-suite:microservices-patterns
|
+-- Multi-package repo / build caching / workspaces (Nx, Turborepo, pnpm)?
|   --> dev-suite:monorepo-management
|
+-- CLI tools / systems programming / concurrency / memory (C, C++, Rust, Go)?
|   --> dev-suite:systems-cli-engineering
|
+-- Dockerfile / compose / image builds / Kubernetes manifests / Helm charts?
|   --> dev-suite:containerization-patterns
|
+-- Terraform / cloud IaC / managed services / multi-region?
|   --> dev-suite:cloud-provider-patterns
|
+-- Legacy modernization / Strangler Fig / framework migration?
|   --> dev-suite:modernization-migration
|
+-- None of the above / concern is ambiguous or spans multiple areas?
    --> Delegate to software-architect for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Workflow Commands

For an end-to-end run rather than reference material, use the matching command:

- `/modernize`: migrate legacy code incrementally (Strangler Fig)

## Checklist

- [ ] Identify the primary concern (structure vs deployment vs tooling) before routing
- [ ] Confirm bounded contexts are defined before applying microservices patterns
- [ ] Verify monorepo tooling matches team size and build frequency
- [ ] Check container images use multi-stage builds to minimize attack surface
- [ ] Validate cloud IaC is version-controlled and reviewed before apply
- [ ] Ensure architectural decisions are documented as ADRs
