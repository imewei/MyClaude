---
name: documentation-standards
disable-model-invocation: true
description: Reference standards and templates for technical documentation including API spec formats, README structure, and runbook conventions. Provides domain knowledge for the /docs command. Use when writing API documentation, creating runbooks, structuring READMEs, or reviewing documentation quality.
---

# Documentation Standards

## Expert Agent

For technical documentation, API specs, runbooks, and content architecture, delegate to:

- **`documentation-expert`**: Creates comprehensive, accessible technical documentation, tutorials, and knowledge management systems.
  - *Location*: `../../agents/documentation-expert.md`

Expert guide for maintaining clear, accurate, and useful technical documentation.

Templates to copy, then delete the parts that do not apply:

- [readme-template.md](assets/readme-template.md): read when writing or restructuring a README.
- [runbook-template.md](assets/runbook-template.md): read when writing a runbook for an alert or operational procedure.
- [openapi-starter.yaml](assets/openapi-starter.yaml): read when starting an OpenAPI 3.1 description of an HTTP API.
- [adr-template.md](assets/adr-template.md): read when recording an architecture decision.

## 1. Documentation Types

- **README**: the entry point. Order by what a newcomer needs: what it is, quickstart with expected output, usage, configuration, development, operations.
- **API specs**: describe the interface in its native format. HTTP: OpenAPI (start at 3.1; 3.2 is current, so use it only if your generators and linters read it). Events: AsyncAPI 3. gRPC: the `.proto` files. GraphQL: the schema with descriptions. Generate from code or validate code against the spec in CI, so one of the two is the source of truth.
- **Runbooks**: one per alert, named after it and linked from the alert (the `runbook` annotation in `observability-sre-practices`). Symptom, impact, checks with exact commands and what each result means, mitigation with its undo, escalation, verification. Written for someone paged at night who does not know the service.
- **Architecture Decision Records (ADR)**: one decision each, numbered in `docs/adr/`. Never rewrite an accepted record; supersede it.

## 2. Best Practices

- **Clarity**: Use clear, concise language. Avoid jargon where possible.
- **Visuals**: Use diagrams (Mermaid, C4) to explain complex flows.
- **Accuracy**: Keep docs close to the code. Treat stale documentation as a bug.
- **In-Code Docs**: Use standard formats (JSDoc, Docstrings) for public APIs.

## 3. Documentation Checklist

- [ ] Setup instructions are tested and work from a fresh clone.
- [ ] All public API parameters and return values are documented.
- [ ] Examples are provided for common use cases.
- [ ] Diagrams accurately reflect the current system state.
- [ ] Internal links are valid and not broken.

## 4. Judging Quality

Review by using the document, not by reading it.

| Test | Fails when |
|---|---|
| Follow it literally from a clean environment | A step is missing, assumes unstated access, or has no expected output |
| Paste every command | It errors, or hides a placeholder that was not declared up front |
| Check names against the code | A flag, variable, path or endpoint does not exist |
| State each page's purpose (tutorial, how-to, reference, explanation) | The page mixes several and serves none |
| Look for the unhappy path | Errors, limits and destructive steps are undocumented |
| Ask who updates it and when | No owner, or facts copied by hand from code that will drift |

Report findings by effect: wrong instructions or possible data loss first, missing steps second, wording last.
