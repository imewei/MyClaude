---
name: observability-and-sre
description: Use when configuring Prometheus scrape or alert rules, building Grafana dashboards, instrumenting OpenTelemetry traces, defining SLOs and burn-rate alerts, or writing on-call runbooks, incident-response procedures and postmortems.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Open the target the tree selects before looking for inputs or answering.** This hub routes; the method, and which inputs it needs, are in the target. Read each sub-skill by its path.

# Observability and SRE

Orchestrator for observability instrumentation and SRE practice implementation. Routes to the appropriate specialized skill based on the signal type, tooling, or reliability concern.

## Expert Agent

- **`sre-expert`**: Specialist for reliability engineering, SLO design, and observability stack architecture.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/sre-expert.md`
  - *Capabilities*: SLI/SLO/SLA definition, alerting strategy, distributed tracing, metrics pipelines, and incident response.

## Core Skills

### [Observability & SRE Practices](../observability-sre-practices/SKILL.md)
Observability pillars (metrics, logs, traces), on-call runbooks, incident response, and postmortems.

### [Prometheus Configuration](../prometheus-configuration/SKILL.md)
Scrape configs, recording rules, alerting rules, and remote write setup.

### [Grafana Dashboards](../grafana-dashboards/SKILL.md)
Dashboard design, panel queries, templating variables, and alert notification channels.

### [Distributed Tracing](../distributed-tracing/SKILL.md)
OpenTelemetry instrumentation, trace context propagation, and Jaeger/Tempo backends.

### [SLO Implementation](../slo-implementation/SKILL.md)
SLI definition, error budget calculation, burn rate alerts, and SLO reporting.

## Routing Decision Tree

```text
What is the observability concern?
|
+-- Overall strategy / on-call / incident response / postmortems / runbooks?
|   --> dev-suite:observability-sre-practices
|
+-- Prometheus scrape / PromQL / rules / alertmanager?
|   --> dev-suite:prometheus-configuration
|
+-- Grafana panels / dashboards / alerts?
|   --> dev-suite:grafana-dashboards
|
+-- Request tracing (OpenTelemetry, Jaeger, Tempo) / spans / context propagation?
|   --> dev-suite:distributed-tracing
|
+-- SLO or SLI definition / availability target / burn-rate alerts / error budget and its policy?
|   --> dev-suite:slo-implementation
|
+-- None of the above / concern is ambiguous or spans multiple areas?
    --> Delegate to sre-expert for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Checklist

- [ ] Identify the observability signal type (metrics / logs / traces) before routing
- [ ] Confirm SLIs are measurable from the user's perspective, not internal proxies
- [ ] Verify alerting rules have clear ownership and runbook links
- [ ] Check that distributed tracing covers all service-to-service boundaries
- [ ] Validate Grafana dashboards are reviewed by on-call engineers before production
- [ ] Ensure error budgets trigger team-wide reviews when consumed beyond threshold
