---
name: smart-debug
description: Use when numerical or scientific code misbehaves, such as NaN or inf values or gradients, JAX jit/grad/vmap tracer errors, shape mismatches, Julia type instability or dispatch ambiguity, or unstable solvers. Invoke before diagnosing, even when the failing code is pasted in the message and the cause looks obvious. For any other bug use superpowers:systematic-debugging.
argument-hint: <error-description> [--quick-triage|--standard-debug|--deep-rca] [--production]
allowed-tools: [Read, Bash, Edit, Task, Monitor]
---

# AI-Assisted Debugging (Scientific)

Routes to `quality-specialist` via `dev-suite:dev-workflows` → `debugging-toolkit`.
That sub-skill covers scientific-computing failures only (NaN/inf, JAX tracing, Julia type stability) and is slash-only,
so the Skill tool will not load it: for those failures read `${CLAUDE_PLUGIN_ROOT}/skills/debugging-toolkit/SKILL.md`.
For any other bug, follow `superpowers:systematic-debugging` if it is installed.
`quality-specialist` reviews and diagnoses; it does not author. Make the edits in this session, then send it the result to review.

> **SEE ALSO:** For general software bugs (null pointer, timeout, auth failures, race conditions), use
> `superpowers:systematic-debugging` — it enforces structured pre-fix root-cause discipline.
> Use this command for **scientific computing failures**: NaN/inf propagation, JAX JIT compilation errors
> (`TracerBoolConversionError`, `ConcretizationTypeError`), Julia dispatch ambiguities, numerical instability,
> shape/dtype mismatches, MCMC divergence, gradient explosion, GPU OOM errors, and domain-specific correctness failures.

$ARGUMENTS

## Modes

| Mode | Time | Output |
|------|------|--------|
| `--quick-triage` | 5-10min | 3-5 hypotheses |
| standard | 15-30min | Root cause + fix |
| `--deep-rca` | 30-60min | Full RCA + prevention |

## Examples

```bash
# Quick triage of a specific error
/smart-debug "TracerBoolConversionError in loss_fn after wrapping it in jax.jit" --quick-triage

# Standard debug of a numerical failure
/smart-debug "Loss becomes NaN after about 300 optimizer steps, only in float32" --standard-debug

# Deep root cause analysis
/smart-debug "Julia solver is 40x slower after refactor; @code_warntype shows Any in the hot loop" --deep-rca
```

## Workflow

### 1. Triage
Parse error, reproduction, environment (dev/prod), pattern (flaky/consistent)
Match: NullPointer, Timeout, MemLeak, Race, Deadlock, Auth, RateLimit, JSON, FileIO, InfiniteLoop, Injection,
TypeCoercion, Config, Async, CORS
Scientific: NaN/Inf, ShapeMismatch, TypeInstability, JITTraceError, DispatchAmbiguity, NumericalOverflow,
MCMCDivergence, GradientExplosion, OOMError, SeedNonReproducibility
Output: Severity (P0-P3), top 3 causes, strategy

### 2. Observability (Production)
Gather: Error tracking (Sentry/Rollbar), APM (Datadog/NewRelic p95/p99), Traces (Jaeger/Zipkin), Logs (ELK/Splunk)
Query window: incident ± 30min, trace by correlation ID

### 3. Hypotheses
Generate 3-5 ranked hypotheses: probability score, evidence, falsification criteria
Use: 5 Whys, Fault Tree, Timeline, Fishbone
Categories: Logic, State, Integration, Resources, Config, Data
🚨 **Quick-Triage exits** - deliver hypotheses

### 4. Strategy
Reproducible locally? → Interactive (VS Code/pdb/DevTools)
Production-only? → Observability (Sentry/Datadog/Jaeger)
Complex state? → Time-Travel (rr/Redux/git bisect)
Load-dependent? → Chaos (Monkey/Gremlin)
Small %? → Statistical (Delta debugging)

### 5. Instrumentation
Points: Entry, decisions (if/switch), state mutations, external boundaries, error paths
Production-safe: Feature flags, 1% sampling, read-only endpoints, gradual traffic shift

### 6. RCA
Analyze: Execution path, dependencies, timing, code smells, similar patterns
Document: Immediate cause, root cause, contributing factors, evidence

### 7. Fix
Code changes, impact, risk (Low/Med/High), test coverage needs
### 8. Validation
Run tests, load test, perf comparison (a canary deploy only when the user asks for one)
Success: 100% pass, no regression, error rate ↓
🚨 **Standard-Debug exits** - root cause + fix + validation

### 9. Prevention
Regression tests, monitoring alerts, knowledge base, runbook, coding standards
🎯 **Deep-RCA complete**

## Output

**Issue**: Error, frequency, impact, environment, severity
**Root Cause**: Immediate, root, factors, evidence
**Fix**: Changes, impact, risk, tests
**Validation**: Tests, perf, deployment
**Prevention** (Deep only): Tests, monitoring, docs, process
