# Project log

The orchestrator (`research-spark`) appends to this file on every stage transition, artifact revision, and notable decision.

## Format

One entry per line. YAML-compatible block entries for decisions.

```markdown
[2026-04-18T14:22] stage 3 complete; advanced to stage 4
[2026-04-18T15:30] artifact revised: 07_architecture.md v2 (loop-back from the Stage 9 review)
[2026-04-18T16:45] decision:
    stage: 5
    what: selected candidate C3 as primary over C1
    why: C1 was rejected on inaccessible essential data, whatever its score
    reversible: yes
```

## What to log

- Stage transitions (forward or backward)
- Artifact version bumps, with one-line reason
- Decisions at named decision points (see `_state.yaml`)
- Abandoned directions (why they were abandoned; useful when the same wall gets hit again in 6 months)
- Every override of a pipeline invariant (e.g., "stopped the Stage 4 search at the time box, below the planned source depth, because the user needed the decision this week")

## What not to log

- Routine file saves
- Tool-call noise
- User preferences (those go in memory, not here)

## Retention

The log is never truncated. It is append-only. Old entries are the single best source of institutional memory across a project's life.
