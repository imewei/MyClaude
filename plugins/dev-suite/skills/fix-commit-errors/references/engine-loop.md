# Engine Loop

Read only from the user-invoked `/fix-commit-errors` workflow: the engine commits and pushes.

## Iterative Fix Engine

The real loop lives in `engine.py`'s `IterativeFixEngine.run()`. Its actual
shape, not a simplified re-derivation:

1. `analyze_run` fetches and parses logs. A fetch failure returns `None`
   (distinct from an empty list) so it aborts rather than reporting a false
   "zero errors" success; an empty list is only trusted as clean if the run's
   own status also says `success`.
2. `plan_fixes` decides what may be touched **before anything is touched** —
   see Fix Patterns in `error-patterns.md` for the per-type gating — and the plan is printed.
3. Without `--auto-commit`, the loop stops here: no fix command ran and
   nothing was written or installed. The analysis in step 1 has already
   called `gh run view` to read the logs.
4. Applied fixes are committed and pushed; a push failure aborts the
   iteration rather than triggering CI against unpushed code.
5. A new run is triggered and identified as the `workflow_dispatch` run for
   the pushed commit that was not listed before the dispatch (not "most
   recent run", and not a run the push itself started). The wait ends on any
   terminal status; a failed status lookup (`unknown`) keeps polling until
   the timeout, and an unreadable final status ends the run as not successful
   without touching the knowledge base.
6. Iterates up to `--max-iterations`. The knowledge base is updated once the
   rerun reaches status evaluation; an iteration that stops earlier (commit or
   push failure, workflow not started, wait timed out) records nothing.

## Validation & Rollback

**Not implemented.** There is no local-validation-before-push step and no
automated rollback — `/fix-commit-errors`' own Safety section says so
explicitly. The plan-before-mutation gate (step 3 above) is the actual safety
mechanism: review the printed plan, then opt in with `--auto-commit`. Review
the diff yourself before trusting a run.


## Integration with /fix-commit-errors

```bash
python3 ${CLAUDE_PLUGIN_ROOT}/skills/fix-commit-errors/engine.py "$RUN_ID" \
    --repo "$REPO" \
    --workflow "$WORKFLOW" \
    --max-iterations 5

# Engine will:
# 1. Analyze errors from failed run (aborts, not "zero errors", if the fetch itself fails)
# 2. Print the plan; apply fixes only if --auto-commit was passed
# 3. Commit and push (aborts the iteration on push failure)
# 4. Trigger new workflow; take the new workflow_dispatch run for the pushed commit SHA
# 5. Wait for a terminal status (a failed status lookup keeps polling)
# 6. Repeat until a green rerun (its logs are not parsed again; green after a
#    suppression fix exits non-zero and is not learned) or max iterations;
#    stops early when nothing is actionable or a commit, dispatch or wait fails
# 7. Learn from outcomes, keyed by error type
```


## Best Practices

| Practice | Rationale |
|----------|-----------|
| Risk-tier before confidence | `LOW_RISK_TYPES` auto-apply on their own safety net; everything else needs learned confidence |
| Review the plan first | `plan_fixes` prints what will run before `--auto-commit` touches anything |
| Limit iterations | 3-5 max to prevent infinite loops |
| Learn from outcomes | Applied fixes (SUCCESS or PARTIAL) are recorded by error type once the rerun's status is read; skipped and errored fixes are not |
| Review the diff yourself | No local validation or rollback is implemented — a green run after `--auto-commit` is not itself proof; check the diff |
| Gates, in order | Snapshot suppression needs `--allow-suppression` whatever its confidence; `npm_404` always goes to a human; `LOW_RISK_TYPES` auto-apply; anything else auto-applies only at confidence ≥ 0.7 (`AUTO_APPLY_CONFIDENCE`) |


## Error Resolution Checklist

- [ ] Errors categorized by type
- [ ] Fix strategies prioritized by confidence/risk tier
- [ ] Plan reviewed before `--auto-commit`
- [ ] Diff reviewed after the run (no automated validation or rollback exists)
- [ ] Knowledge base updated
- [ ] Iteration limit set
- [ ] Success metrics tracked

