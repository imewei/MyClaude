# plan.md and validation.md

Both files live in `docs/features/<feature-name>/` (or the repository's existing docs location). This session writes
them: some agents are read-only and only return findings. Read this file before writing either one.

## plan.md

Contents: the resolved action, framework, stack, mode, methodology and deployment, the Step 4 agent and the gate attempt counts (a resumed session cannot recover these from anywhere else); model, assumptions, regime of validity, ADRs; and a
**check table**. Each check names an independent reference, the quantity and norm, dtype, `atol`/`rtol`, seed, and test
domain. Once Step 4 starts, adding checks is fine; replacing a reference or relaxing a criterion needs the user's
approval.

Start the file with a progress line and update it after every step through Step 7, so a resumed or compacted session
knows where to continue. From Step 8 on, `plan.md` is hashed and final: keep the same `progress:` line in `validation.md`
instead.

```
progress: step 3 done        # or: step 6 skipped (no inference pipeline)
```

```
| id | reference (independent oracle) | quantity, norm | dtype | atol / rtol | seed | domain |
|----|--------------------------------|----------------|-------|-------------|------|--------|
```

## validation.md

Starts with these two lines, then the evidence:

```
status: pending        # pending until Step 8 finishes and every blocking review finding is resolved, then pass
commit: <sha>          # HEAD when the checks ran, plus `uncommitted` if the tree was dirty (the sha alone does not cover it)
progress: step 8 done  # from Step 8 on this line is the one that counts; plan.md's is frozen
```

- For each check: the observed value, the threshold and the verdict.
- One entry point that runs every check, including the two-run comparison, in the locked environment, and exits nonzero
  on any failing or missing gate.
- Seeds and the key-splitting scheme, backend, hardware, precision and library versions.
- The `inputs` block, listing every tracked file of the feature's source and tests (`git ls-files <paths>`: a hand-picked list
  misses a module), the entry point, the dependency manifest (`pyproject.toml` or `Project.toml`) and the lockfile: the `sha256` of every file the checks depend on (source, tests, `plan.md`, the lockfile, and any
  fixtures or data, ignored or not), plus the hash and name of every file in each data directory. `plan.md` is final before
  Step 8. Reports, CI files and docs are not inputs.

Write the block with the script instead of by hand, and check it the same way. A data directory is recorded as the hash
and name of every file under it, so a regenerated fixture is caught. A rerun (Step 9 changes, a fix) appends a fresh
block; the last one counts.

```bash
python3 <skill-dir>/scripts/validation_inputs.py write [--data-dir data/fixtures ...] src/model.py tests/test_model.py \
    docs/features/<feature>/plan.md uv.lock >> docs/features/<feature>/validation.md
python3 <skill-dir>/scripts/validation_inputs.py check docs/features/<feature>/validation.md
```

`check` exits nonzero when the status is not `pass`, a recorded file is missing or changed, or a data directory's file
list differs. Run from the repository root, or pass `--root`.

## When `deploy` finds the record stale

A failed check is not a Step 4 gate. Set `status: pending` and `progress: step 7 done` in `validation.md`, tell the user
which line failed, and run `build` (or `full`): it re-enters at Step 8 and reruns every check, then rewrites the block.
Do this only if the user wanted the stale record revalidated; otherwise report and stop.
