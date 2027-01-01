# plan.md and validation.md

Read this file before writing either one. Both live in `docs/features/<feature-name>/` (or the repository's existing
docs location).

## plan.md

Contents: the resolved action, framework, stack, mode, methodology and deployment; the Step 4 agent and the gate
attempt counts (a resumed session cannot recover these elsewhere); model, assumptions, regime of validity, ADRs; and a
**check table**, one row per check. Once Step 4 starts, adding checks is fine; replacing a reference or relaxing a
criterion needs the user's approval.

```markdown
| id | reference (independent oracle) | quantity, norm | dtype | atol / rtol | seed | domain |
|----|--------------------------------|----------------|-------|-------------|------|--------|
```

Start the file with `progress: step 3 done` (or `step 6 skipped (no inference pipeline)`) and update it after every
step through Step 7, so a resumed or compacted session knows where to continue. From Step 8 on, `plan.md` is hashed and
final: keep the `progress:` line in `validation.md` instead.

## validation.md

Starts with these three lines, then the evidence. Write exactly one `status:` line; `check` rejects a second one.

```yaml
status: pending        # pending until Step 8 finishes and every blocking review finding is resolved, then pass
commit: <sha>          # HEAD when the checks ran, plus `uncommitted` if the tree was dirty (the sha alone does not cover it)
progress: step 8 done  # from Step 8 on this line counts; plan.md's is frozen
```

- For each check: the observed value, the threshold and the verdict.
- One entry point that runs every check, including the two-run comparison, in the locked environment, and exits nonzero
  on any failing or missing gate.
- Seeds and the key-splitting scheme, backend, hardware, precision and library versions.
- The `inputs` block (written by the script below): the `sha256` of every file the checks depend on, meaning every
  source and test file (`git ls-files -co --exclude-standard <paths>`, which includes files not yet committed; a
  hand-picked list misses a module), the entry point, the dependency manifest (`pyproject.toml` or `Project.toml`), the
  lockfile, `plan.md` and any fixtures or data, ignored or not. Each data directory is recorded as the hash and name of
  every file under it. Reports, CI files and docs are not inputs.

```bash
python3 <skill-dir>/scripts/validation_inputs.py write --data-dir tests [--data-dir data/fixtures ...] \
    $(git ls-files -co --exclude-standard src) <entry point> pyproject.toml uv.lock \
    docs/features/<feature>/plan.md \
    >> docs/features/<feature>/validation.md
python3 <skill-dir>/scripts/validation_inputs.py check docs/features/<feature>/validation.md
```

A file list cannot notice a file that did not exist yet. Pass the test directory, and any source directory whose files are loaded
by discovery (plugins, `conftest.py`, Julia `include` globs), with `--data-dir` too, so that an added file makes the record stale.

A rerun (Step 9 changes, a fix) appends a fresh block; the last one counts. `check` fails closed: it prints a problem
and exits 1 for a status other than `pass`, an unreadable or malformed block, a block that lists no files, a recorded
file that is missing, changed or outside the root, and a data file added, removed or changed. Run it from the
repository root: `--root` only moves where the recorded paths resolve, not the `validation.md` argument.

## When `deploy` finds the record stale

A failed check is not a Step 4 gate. Set `status: pending` and `progress: step 7 done` in `validation.md`, tell the user
which line failed, and run `build` (or `full`): it re-enters at Step 8 and reruns every check, then appends a fresh
block. Do this only if the user wanted the stale record revalidated; otherwise report and stop.
