# Dispatch templates

Build each reviewer's prompt file `$RUN/<agent>.md` as **Common block + Lens + one Mode block**, with every `<...>` filled in. The lens is the same for every reviewer, so each one reviews the whole change independently. Omit a line that has no value (no spec, no plan) instead of inventing one.

The start and end markers are spelled out in words on purpose: the prompt is echoed on the reviewer's screen, so a literal marker there would look like a reply. `<n>` is 1 in the first prompt to a terminal and goes up by one for each follow-up, so an old reply cannot pass for a new one.

## Common block

```text
You are auditing a frozen change. Work strictly READ-ONLY: do not edit, create or delete files,
do not run git commands that change state, do not run tests or builds, and do not start subagents.
Do not create worktrees or threads, do not message other threads, and do not use web or MCP tools.
If you cannot run commands, read the files below directly. Stay inside the review worktree. Do not open, search or quote secret files, in any letter case: .env*, *.env, secrets/,
secrets.{yaml,yml,toml,json,ini}, *credential*, .netrc, id_rsa*, id_ed25519*, *.pem, *.key, *.p12, *.pfx.

Review worktree: <REVIEW>   (a detached checkout of BASE plus the diff; run files are in its .run folder)
Diff under review: <RUN>/review.diff   (BASE <base sha>)
Spec: <path>
Plan: <path>
Test log: <RUN>/test.log

Start your reply with one line holding the words BEGIN, FINDINGS and the number <n>, joined by underscores.
Report at most 10 findings, most severe first, one line each:
[SEVERITY: CRITICAL|HIGH|MEDIUM|LOW] file:line — discrepancy — reproduction/proof or proposed fix
Report only what you can point to in the code. If you find nothing, say so and list what you checked.
End your reply with one line holding the words END, FINDINGS and the number <n>, joined by underscores.
```

## Lens (every reviewer)

```text
You review the whole change on your own; assume no one else is looking at any part of it.
Cover correctness: algorithmic and numerical accuracy (precision, dtype, stability, seeds, units),
boundary conditions, failure modes and error handling, regression risk, and missing test coverage.
Cover structure and contracts: type and state invariants, illegal states, API and interface
contracts, callers and cross-module boundaries, configuration and environment assumptions,
plan-to-code parity, and dead or unowned state.
```

## Mode A: Review

```text
Review the diff and the code it touches against the spec and plan.
```

## Mode B: Verify

```text
For each requirement below, answer MET, NOT MET or CANNOT TELL with file:line evidence and the
test that proves it, or state that no test does. Then report findings in the format above.
<numbered requirements>
```

## Mode C: Debug

```text
Symptom: <what fails>
Command: <command>    Log: <RUN>/failure.log
Already tried: <attempts and results>
Rank up to 3 root-cause hypotheses. For each give file:line evidence, the observation that would
disprove it, and a minimal reproduction. Trace execution paths and state mutations, and also
module boundaries, contracts, configuration and callers.
```

For Cross-analysis without a failure, replace the Symptom lines with the question and its evidence, and ask for a position, the evidence for it, and what would change it.

## Template D: Cross-examination (one pass)

Send to every reviewer that did not make the claim.

```text
Another reviewer claims: "<finding, verbatim>"
Try to refute it from the code. Start your reply with one line holding the words BEGIN,
FINDINGS and the number <n>, joined by underscores. Answer CONFIRMED, REFUTED or UNCERTAIN with file:line evidence.
End your reply with one line holding the words END, FINDINGS and the number <n>, joined by underscores.
```

## Template E: Re-review (round 2 and later)

Sent to a reviewer that already has the common block and the lens. A fresh reviewer, replacing a lost or full one, gets the common block, lens and mode block instead.

```text
The change was updated after your last reply. The same rules apply: strictly READ-ONLY.
Read <RUN>/review.diff and <RUN>/test.log again; both were rewritten.
Fixed since then: <one line per fix, or "nothing">
Rejected, with the reason: <one line per rejected finding, or "nothing">
Still failing: <command and <RUN>/failure.log, or "nothing">
Check that each fix works and broke nothing, and look for bugs that remain. If something is still
failing, give up to 3 new root-cause hypotheses; already tried: <attempts and results>.
Do not repeat a rejected finding without new evidence. Use the same one-line findings format.
Start your reply with one line holding the words BEGIN, FINDINGS and the number <n>, joined by underscores.
End your reply with one line holding the words END, FINDINGS and the number <n>, joined by underscores.
```
