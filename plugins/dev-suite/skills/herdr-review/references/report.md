# Clean up and report

Close only the terminals this session started, unless the user wants to keep them open in the GUI:

```bash
for a in codex agy omp; do
  t=$(hc get "hr-$a-$HC_TERMINAL_ID" --json 2>/dev/null | jq -r --arg me "$HC_TERMINAL_ID" \
    'select(.parent == $me and .labels.owner == "herdr-review") | .address')
  [ -n "$t" ] && hc kill "$t" >/dev/null && hc rm "$t" >/dev/null
done
```

The name alone does not prove ownership; the filter also requires this session as parent and the skill's label. Never `hc server stop` or `restart`.

Then remove the review worktree with the second block in [review-worktree.md](review-worktree.md), unless the user wants to inspect it. `$RUN` goes with it, so put anything worth keeping in the report first.

```text
[herdr-review] <mode> of <target> (BASE..HEAD or staged)
Roster: claude (lead) + codex [+ agy] [+ omp]
Reviewers: codex <answered | failed>; <agy ...>; <omp ...>
## Codex Review
<findings with verdicts>
## <Agy | OMP> Review   (one section per extra reviewer that answered)
<findings with verdicts>
## Result
confirmed and fixed: N · rejected: N (reasons) · unverified: N
Rounds: <r> of <limit>; ended: clean | limit | no reply | tree check failed; open: <findings or none>
Lead pass: <skills used | adopted | missing>
Tests: <command, exit code>   Review worktree: <REVIEW> (removed | kept)
Not enforced: <launch restrictions that could not be applied, or none>
Secrets: excluded from the diff and prompt only; read-only does not confine reading, so the reviewers could open other files on this machine
```

If a reviewer failed or was skipped, say so. Never write a review section for a model that did not answer, and never stand in for it yourself without labelling the section `[Claude Fallback]`.
