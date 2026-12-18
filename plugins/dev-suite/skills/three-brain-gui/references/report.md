# Clean up and report

Close only the two terminals this session started, unless the user wants to keep them open in the GUI:

```bash
for a in codex agy; do
  t=$(hc get "tb-$a-$HC_TERMINAL_ID" --json 2>/dev/null | jq -r --arg me "$HC_TERMINAL_ID" \
    'select(.parent == $me and .labels.owner == "three-brain-gui") | .address')
  [ -n "$t" ] && hc kill "$t" >/dev/null && hc rm "$t" >/dev/null
done
```

The name alone does not prove ownership; the filter also requires this session as parent and the skill's label.

Never `hc server stop` or `restart`.

Then remove the review worktree with the second block in [references/review-worktree.md](review-worktree.md), unless the user wants to inspect it. `$RUN` goes with it, so put anything worth keeping in the report first.

```text
[three-brain-gui] <mode> of <target> (BASE..HEAD or staged)
Auditors: codex <answered | failed>; agy <answered | failed>
## Codex Code Review
<findings with verdicts>
## Antigravity Code Review
<findings with verdicts>
## Result
confirmed and fixed: N · rejected: N (reasons) · unverified: N
Rounds: <r> of <limit>; ended: clean | limit | no reply | tree check failed; open: <findings or none>
Tests: <command, exit code>   Review worktree: <REVIEW> (removed | kept)
Secrets: excluded from the diff and prompt only; read-only does not confine reading, so the auditors could open other files on this machine
```

If an auditor failed or was skipped, say so. Never write a review section for a model that did not answer, and never stand in for it yourself without labelling the section `[Claude Fallback]`.
