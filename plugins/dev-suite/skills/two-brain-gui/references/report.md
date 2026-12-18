# Clean up and report

Close only the terminal this session started, unless the user wants to keep it open in the GUI:

```bash
t=$(hc get "tb-codex-$HC_TERMINAL_ID" --json 2>/dev/null | jq -r --arg me "$HC_TERMINAL_ID" \
  'select(.parent == $me and .labels.owner == "two-brain-gui") | .address')
[ -n "$t" ] && hc kill "$t" >/dev/null && hc rm "$t" >/dev/null
```

The name alone does not prove ownership; the filter also requires this session as parent and the skill's label.

Never `hc server stop` or `restart`.

Then remove the review worktree with the second block in [references/review-worktree.md](review-worktree.md), unless the user wants to inspect it. `$RUN` goes with it, so put anything worth keeping in the report first.

```text
[two-brain-gui] <mode> of <target> (BASE..HEAD or staged)
Auditor: codex <answered | failed>
## Codex Code Review
<findings with verdicts>
## Result
confirmed and fixed: N · rejected: N (reasons) · unverified: N
Rounds: <r> of <limit>; ended: clean | limit | no reply | tree check failed; open: <findings or none>
Tests: <command, exit code>   Review worktree: <REVIEW> (removed | kept)
Secrets: excluded from the diff and prompt only; read-only does not confine reading, so the auditor could open other files on this machine
```

If Codex failed or was skipped, say so. Never write a review section for a model that did not answer, and never stand in for it yourself without labelling the section `[Claude Fallback]`.
