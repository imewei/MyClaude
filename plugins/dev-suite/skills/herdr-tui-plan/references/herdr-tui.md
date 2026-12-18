# Herdr TUI notes

Read before the first `herdr` command. Source: https://herdr.dev/tui/docs/cli-reference/ (0.9.5); the installed version wins, so check `herdr --help` if a command is rejected. Never run bare `herdr` (it launches the TUI) and never `herdr server stop`. Only the lead session runs `herdr` commands: do not delegate them to subagents, because `--current` resolves against the calling pane.

`scripts/transport-herdr.sh` runs these for you; you read them to follow what happened or to recover.

| Step | Command |
|---|---|
| List agents | `herdr agent list` |
| New pane | `herdr pane split --current --direction right --cwd "<worktree>" --no-focus` |
| Start agent | `herdr agent start <name> --kind codex\|agy\|omp --pane <id> -- <read-only flags>` |
| Prompt | `herdr agent prompt <name> "<text>"` |
| Wait | `herdr agent wait <name> --timeout 600000` |
| Read reply | `herdr agent read <name> --source recent-unwrapped --lines 400` |
| Close own pane | `herdr pane close <id>` |

## Preflight

Check only the reviewers in the roster:

```bash
command -v codex; command -v agy; command -v omp
codex --help | grep -c -- --no-daemon   # 0: this Codex is too old for the launch line
herdr integration status
```

- A missing CLI is often a `module load` or PATH setup that a new pane also needs. Say so and stop for that reviewer.
- If the OMP or `agy` integration is missing, ask the user to run `herdr integration install omp` or `herdr integration install antigravity-cli` once on the cluster.
- If Codex's sandbox fails to start (possible on older cluster kernels), do not switch to `danger-full-access`: tell the user and ask.
- Panes this run starts are recorded in `$(git rev-parse --git-dir)/herdr-flow-panes` (host, socket, lead pane, pane, kind, name). `herdr-flow.sh clean` closes them; a line that is not yours belongs to another login node, Herdr server or lead session and is left alone.
- A settled agent is not a finished review: `herdr-flow.sh collect` is the only judge.
