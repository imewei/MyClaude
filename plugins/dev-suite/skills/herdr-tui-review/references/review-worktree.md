# Review worktree

The auditors review a detached git worktree under `.claude/worktrees/`, never your checkout and never a folder outside the repository. Both blocks write `.git/worktrees`, which the Bash sandbox, if one is active, makes read-only: run them outside it through the normal permission prompt.

## Create (once per task, at BASE)

The first line makes git ignore `.claude/worktrees/` through `.git/info/exclude` when the repository does not already, so the worktree never shows up in `git status`. The worktree and its private `.run/` folder are the only things this skill creates.

```bash
BASE=<base sha>
git check-ignore -q .claude/worktrees/x || echo '/.claude/worktrees/' >> "$(git rev-parse --git-path info/exclude)"
REVIEW="$(git rev-parse --show-toplevel)/.claude/worktrees/herdr-tui-review-$(date +%Y%m%d-%H%M%S)"
git worktree add --detach "$REVIEW" "$BASE" && umask 077 && mkdir "$REVIEW/.run" && echo "$REVIEW"
```

## Remove (end of the task, unless the user wants to inspect it)

`$RUN` is inside the worktree and goes with it.

```bash
git worktree remove --force "<review worktree>" && git worktree prune
```
