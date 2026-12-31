---
name: git-workflow
disable-model-invocation: true
description: Master advanced Git workflows for collaborative development. Covers interactive rebasing, cherry-picking, bisecting for bug discovery, and managing pull requests. Use when resolving merge conflicts, setting up branching strategies, or managing complex Git history.
---

# Git & Workflow Management

## Expert Agent

For Git branching strategies, history management, and collaborative workflows, delegate to:

- **`automation-engineer`**: Enforces branching strategies (trunk-based, GitFlow) and optimizes Git collaboration.
  - *Location*: `../../agents/automation-engineer.md`

Expert guide for maintaining a clean, navigable code history and optimizing collaboration.

## 1. History Management

- **Interactive Rebase**: Use `git rebase -i` to clean up commits, squash fixups, and reword messages before merging.
- **Cherry-Pick**: Selectively apply commits across branches for hotfixes or backports.
- **Atomic Commits**: Ensure each commit represents a single logical change with a descriptive message.

## 2. Advanced Discovery & Recovery

- **Git Bisect**: Use binary search to identify the exact commit that introduced a bug.
- **Reflog**: Recover lost commits or reset branches after accidental deletions.
- **Worktrees**: Work on multiple branches simultaneously without needing multiple clones.

## 3. Pull Request Best Practices

- [pull-requests.md](references/pull-requests.md): read when bringing a PR branch up to date or splitting work into stacked PRs.

- **Code Review**: Focus on logic, architecture, and maintainability. Use automated linting for style.
- **PR Structure**: Include a clear summary, test plan, and link to relevant issues.
- **Force Push**: Rewriting remote history needs the user's explicit authorization; never force-push on your own. When the user asks to update a rebased PR, use `git push --force-with-lease` to avoid overwriting others' work.

## 4. Git Performance & Scale

- **Parallel Operations**: Use `git fetch --jobs=n` and `git submodule update --jobs=n` for large repositories.
- **LFS**: Use Git Large File Storage for binary assets to keep the repository size manageable.

## 5. Resolving Merge Conflicts

- [merge-conflicts.md](references/merge-conflicts.md): read when a conflict is not obvious, involves a lockfile, generated file, rename or binary file, returns on every rebase, or when checking or preventing one.

1. **Inspect**: `git status` lists the conflicted files; `git diff` shows the conflicting hunks.
2. **Understand both sides**: `git log --merge -p -- <file>` shows the commits that touched the file on each side (during a rebase this needs Git 2.45+). During a rebase, "ours" is the branch you are rebasing onto and "theirs" is your own commit.
3. **Resolve**: edit each hunk so both intents survive. Never take one side wholesale (`--ours`, `--theirs`, `-X ours`); if the intents contradict, ask the user. Lockfiles, generated and binary files are the exception: see the reference.
4. **Check**: `git diff --check` finds leftover markers; then run the tests.
5. **Stage by name**: `git add <file>` for each resolved file, not `git add -A`.
6. **Continue**: `git merge --continue`, `git rebase --continue` or `git cherry-pick --continue`.
7. **Abort**: the same command with `--abort` returns to the state before it started.

## Commands Backed by This Skill

- **`/git-branch`**: full branch lifecycle, four actions. Run only when the user explicitly asks for it: `finish` commits, pushes, merges, and deletes branches, so never route to it from an advisory task.
  - `finish` (default) — commit, push, and merge (direct to main with no PR/MR open, or reviewed + rebased + merged via `gh`/`glab` if one is), then sync main and clean up.
  - `clean` — periodic sweep of merged/stale local and remote branches; previews and asks before deleting.
  - `rollback` — interactive reset/revert of a branch to a prior commit or tag; previews and asks before changing anything.
  - `worktree` — structured worktree management (`add`/`list`/`remove`/`prune`/`migrate`) with IDE integration.

## Checklist

- [ ] Verify branch naming follows the project's convention (e.g., `feature/`, `fix/`, `chore/`)
- [ ] Ensure commits are atomic with descriptive messages explaining the "why"
- [ ] Run `git rebase -i` to squash fixup commits before merging to main
- [ ] Confirm `--force-with-lease` is used instead of `--force` when updating rebased branches
- [ ] Check that `.gitignore` excludes build artifacts, secrets, and IDE-specific files
- [ ] Validate PR description includes summary, test plan, and linked issues
- [ ] Run `git bisect` to locate regression commits before applying fixes
- [ ] Track large or frequently changed binaries with LFS (GitHub warns at 50 MB and rejects files over 100 MB)
