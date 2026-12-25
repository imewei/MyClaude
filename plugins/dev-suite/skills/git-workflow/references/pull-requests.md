# Keeping pull requests current and stacking them

Pushing, and above all force-pushing, needs the user's authorization. Finishing and merging a branch belongs to
`git-branch`.

## Keeping a branch current

| Situation | Do |
|-----------|----|
| Nobody else has the branch, not yet reviewed | `git fetch && git rebase origin/main` |
| Others commit to it, or a review is in progress | `git fetch && git merge origin/main` (history and review anchors stay) |
| Only the PR needs updating | `gh pr update-branch` (merge) or `--rebase`; needs a recent `gh` (2.45 lacks it) |

After a rebase, push with `git push --force-with-lease --force-if-includes`. A lease alone passes if a background
`fetch` (editors do this) has already updated the tracking ref, even though you never integrated those commits;
`--force-if-includes` (Git 2.30+) closes that hole.

## Stacked pull requests

Split a large change into dependent branches, each with its own PR whose base is the branch below. Worth it when the
layers are reviewable alone; not worth it for two small commits. All branches must be in the same repository.

With plain Git, rebasing the top branch moves every branch underneath when asked to (Git 2.38+):

```bash
git switch part-3
git rebase --update-refs origin/main            # or: git config rebase.updateRefs true
git push --force-with-lease --atomic origin part-1 part-2 part-3
gh pr create --base part-1 --head part-2 --fill # PR for the second layer
```

`--update-refs` moves only local branches that point at commits being rebased. A branch that is checked out in another
worktree is left alone, and so is a lower branch that gained commits the top branch lacks: rebase the upper branch onto
it first.

When the bottom PR is squash-merged, its original commits still sit under the next branch and would be replayed as
conflicts. Cut them off by naming the old base. Record it before deleting that branch:

```bash
git fetch origin
git rebase --update-refs --onto origin/main part-1 part-3   # replays only what is above part-1
gh pr edit part-2 --base main
```

GitHub also has native stacked pull requests (generally available since October 2026 on github.com), managed with
`gh extension install github/gh-stack`: `gh stack init`, `add`, `submit` (push and open PRs), `sync` (fetch, rebase,
push), `merge`. `init` turns on `rerere`; `sync` and `submit` push, so they need the same authorization. It is newer
than most repositories' habits: use it when the project already does, otherwise the commands above.
