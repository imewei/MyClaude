# Merge conflicts

Tested with Git 2.43. The step list is in [SKILL.md](../SKILL.md); this file covers reading, the hard file types, and
checking the result.

## Turn on first

```bash
git config --global merge.conflictStyle zdiff3   # show the common ancestor (Git 2.35+)
git config --global rerere.enabled true          # remember resolutions
```

These edit the user's global config, so ask first, or pass them per command: `git -c merge.conflictStyle=zdiff3 merge x`.

## One conflict from start to finish

Runs in a throwaway directory:

```bash
# conflict-demo.sh
set -e
cd "$(mktemp -d)"
git init -q -b main . && git config user.name demo && git config user.email demo@example.invalid
git config commit.gpgsign false && git config merge.conflictStyle zdiff3

printf 'def fetch(url):\n    return get(url, timeout=5)\n' > client.py
git add client.py && git commit -qm "add client"
git switch -qc feature
printf 'def fetch(url):\n    return get(url, timeout=5, retries=3)\n' > client.py
git commit -qam "retry transient failures"
git switch -q main
printf 'def fetch(url):\n    return get(url, timeout=30)\n' > client.py
git commit -qam "raise timeout for slow reports"

git switch -q feature
git rebase main || true
cat client.py
git diff :1:client.py :2:client.py   # base -> ours   (main, during a rebase)
git diff :1:client.py :3:client.py   # base -> theirs (your commit)

printf 'def fetch(url):\n    return get(url, timeout=30, retries=3)\n' > client.py
git diff --check
git add client.py
GIT_EDITOR=true git rebase --continue
git range-diff --creation-factor=90 main ORIG_HEAD HEAD   # old commits against rebased ones
```

The file during the conflict (`abc1234` stands for your commit):

```text
<<<<<<< HEAD
    return get(url, timeout=30)
||||||| parent of abc1234 (retry transient failures)
    return get(url, timeout=5)
=======
    return get(url, timeout=5, retries=3)
>>>>>>> abc1234 (retry transient failures)
```

The middle block is what decides it: one side changed the timeout, the other added retries, so both survive. With the
default two-way style, `timeout=5` against `timeout=30` looks like a second disagreement. If both sides changed the
same value differently, the intents collide: ask the user.

## Ours and theirs

| Operation | ours (`HEAD`, stage 2) | theirs (stage 3) |
|-----------|------------------------|------------------|
| `merge X` | current branch | X |
| `rebase X` | X plus commits already replayed | your commit being replayed |
| `cherry-pick C`, `revert C` | current branch | C, or the undo of C |
| `stash pop` | current branch | the stash |

A rebase swaps them because it checks out the target and replays your commits onto it, so "current" is the target.
Stage 1 is the common ancestor: `git show :1:path`, `:2:path`, `:3:path`.

`-X ours` and `-X theirs` pick a side for every conflicting hunk without showing it. `-s ours` is different again: it
records a merge and discards the other branch's changes entirely.

## Finding the intent

- `git log --merge -p -- path` lists the commits from both sides that touched the file. During a rebase or cherry-pick
  this needs Git 2.45+; earlier use `git log -p HEAD...REBASE_HEAD -- path` (or `...CHERRY_PICK_HEAD`).
- A side that renamed or removed something also implies changes to lines that did not conflict. Search for the old name.
- A botched resolution can be redone before committing: `git checkout --conflict=zdiff3 -- path` rebuilds the markers,
  even after `git add`.

## rerere

With `rerere.enabled`, Git stores each resolution under `.git/rr-cache` and replays it when the same conflict returns
(repeated rebases of a long branch). The file is rewritten but left unstaged, so review it before `git add`
(`rerere.autoUpdate` would stage it unread). A wrong resolution replays too: run `git rerere forget path` while the
conflict is open, then `git checkout --conflict=zdiff3 -- path` and resolve again. The cache is local, not pushed.

## Lockfiles and generated files

Do not hand-merge them: a merged lockfile can parse and still describe a dependency set no resolver produced. Resolve
the source (manifest, schema, template), take the target branch's copy of the output, and regenerate:

```bash
git checkout origin/main -- uv.lock && uv lock && git add pyproject.toml uv.lock
```

Naming the branch avoids the ours/theirs swap. The same pattern, with the matching command:

| File | Regenerate |
|------|------------|
| `package-lock.json` | `npm install --package-lock-only` |
| `pnpm-lock.yaml` | `pnpm install --lockfile-only` |
| `Cargo.lock` | `cargo metadata --format-version 1 >/dev/null` (`cargo generate-lockfile` would upgrade everything) |
| `Manifest.toml` (Julia) | `julia --project -e 'using Pkg; Pkg.resolve()'` |
| `go.sum` | `go mod tidy` |

Deliberate upgrades made only in your branch's lockfile are lost this way; repeat them (`uv lock --upgrade-package x`).

## Renames, deletions, binary files

- Git infers renames from similarity (50% by default). A file renamed and heavily rewritten shows up as
  modify/delete. Retry with `git merge -X find-renames=30` (same flag for rebase), or move the edit to the new file by
  hand. Committing a move separately from its edits prevents this.
- Modify/delete: decide whether the file should exist, then `git add path` or `git rm path`. No markers appear.
- Binary files get no markers and the working copy holds ours. Extract both and compare with a tool that reads the
  format, then pick one or rebuild it. Here choosing a side is the resolution, so say which one and why:

```bash
git show :2:logo.png > /tmp/ours.png && git show :3:logo.png > /tmp/theirs.png
git checkout --theirs -- logo.png && git add logo.png
```

## Aborting

- `merge --abort`, `rebase --abort` and `cherry-pick --abort` return to the starting commit. Start with a clean tree:
  `merge --abort` cannot always restore uncommitted changes that predate the merge.
- `rebase --quit` is not abort: it forgets the rebase and leaves `HEAD` where it stopped.
- `rebase --skip` drops your whole commit.
- After a finished rebase that went wrong, the old tip is in `git reflog show <branch>`. Inspect it with
  `git switch -c rescue '<branch>@{1}'` before considering any reset.

## Checking the result

A clean merge can still be wrong: one side renames a function, the other adds a call to the old name, and no line
conflicts. Run the build and tests on the combined tree, not on either branch.

```bash
git diff --check HEAD                           # leftover markers, staged or not
git show --remerge-diff HEAD                    # merge commit: what was changed by hand (Git 2.36+)
git range-diff origin/main 'feature@{1}' HEAD   # after rebase: did each commit keep its change?
```

In `range-diff`, `=` means unchanged, `!` changed (read it), `<` old only, `>` new only. A small commit that changed much
during resolution shows as a `<` and `>` pair instead of `!`; raise `--creation-factor` to see its diff.

## Preventing conflicts

- Integrate often and keep branches short-lived.
- Ask which files would conflict without touching the tree: `git merge-tree --write-tree --name-only HEAD origin/main`
  (Git 2.38+, exit code 1 on conflicts).
- Land reformatting and mass renames as their own commit, at a quiet time. List the commit in
  `.git-blame-ignore-revs` so blame stays useful (locally: `git config blame.ignoreRevsFile .git-blame-ignore-revs`).
- Commit `* text=auto eol=lf` in `.gitattributes` to stop line-ending conflicts.
- Split files that everyone appends to (registries, changelogs) into one file per entry.
