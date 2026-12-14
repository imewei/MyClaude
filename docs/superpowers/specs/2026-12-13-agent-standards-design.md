# Agent standards package: design

Date: 2026-12-13. Status: approved; amended after cross-model review (see the last section).

## Intent

Bring `scientific-agent-standards` (1.0.0-rc.3, currently at
`~/Downloads/scientific-agent-standards`) into the MyClaude repository as a package that is
independent of the three plugins. People who use it must be able to do either of two things,
at both the user level and the project level:

- add the standards to instruction files they already have, keeping their own content, or
- create those files fresh when they do not exist.

The package must come with installation and setup instructions detailed enough to follow
without reading the code.

Why: the package today replaces user-level files outright and leaves project-level setup as a
manual copy. Anyone with an existing `CLAUDE.md` or `AGENTS.md` has to merge by hand, and
nothing tracks which version they installed.

## Goals

1. The package lives in MyClaude, outside `plugins/`, with its own version and environment.
2. One installer covers user level and project level, for Claude Code, Codex, Antigravity and
   (on request) OMP.
3. Installing into an existing file changes only a marked block. Content outside the block is
   byte-for-byte unchanged, except that a file with no trailing newline gains one.
4. Installing where no file exists creates the file with only the block.
5. Update, remove and rollback work the same way on every tool. Rerunning an install changes
   nothing.
6. One documentation page takes a new user from clone to a verified install, and covers
   update, removal, rollback and troubleshooting.

## Non-goals

- Making the standards a plugin, skill, command or hook, or registering anything in
  `plugin.json` or `marketplace.json`.
- Changing any rule text in `policies/`, `profiles/` or `user/`.
- Merging `adapters/claude-settings.json` into a `settings.json` automatically. The docs
  describe the manual merge.
- Running the installer against the maintainer's own home directory as part of this work.
- Closing the package's open release criteria (Julia probes, loading tests on each tool).
- Applying a project profile to the MyClaude repository itself.
- Bumping the plugin version (4.1.0) or the package version (1.0.0-rc.3).

## Anti-goals

- An install that loses or rewrites a user's own instructions.
- A second copy of the rules that can drift from the sources.
- JAX or Julia test dependencies becoming required to run MyClaude's own test suite.

## Constraints

- `ruff check .` runs over the whole repository in CI, so the package's Python must pass
  MyClaude's ruff configuration (six findings today: five unused `noqa`, one
  `subprocess.run` without `check`).
- MyClaude's `pytest` uses `testpaths = ["tools/tests"]`; the package has its own
  `pyproject.toml` (Python 3.12+, pinned JAX, Diffrax, Equinox) and `uv.lock`.
- Codex and Antigravity have no import syntax, so they need the full rule text in the file.
  Claude Code supports `@` imports.
- The validator already fails on generated files that differ from their sources and on stray
  files; that check must keep passing.
- The standard library only, as now.

## Approaches

1. **Managed block (chosen).** The installer writes the rules between two marker lines in the
   target file and leaves the rest alone; a missing file is created with only the block.
   Update replaces the block, remove deletes it. Same behaviour on every tool. Most code.
2. **Separate file plus one import line.** Smallest change, but only Claude Code has imports,
   so Codex and Antigravity would still need approach 1 or a manual paste.
3. **Vendor unchanged and document a manual merge.** No code, but merges are manual, nothing
   records the installed version, and every update is another paste.

Chosen: 1, by the user, because it is the only one with the same add, update and remove
behaviour on every tool.

## Design

### Location and layout

`agent-standards/` at the repository root, holding the package as it is now (`policies/`,
`profiles/`, `user/`, `adapters/`, `generated/`, `scripts/`, `tests/`, `README.md`,
`CHANGELOG.md`, `EVIDENCE.md`, `VERSION`, `pyproject.toml`, `uv.lock`). `__pycache__` is not
copied. The package is covered by the repository's existing licence.

### The block

```text
<!-- agent-standards:begin user 1.0.0-rc.3 -->
...content...
<!-- agent-standards:end -->
```

- The begin marker carries the scope (`user`, or the profile name for project files) and the
  version, so a dry run can say "installed 1.0.0-rc.2, would update to 1.0.0-rc.3".
- A new block is appended directly after the end of an existing file. If the file does not
  end with a newline, one is added first so the marker starts a line.
- An existing block is replaced in place, so its position in the file is kept.
- Malformed markers (a begin without an end, an end without a begin, or two blocks) are an
  error reported in preflight; nothing is written.
- Remove deletes the block and nothing outside it, so it can never take a character the user
  wrote. A file that had no trailing newline keeps the one that was added. A file left empty by removal
  is deleted only if the installer created it; otherwise it is left empty.

### What goes in each block

| Level | File | Block content |
|---|---|---|
| User | `~/.config/agent-standards/AGENTS.md` | No block: the installer owns this file and writes it whole |
| User | `~/.claude/CLAUDE.md` | The `@~/.config/agent-standards/AGENTS.md` import and the Claude adapter lines |
| User | `~/.codex/AGENTS.md` (or `$CODEX_HOME`) | Full user-level text with the Codex adapter |
| User | `~/.gemini/AGENTS.md` | Full user-level text with the Antigravity adapter |
| User | `~/.omp/agent/AGENTS.md` | Full user-level text; installed only with `--include-omp`, always checked by remove |
| Project | `<repo>/AGENTS.md` | Full generated text for the chosen profile |
| Project | `<repo>/CLAUDE.md` | `@AGENTS.md` and the Claude project adapter lines |

Block content is exactly what `generate_templates.py` renders today, so there is still one
source for every rule.

### Command line

One script, `agent-standards/scripts/install.py`, replacing `install_user_level.py`:

```bash
python scripts/install.py user                                   # dry run
python scripts/install.py user --apply [--only claude,codex] [--include-omp]
python scripts/install.py project <repo> --profile python-jax    # dry run
python scripts/install.py project <repo> --profile python-jax --apply
python scripts/install.py user --remove --apply                  # take the blocks out
python scripts/install.py project <repo> --remove --apply
python scripts/install.py rollback <stamp>                       # undo one run
```

- Dry run is the default and prints, per file: create, add block, update block
  (old version to new), unchanged, or remove.
- `--profile` is one of `julia-sciml`, `python-jax`, `mixed-julia-jax` and is required for a
  project install. Installing a different profile over an existing block replaces it and says
  so.
- The existing safety behaviour is kept: preflight before any write, verified backups,
  atomic replacement, read-back check, rollback of the whole run on failure, an install
  record, and `rollback` that leaves alone any file edited since.
- Install records stay in `~/.config/agent-standards/installs/` for both levels; a project
  record stores the repository's absolute path.
- Existing blocking findings stay: a non-empty Codex `AGENTS.override.md`, and a destination
  that is a symlink, unless `--force`.
- Existing warnings about other rule files that load alongside stay. The "holds personal
  content, moves to backup" warning goes away, because personal content is now kept.
- **Earlier installs without markers.** A file that is byte-identical to what the current
  version renders for that destination is converted: its content becomes the block. Any other
  file is treated as the user's own content and the block is appended; nothing is ever
  wrapped, so personal lines can never end up inside a block. If such a file contains a
  standards line outside a block, whether or not the file also has a block (a `Policy: agent-standards-user` or
  `Policy: scientific-agent-standards` line, or the `@~/.config/agent-standards/AGENTS.md`
  import), preflight warns that an older copy is present and must be removed by hand, and the
  docs explain how. This covers older versions, edited files and hand-copied project files.
- **Backups** go to `~/.config/agent-standards/backups/<stamp>/` for both levels, not beside
  the target, so a project install leaves no stray files in the repository. The install
  record stores each backup's path.
- **Size check.** Preflight warns (it does not block) when the whole file after the change
  would exceed the tool's limit: 24,000 bytes for an Antigravity file, 32,768 bytes for a Codex
  file, and the lower of the two for a project `AGENTS.md`, which both tools read. The
  warning says the rules at the end of the file may be cut off.

### Tests

- `tests/test_install.py` is rewritten for the block behaviour: create when missing, add to
  an existing file with the outside content unchanged, update in place, idempotent rerun,
  remove, malformed markers, an identical old install converted, a differing old install
  left alone with a warning, backups outside the target folder, the size warning, project
  install for each profile, and the kept safety cases (override, symlink, mid-run failure, rollback).
- `tests/test_validator.py` and the JAX and Julia probes are unchanged.

### Fitting into MyClaude

- **Lint:** the package's Python passes `ruff check .` under the root configuration.
- **CI:** the `test` job gains one step that runs the installer and validator tests and the
  validator script from the root environment. They need only pytest. The JAX and Julia probes
  run only from the package's own locked environment and are not part of MyClaude's CI.
- **`make verify`:** runs the same installer and validator tests.
- **Versioning:** the package keeps its own `VERSION`; none of MyClaude's version checks
  read it.
- **Graph:** `agent-standards/` is not added to the graphify index.

### Documentation

- `docs/guides/agent-standards.rst`, linked from `docs/index.rst`: what the package is and
  how it relates to the plugins; prerequisites; user-level install; project-level install
  with profile choice; what each file looks like after install; verifying that each tool
  loaded the rules (the canary line, and the checks in `tests/agent-loading/`); the manual
  `settings.json` merge; update, remove and rollback; how the user and project layers
  combine; troubleshooting (override file, symlink, malformed markers, size limits).
- `agent-standards/README.md` updated for the new script and block behaviour.
- A short section in the root `README.md` and an entry in `CHANGELOG.md` and
  `docs/changelog.rst`.

## Left to the builder

- Function and module structure inside `install.py`.
- Exact wording of dry-run output and error messages.
- Whether the CI step is a new step or folded into the existing test step.
- The order of sections in the documentation page.

## Calls made without asking

- Location `agent-standards/`, and the script renamed to `install.py` with `user`, `project`
  and `rollback` subcommands.
- The old replace-the-whole-file mode is dropped in favour of the block for every file except
  the canonical one the installer owns.
- New blocks are appended to the end of the file.
- `settings.json` merging stays manual.
- JAX and Julia probes stay out of MyClaude's CI.
- The installer is not run against the maintainer's home directory in this work.
- From the reviewer's questions: an old install is converted only when identical to the
  current render, otherwise the block is appended and a warning asks for manual cleanup;
  backups move under `~/.config/agent-standards/backups/`; oversize files get a warning, not
  a block.

## Amended after cross-model review (2026-12-13)

- There is no blank line before a new block, and remove deletes only the block. Any rule that
  removes a separator can also remove a newline the user typed later, and cannot tell the
  two apart.
- The "older copy" warning also fires when the file already has a block.
- A project `AGENTS.md` is checked against the lower size limit (24,000 bytes).
- Rollback leaves alone a file the user deleted after the install, as well as one they
  edited, and compares bytes, so line endings are never rewritten.
- A failure while writing the install record rolls the run back, and so does a file that
  changed between the dry-run check and the write.
- `--remove` without `--only` also covers the OMP file.
- A rollback that had to leave some files alone can be run again once they are sorted out.
