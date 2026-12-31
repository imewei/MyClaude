# scientific-agent-standards

Versioned, test-backed instruction policy for coding agents working on Julia SciML and Python JAX scientific code. One source generates the rule text, and `scripts/install.py` adds it to your user-level and project-level `AGENTS.md` / `CLAUDE.md` files as a marked block that leaves your own content alone.

Step-by-step installation and setup: [`docs/guides/agent-standards.rst`](../docs/guides/agent-standards.rst).

Current version: see `VERSION` (1.0.0-rc.3). Not 1.0 yet; see "Release status" below.

## Layout

| Path | What it is |
|---|---|
| `policies/` | Shared rules for every profile: numerical integrity, scientific core, verification, agent governance |
| `profiles/` | Language rules: `julia-sciml`, `python-jax`, and `mixed-julia-jax` (cross-language rules only) |
| `adapters/claude.md` | Claude-specific lines appended after `@AGENTS.md` in each `CLAUDE.md` |
| `adapters/claude-settings.json` | Starter Claude Code permission rules for the riskiest git and GitHub operations (see Enforcement) |
| `generated/<profile>/` | Deployable `AGENTS.md` + `CLAUDE.md`. Never edit by hand |
| `user/` | User-level policy (`core.md`) and Claude, Codex, and Antigravity adapters |
| `scripts/` | `generate_templates.py`, `validate_templates.py`, `install.py` (user and project installer), `blocks.py` (the managed block) |
| `tests/jax/` | `test_jax_core.py` (needs only JAX) and `test_diffrax.py`: probes for JX rules |
| `tests/julia/` | `Project.toml`, `runtests.jl` (CPU), and `gpu.jl` (loaded only with a working CUDA device): probes for JL rules; the CPU probes pass against the committed `Manifest.toml` |
| `tests/fixtures/decay.toml` | One reference problem read by both the Julia and the JAX probes (MX-03) |
| `tests/test_install.py`, `tests/test_blocks.py`, `tests/test_validator.py` | Installer tests in a throwaway home directory and repository; managed-block tests; validator tests that each break a copy of the repository |
| `tests/agent-loading/` | Manual discovery, precedence, and compliance tests for each harness |
| `pyproject.toml`, `uv.lock` | Pinned Python environment that reproduces the recorded evidence |
| `EVIDENCE.md` | Rule → basis → exact reference → probe → status |

The mixed profile is the Julia profile, then the JAX profile, then the cross-language rules, on top of the shared policies, so no rule is written twice.

## Rule language

Every rule starts with **MUST**, **MUST NOT**, **SHOULD**, **SHOULD NOT**, or **MAY** and ends with an ID such as `[JX-11]`. MUST rules are mandatory; SHOULD rules are defaults that need a stated reason to break; MAY marks an option. The validator rejects a rule without a keyword or ID, a duplicated ID, a bullet that is not `- `, a bold keyword outside a rule, and a language rule without a well-formed `EVIDENCE.md` row. A passing validator shows structural consistency, not technical correctness; the probes and the evidence map cover correctness.

## Use

```bash
python scripts/generate_templates.py     # after editing policies/, profiles/, adapters/, user/ or VERSION
python scripts/validate_templates.py     # rule syntax, evidence map, drift, stray files, size budgets
uv run pytest                            # installer, validator, and JAX/Diffrax probes in the locked environment
julia --project=tests/julia -e 'using Pkg; Pkg.instantiate()'   # first time; commit the Manifest.toml it writes
julia --project=tests/julia tests/julia/runtests.jl
```

From the repository root, `make test` (and so `make verify` and CI) runs the validator and the installer, block and validator tests; it skips the JAX and Julia probes, which need this folder's own environment.

### Project level

```bash
python scripts/install.py project <repo> --profile python-jax           # dry run
python scripts/install.py project <repo> --profile python-jax --apply   # julia-sciml | python-jax | mixed-julia-jax
python scripts/install.py project <repo> --remove --apply               # take the blocks out
```

This adds a marked block to `<repo>/AGENTS.md` (the full rule text for the profile) and to `<repo>/CLAUDE.md` (`@AGENTS.md` plus the Claude lines). Existing content in either file is kept; a missing file is created. Installing another profile replaces the block. For Claude Code, also merge `adapters/claude-settings.json` into the repository's `.claude/settings.json` by hand.

## Harness loading

Loader behavior is version-dependent, so treat this table as the expected behavior and confirm it with `tests/agent-loading/`.

| Harness | What loads | Adapter |
|---|---|---|
| Claude Code | `CLAUDE.md`, which pulls in `AGENTS.md` through `@AGENTS.md`. Without a `CLAUDE.md`, v2.1.277+ reads `AGENTS.md` itself | `adapters/claude.md` + settings |
| Codex | `AGENTS.md` natively, up to 32 KiB by default (`project_doc_max_bytes`) | None needed |
| AGY (Antigravity) | `AGENTS.md` natively. Rules are cumulative: a `GEMINI.md` loads alongside it rather than replacing it, so conflicting lines leave the outcome undefined | None. Avoid a `GEMINI.md`, or keep it free of rules that overlap `AGENTS.md` |
| OMP (Oh My Pi) | Project `AGENTS.md` and `CLAUDE.md`; it does not read other tools' home-directory configs | Add one only after the loading test shows it is needed |

There are no Codex, AGY, or OMP adapter files on purpose: an empty adapter is a file that can drift for no benefit.

## User level

Project files say how a repository must be built. The user level (`user/`) says how agents work everywhere: evidence and honesty, risk-scaled autonomy, git authorization, trust boundaries, and multi-agent conduct. It holds no language rules (the validator rejects terms like Julia or JAX there) and only two scientific ones, U-29 and U-31, for repositories without the project files, and it stays within a budget of about 2,000 tokens because it loads in every session.

| Generated file | Installed into | How the tool reads it |
|---|---|---|
| `generated/user/agent-standards/AGENTS.md` | `~/.config/agent-standards/AGENTS.md` | Canonical copy; Claude imports it |
| `generated/user/claude/CLAUDE.md` | `~/.claude/CLAUDE.md` | `@~/.config/...` import plus Claude lines. User-level imports load without an approval prompt |
| `generated/user/codex/AGENTS.md` | `~/.codex/AGENTS.md` (or `$CODEX_HOME`) | Codex has no import syntax, so this is the full text. An `AGENTS.override.md` there replaces it |
| `generated/user/antigravity/AGENTS.md` | `~/.gemini/AGENTS.md` | Full text. Antigravity also loads `~/.gemini/GEMINI.md`, `~/.gemini/config/AGENTS.md`/`GEMINI.md`, and `~/.gemini/config/rules/*.md`, all cumulatively |
| `generated/user/omp/AGENTS.md` | `~/.omp/agent/AGENTS.md` | Location unverified; installed only with `--include-omp` or `--only omp` |

```bash
python scripts/install.py user                          # dry run
python scripts/install.py user --apply                  # install (OMP excluded)
python scripts/install.py user --apply --only codex     # subset; 'claude' also installs the canonical file
python scripts/install.py user --remove --apply         # take the blocks out (OMP included)
python scripts/install.py rollback <stamp>              # undo one run
```

Each file gets the rules as a managed block between `<!-- agent-standards:begin user <version> -->` and `<!-- agent-standards:end -->`. An existing file keeps everything outside the block, byte for byte (a file with no trailing newline gains one); a missing file is created with only the block; a rerun replaces the block in place. The canonical file is the exception: the installer owns it and writes it whole.

The installer checks before it writes: generated files must match their sources, destinations must be separate, readable, writable regular files with well-formed markers, and conflicts are reported up front. Blocking findings stop the install unless you pass `--force`:

- a non-empty `AGENTS.override.md` in the Codex directory (`~/.codex` or `$CODEX_HOME`) or, for a project install, in the repository root (Codex would ignore the installed file);
- a destination that is a symlink and would be written (that would replace the link with a file).

Warnings cover other global rule files that load alongside the installed ones, an older copy of the standards left outside the block (remove it by hand), and a file that would exceed its tool's size limit.

When writing, it backs up each file it changes to `~/.config/agent-standards/backups/<stamp>/` and verifies the backup, replaces each file atomically (keeping its permissions), and reads every file back. If any step fails, or you press Ctrl-C, it restores everything that run touched, except a file that no longer holds what the run wrote: that one is reported and left as it is, since the difference may be your own edit. If something could not be undone, the run keeps a record of it and prints the `rollback` command to finish later. A successful run leaves a record in `~/.config/agent-standards/installs/`, for user and project installs alike. `rollback <stamp>` uses that record to undo the run, but leaves alone any file edited or deleted since (and an `AGENTS.md` that a `CLAUDE.md` it left alone still imports), and can be rerun once those are sorted out. For installs recorded from this version on, it also refuses to restore from a backup that changed since the install.

### Coding-behavior rules

U-32 to U-35 and the simpler-approach clause in U-04 adapt the four principles of the [Karpathy-inspired guidelines](https://github.com/multica-ai/andrej-karpathy-skills) (MIT, by multica-ai, derived from Andrej Karpathy's observations on coding agents). They are reworded to fit the rules already here, not copied:

| Principle | Rules |
|---|---|
| Think before coding | U-32, with U-04 and U-06 |
| Simplicity first | U-34, with U-09 |
| Surgical changes | U-35, with U-09 |
| Goal-driven execution | U-33, with U-07 and U-13 |

Two points differ on purpose. The source says to stop and ask whenever something is unclear; U-06 still asks only when the ambiguity affects correctness, scope, cost, or an irreversible outcome. The source rules out error handling for impossible scenarios; U-34 keeps input validation and numerical checks, because a failed solve or a nonfinite value is not an impossible state (U-29).

### How the layers combine

None of the three tools gives user-level instructions priority over project ones, so the two layers must not disagree:

- **Claude Code** loads user files before project files, but neither overrides the other; on a conflict, Claude may follow either.
- **Codex** concatenates global then project files, and later (closer) files override earlier ones. The 32 KiB default (`project_doc_max_bytes`) cuts off project files only; when global and project files together exceed it, Codex shows a warning. The validator keeps an *estimate* (user file plus the largest project file) under that; nested directory files and separators add to the real total.
- **Antigravity** combines every rule file. It has a 24 KB per-file limit and a 20,000-token budget across global and always-on rules.

Rule U-01 asks agents to let a stricter or more specific project rule win, and to stop and ask when a project rule would relax a user-level MUST. That is a behavioral request, not a guarantee across harnesses, so the real protection is structural: keep the two layers from disagreeing in the first place.

### Deployment modes and deliberate overlap

| Standalone project mode | Personal layered mode |
|---|---|
| Public repositories and collaborators who do not have your user-level files | Your own agents with the user level installed |
| The generated project files are self-contained: integrity, governance, verification, and the language profile | The same project files, plus the user level for working agreements |

Project files stay self-contained, so some universal rules appear in both layers on purpose. The validator's `EQUIVALENTS` list fails if either side of a pair disappears, and an edit to one side of a pair should be mirrored in the other:

| User rule | Project rule | Subject |
|---|---|---|
| U-02 | NI-01 | Honest execution reporting |
| U-05 | NI-02 | Test integrity |
| U-09 | SC-05 | Focused changes |
| U-15 | AG-02 | Preserve user changes |
| U-16, U-17 | AG-01 | Git authorization |
| U-27 | AG-03 | Independent verification |
| U-28 | AG-04 | Evidence over agreement |
| U-25 | AG-05 | Jev and Herdr are advisory |
| U-21, U-22 | AG-07 | Untrusted input, sandbox and settings |
| U-30 | VF-09 | Completion reporting |
| U-31 | SC-13 | 64-bit scientific computation |
| U-31 | SC-16 | 64-bit stored results |

Your preferred agent team (Claude Code, Codex, and a third agent chosen from AGY or OMP) is defined once, in U-26. The project-level AG-06 only governs substitution, because collaborators may use other tools.

## Enforcement

Markdown instructions are context, not enforcement. `adapters/claude-settings.json` is a **starter** configuration, not an authorization boundary:

- It **allows** without a prompt: `git push`, `git rebase`, `git reset` (`--hard` included) and `gh release` (every subcommand, `delete` included). This removes the prompt, not the rule: U-16, U-17 and AG-01 still require your authorization for each.
- It **denies** force-pushes written with the flag straight after `git push`, and reading `.env` files in the project root.
- It **asks first** before a push with a later force flag (`git push origin main --force`) or a `+refspec`, a push that deletes a remote branch (`--delete` or `:branch`), opening or merging a pull request, `git clean`, force-deleting branches (`git branch -D`), and `flow.sh ship`.
- It leaves commits and deployments to your normal permission mode: commits are local and reversible, and deployment commands vary by project.

Deny rules win over ask rules, and ask rules win over allow rules. Merge-blocking belongs in repository protection (branch protection and required checks), which no local setting replaces.

Limits worth knowing: Bash rules match the command text Claude writes, so `git -C . push` or a script that pushes internally is not matched. They stop the usual form, not a determined bypass. For stronger control use Claude Code's sandboxing. A PreToolUse hook can also deny a Bash command, but it sees the same command text (not what a script does inside), and a hook that times out does not block. Codex and AGY have their own approval and sandbox settings; configure them separately.

## Layering with Jev and Herdr

`AGENTS.md` is the mandatory layer. Jev may suggest specialist skills and Herdr may coordinate agents, but neither grants authority or overrides a MUST rule (AG-05). Completion is judged on executed evidence (AG-04, VF-09), not on agent agreement.

## Release status (criteria for 1.0.0)

| Criterion | Status |
|---|---|
| RC2 review findings addressed | Done (see `CHANGELOG.md` for each finding's disposition) |
| MUST/SHOULD/MAY on every rule, with structural checks and negative tests | Done |
| Single source; combined Julia–JAX template | Done |
| Reproducible numerical test environments | Python: pinned and locked. Julia: `Project.toml` with compat bounds and a committed `Manifest.toml` |
| JAX/Diffrax probes | Done, all passing in the locked environment (dates in `EVIDENCE.md`) |
| Julia CPU probes executed | Done, all passing in the committed environment (dates in `EVIDENCE.md`) |
| Julia GPU probes executed | Done outside the committed environment, on one RTX 4090 (versions and dates in `EVIDENCE.md`) |
| Installer preflight, managed block, atomic writes, remove, rollback (user and project) | Done, covered by `tests/test_install.py` and `tests/test_blocks.py` |
| Instruction loading verified (Claude Code, Codex, AGY, OMP) | **Open** (`tests/agent-loading/`) |
| Consequential permissions | **Partial**: Claude Code starter configuration provided; coverage and runtime behavior unverified; Codex/AGY/OMP not configured |
| Jev and Herdr integration tested | **Open** |
| AGY/OMP routing aligned with the preferred team | Done (U-26, AG-06) |
