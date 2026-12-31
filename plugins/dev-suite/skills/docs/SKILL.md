---
name: docs
description: Use when asked to generate an API reference page, README or Sphinx docs for a module, a pasted snippet or a whole project, to update docs after code changes, or to sync CLAUDE.md with recent commits. Actions are generate (default), update and sync.
argument-hint: "<action> [--api] [--readme] [--sphinx] [--full] [--force] [--summary] [--dry-run]"
allowed-tools: [Bash, Edit, Read, Write, Task]
---

# Documentation Management

Routes to `documentation-expert`; also engage `software-architect` when `--full` is passed or more than 50 files are in
scope. That agent has no Bash: run the git, make and Sphinx commands of the action in this session and pass it their output.

$ARGUMENTS

## Actions

| Action | Description | Use Case |
|--------|-------------|----------|
| `generate` | Create comprehensive docs from code | New projects, major releases |
| `update` | Update existing docs with AST analysis | Regular maintenance |
| `sync` | Sync CLAUDE.md with git changes | After commits, PRs |

**Usage:**
```bash
/docs generate                   # Generate all documentation
/docs generate --api             # API docs only
/docs generate --sphinx          # Python Sphinx docs
/docs update                     # Update existing docs
/docs update --readme            # README only
/docs sync                       # Sync CLAUDE.md from git
/docs sync --force               # Full rebuild of CLAUDE.md
```


## Load the action

Read exactly one reference file from this skill's directory, the one for the selected action, and follow it. Modes,
flags, and the process live there, not on this page.

| Action | Read |
|--------|------|
| `generate` | `references/generate.md` |
| `update` | `references/update.md` |
| `sync` | `references/sync.md` |

For a pasted snippet with no project, treat the snippet as the input and return only the requested documentation in the reply: skip project detection and file writes.

For comprehensive mode, also read `references/automation.md` (GitHub Actions and pre-commit snippets).

## Quality Standards

- [ ] Accurate and synchronized with code
- [ ] Consistent terminology throughout
- [ ] Practical, runnable examples
- [ ] Searchable and well-organized
- [ ] Accessible language
- [ ] API versioning documented
- [ ] Troubleshooting guides included
- [ ] Cross-linked references
- [ ] No broken links
- [ ] Coverage >80% for public APIs

## Success Criteria

- ✅ All public APIs documented
- ✅ README comprehensive and current
- ✅ Installation instructions tested
- ✅ Examples runnable
- ✅ Architecture diagrams accurate
- ✅ Sphinx/docs builds without errors
- ✅ CLAUDE.md reflects recent changes
