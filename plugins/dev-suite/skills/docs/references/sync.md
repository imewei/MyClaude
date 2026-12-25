# Sync

Synchronize CLAUDE.md with recent git changes.

## Modes

| Mode | Time | Scope |
|------|------|-------|
| Quick | 5-10min | Last 5 commits |
| Standard | 10-15min | Last 10 commits |
| Force | 15-20min | Complete rebuild |

## Flags

- `--force` - Re-derive every section from the whole repository and its history. Text the repository cannot confirm (preferences, warnings, conventions) was written by a person: keep it. Show the diff and get a yes before writing.
- `--summary` - Do steps 1 and 2, print the summary and stop. Write nothing.

## Process

1. **Git Analysis**:
   ```bash
   git log --oneline -10
   git diff HEAD~5 --name-only
   git diff --name-status HEAD~10 | grep "^A"  # New files
   ```

2. **Identify Changes**:
   - New Features: Functionality added
   - API Changes: Endpoints, routes, parameters
   - Config Updates: Build tools, dependencies
   - File Structure: New directories, moved files
   - Database: Models, schemas, migrations
   - Bug Fixes: Important behavioral changes

3. **Update Sections**:
   - Project Overview: Scope, technologies, version
   - Architecture: Patterns, structure, components
   - Setup Instructions: Environment, dependencies
   - API Documentation: Endpoints, auth
   - Development Workflow: Scripts, tools
   - Recent Updates: Timestamped change summary

4. **Smart Content Management**:
   - Don't duplicate existing docs
   - Prioritize developer-impacting changes
   - Keep concise and summarized
   - Maintain existing structure
   - Add timestamps for major updates
