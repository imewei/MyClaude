# Update

Update existing documentation using AST-based code analysis to find gaps.

## Modes

| Mode | Time | Scope |
|------|------|-------|
| Quick | 15-20min | README + critical updates |
| Standard | 30-45min | Full AST analysis + all docs |
| Comprehensive | 60-90min | Everything + CI/CD automation |

## Flags

- `--full` - Update all documentation
- `--sphinx` - Update Sphinx docs only
- `--readme` - Update README only
- `--api` - Update API docs only
- `--dry-run` - Do steps 1 to 3, print the gap report and the edits you would make, and stop. Write nothing.

## Process

1. **Project Analysis**:
   ```bash
   git log --since="2 weeks ago" --stat | head -200
   ```
   Inventory existing docs: README.md, docs/conf.py, API.md, etc.

2. **AST-Based Code Analysis**:
   - Parse all source files with AST
   - Extract modules, classes, functions, docstrings
   - Identify type hints and parameters
   - Compare with existing documentation

3. **Gap Analysis**:
   For each code element:
   - ✓ Documented in docs?
   - ✓ Signature up-to-date?
   - ✓ All parameters documented?
   - ✓ Return types documented?
   - ✓ Examples provided?

   **Gap Report:**
   - UNDOCUMENTED: [classes, functions, modules]
   - OUTDATED: [signature changes, deprecated]
   - INCOMPLETE: [missing params, returns, examples]

4. **Apply Updates**:
   - Update Sphinx autodoc references
   - Refresh README sections
   - Regenerate API documentation
   - Fix broken links

5. **Verification**:
   ```bash
   cd docs && make html    # No errors
   make linkcheck          # No broken links
   ```
