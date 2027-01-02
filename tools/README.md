# MyClaude Plugin Tools

Automated tools for plugin validation and ecosystem maintenance. The tools need only the Python standard library and PyYAML; `refine_graph.py` also needs graphify.

## Quick Reference

```bash
# Validate all plugins
make validate

# Run all tests
uv run pytest tools/tests/ -v

# Check skill context budget
python3 tools/validation/context_budget_checker.py

# Validate a single plugin
python3 tools/validation/metadata_validator.py plugins/dev-suite
```

## Directory Structure

```
tools/
├── common/                # Shared utilities
│   ├── loader.py          # Plugin loading and parsing
│   ├── models.py          # Data models (dataclasses)
│   └── readme_sanitizer.py # README probe sanitizer (prompt-injection safeguards)
├── validation/            # Plugin validation tools
│   ├── metadata_validator.py      # plugin.json schema validation
│   ├── command_file_linter.py     # Command .md structural lint (fences, headings, Step refs)
│   ├── context_budget_checker.py  # Skill context budget (2%) + agent prompt size (10k chars)
│   ├── skill_validator.py         # Registered-skill inventory and frontmatter
│   ├── xref_validator.py          # Cross-plugin reference validation
│   ├── marketplace_validator.py   # marketplace.json vs plugin.json: versions, listed paths, unlisted agents/commands, release note
│   ├── routing_checker.py         # Trigger routing: YAML parse, description cap, hidden-skill references, look-alike pairs, preloads, unreachable references
│   ├── doc_checker.py             # Documentation completeness checker
│   └── plugin_review_script.py    # Full automated plugin review
├── maintenance/           # Ecosystem maintenance
│   ├── analyze_ecosystem.py       # Skill/agent ecosystem metrics
│   ├── enable_all_plugins.py      # Enable all plugins in settings
│   └── refine_graph.py            # Even links and unique group names in graphify-out/
├── tests/                 # Pytest suite
│   ├── test_build_automation.py
│   ├── test_command_file_linter.py
│   ├── test_content_extraction.py
│   ├── test_context_budget_checker.py
│   ├── test_cross_suite_invariants.py
│   ├── test_daily_research_journal.py
│   ├── test_dev_suite_hook_payloads.py
│   ├── test_dev_suite_integrity.py
│   ├── test_doc_checker.py
│   ├── test_eng_feature_dev_inputs.py
│   ├── test_herdr_scripts.py
│   ├── test_hook_integrity.py
│   ├── test_hub_ownership.py
│   ├── test_iterative_error_resolution.py
│   ├── test_listing_descriptions.py
│   ├── test_metadata_validator.py
│   ├── test_plugin_review.py
│   ├── test_prompt_hook_errors.py
│   ├── test_readme_safeguards.py
│   ├── test_refactor_validator.py
│   ├── test_research_proposal.py
│   ├── test_research_suite_integrity.py
│   ├── test_scicomp_redesign.py
│   ├── test_science_suite_functionality.py
│   ├── test_science_suite_hook_payloads.py
│   ├── test_science_suite_integrity.py
│   ├── test_skill_validator.py
│   ├── test_spark_experiment_designer.py
│   ├── test_spark_falsifiable_claim.py
│   ├── test_spark_landscape_scanner.py
│   ├── test_spark_live_text.py
│   ├── test_spark_numerical_prototype.py
│   ├── test_spark_premortem_critique.py
│   ├── test_spark_spark_articulator.py
│   ├── test_spark_uncertainty.py
│   ├── test_spark_workspace_check.py
│   ├── test_statistical_analysis.py      # needs JAX: `make test` adds it, plain pytest skips the file
│   ├── test_supplementary_docs.py
│   ├── test_trigger_eval_coverage.py
│   ├── test_validators_on_repo.py
│   └── test_xref_validator.py
└── README.md
```

## Validation Tools

### metadata_validator.py

Validates `plugin.json` metadata against schema requirements.

```bash
python3 tools/validation/metadata_validator.py plugins/<suite>
```

Checks: JSON schema compliance, required fields, semantic versioning, agent/command/skill structure, file-path references.

### command_file_linter.py

Checks the structure of command files: code fences, headings and `Step` references.

```bash
python3 tools/validation/command_file_linter.py plugins/ [--max-severity {error,warning,info}]
```

Exits non-zero when an issue at or above `--max-severity` (default `error`) is found.

### context_budget_checker.py

Ensures all skills fit within the 2% context window budget.

```bash
python3 tools/validation/context_budget_checker.py [--plugins-dir DIR] [--output FILE]
```

Flags skills at >80% budget as at-risk, >90% as needing refactoring, >3000 bytes as requiring review.

### skill_validator.py

Loads every registered skill and reports frontmatter problems (missing name/description, loader errors). It does not score triggering; see `routing_checker.py` and the routing eval in `docs/guides/skill-routing.rst`.

```bash
python3 tools/validation/skill_validator.py [--plugins-dir DIR] [--plugin NAME] [--output FILE]
```

### marketplace_validator.py

Checks `.claude-plugin/marketplace.json` against the plugins it lists: required fields, unique names, source directories, versions (entry = `plugin.json` = `metadata.version`), listed agent/command/skill paths that exist, agents and commands on disk that no entry lists, entry lists equal to `plugin.json`.

```bash
python3 tools/validation/marketplace_validator.py [--root DIR]
```

### routing_checker.py

Static checks on what decides triggering: frontmatter parses as YAML, descriptions within the 1,536-char listing cap, only registered hubs are model-invocable, agents do not preload skills, descriptions never name a skill the model cannot invoke, look-alike entries name each other, and every `references/*.md` file can be reached from its `SKILL.md`. It cannot tell whether routing is good; measure that with a prompt eval.

```bash
python3 tools/validation/routing_checker.py [--root DIR]
```

### xref_validator.py

Validates cross-plugin references and broken links.

```bash
python3 tools/validation/xref_validator.py [--plugins-dir DIR] [--output FILE] [--export-json FILE]
```

Checks all `../` relative links in hub skills, agent delegation tables, and cross-suite references.

### doc_checker.py

Checks documentation completeness across plugin READMEs.

```bash
python3 tools/validation/doc_checker.py plugins/<suite>
```

Validates required README sections, markdown formatting, code blocks, and link integrity.

### plugin_review_script.py

Full automated plugin review generating structured markdown reports.

```bash
python3 tools/validation/plugin_review_script.py <suite-name>
```

Runs all validation checks and produces a severity-categorized report (critical/high/medium/low).

## Maintenance Tools

### analyze_ecosystem.py

Analyzes the full skill/agent ecosystem: counts, coverage, hub routing completeness.

```bash
python3 tools/maintenance/analyze_ecosystem.py
```

### enable_all_plugins.py

Enables all MyClaude plugins in the Claude Code settings file.

```bash
python3 tools/maintenance/enable_all_plugins.py
```

### refine_graph.py

Run it after every graphify update, before committing `graphify-out/`. It links each document to the agents, skills, commands and files it names, drops links guessed from a shared name, and gives every group a unique name. `test_refine_graph.py` fails if the committed graph has not been refined.

```bash
make graph-refine
```

## Tests

43 test files covering plugin integrity, hooks, validation logic, skill scripts, and documentation completeness.

```bash
# Run all tests
uv run pytest tools/tests/ -v

# Run a single test file
uv run pytest tools/tests/test_dev_suite_integrity.py -v

# Run with coverage
uv run pytest tools/tests/ --cov=tools -v
```

**Test coverage by area:**

| Test File | Scope |
|-----------|-------|
| `test_dev_suite_integrity.py` | dev-suite plugin structure and metadata |
| `test_science_suite_integrity.py` | science-suite plugin structure and metadata |
| `test_research_suite_integrity.py` | research-suite script and hook behavior |
| `test_science_suite_functionality.py` | science-suite agent/skill functional checks |
| `test_cross_suite_invariants.py` | Invariants across the three suites (matching versions, shared conventions) |
| `test_scicomp_redesign.py` | v4.0.0 redesign rules (description limits, manifest and `pyproject.toml` versions agree) |
| `test_hook_integrity.py` | Hook registration and files across all suites |
| `test_dev_suite_hook_payloads.py` | dev-suite hooks run against representative payloads |
| `test_science_suite_hook_payloads.py` | science-suite hooks run against representative payloads |
| `test_prompt_hook_errors.py` | Prompt-routing hook failures still emit valid JSON |
| `test_metadata_validator.py` | `plugin.json` metadata validator |
| `test_command_file_linter.py` | Command file structural linter |
| `test_context_budget_checker.py` | Skill context-budget checker |
| `test_validators_on_repo.py` | Marketplace and routing validators: clean on this repo, and catch what they claim |
| `test_doc_checker.py` | Documentation validator tests |
| `test_skill_validator.py` | Skill inventory and frontmatter validator tests |
| `test_xref_validator.py` | Cross-reference validation tests |
| `test_plugin_review.py` | Plugin review script tests |
| `test_refactor_validator.py` | Refactoring validation logic |
| `test_readme_safeguards.py` | README probe sanitization |
| `test_supplementary_docs.py` | Guide and supplementary doc checks |
| `test_build_automation.py` | Build and packaging automation |
| `test_content_extraction.py` | Skill/agent content extraction |
| `test_hub_ownership.py` | Each shared science sub-skill has one owning hub |
| `test_listing_descriptions.py` | Listed descriptions stay short and state triggers |
| `test_trigger_eval_coverage.py` | Trigger evals cover the registered skills |
| `test_eng_feature_dev_inputs.py` | `eng-feature-dev` deploy gate catches stale inputs |
| `test_iterative_error_resolution.py` | Safety gates of the `/fix-commit-errors` engine |
| `test_herdr_scripts.py` | Self-checks of the herdr-*, jev-skill-router and jev-agent-router skill scripts |
| `test_daily_research_journal.py` | daily-research-journal self-check |
| `test_spark_spark_articulator.py` | research-spark Stages 1-3 structure checks (`spark_check.py`) |
| `test_spark_landscape_scanner.py` | research-spark Stages 4-5 (landscape-scanner) |
| `test_spark_falsifiable_claim.py` | research-spark Stages 6-7 (`claim_check.py`) |
| `test_spark_experiment_designer.py` | research-spark Stage 8 (`evidence_check.py`) |
| `test_spark_premortem_critique.py` | research-spark Stage 9 gate (`review_check.py`) |
| `test_spark_workspace_check.py` | research-spark whole-workspace gate (`workspace_check.py`) |
| `test_spark_uncertainty.py` | Shared weakest-assumption validator |
| `test_spark_live_text.py` | Comments and fenced examples do not count as artifact content |
| `test_spark_numerical_prototype.py` | Smoke tests for the numerical-prototype invocation shapes |

## Output Directories (Auto-Generated)

Tools generate output in gitignored directories:

- **`/reports/`** — Validation reports
- **`/reviews/`** — Individual plugin review reports

## CI/CD Integration

```bash
#!/bin/bash
set -e
SUITE=$1

python3 tools/validation/metadata_validator.py plugins/$SUITE
python3 tools/validation/doc_checker.py plugins/$SUITE
python3 tools/validation/plugin_review_script.py $SUITE
python3 tools/validation/context_budget_checker.py
python3 tools/validation/xref_validator.py

echo "All validations passed for $SUITE"
```

## Performance Targets

| Metric | Pass | Warning | Fail |
|--------|------|---------|------|
| Load time | <75ms | 75-100ms | >100ms |
| Activation time | <35ms | 35-50ms | >50ms |
| Memory usage | <5MB | 5-10MB | >10MB |
| FP/FN rate | <5% | 5-10% | >10% |
| Skill accuracy | >90% | 80-90% | <80% |
| Xref validity | 100% | >95% | <95% |

## Requirements

- Python 3.13+ (per `pyproject.toml`)
- PyYAML (installed by `uv sync`)
- `uv` for test runner (`uv run pytest`)

## License

MIT License — Same as parent project
