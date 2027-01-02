# Makefile for Claude Code Plugin Marketplace (MyClaude)
# Version: see pyproject.toml (`make version`)

.PHONY: help eval-triggers clean clean-all clean-python clean-docs clean-cache clean-build clean-reports \
        build docs docs-live test lint validate install dev-install plugin-enable-all \
        audit audit-deps audit-sast audit-secrets audit-deadcode verify verify-fast graph-refine

# Default target
.DEFAULT_GOAL := help

##@ General

help: ## Display this help message
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m<target>\033[0m\n"} /^[a-zA-Z_-]+:.*?##/ { printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

##@ Cleaning

clean: clean-python clean-cache clean-reports ## Clean Python artifacts, cache, and reports
	@echo "✓ Basic cleanup complete"

clean-all: clean clean-docs clean-build ## Deep clean: everything including documentation builds
	@echo "✓ Full cleanup complete"

clean-python: ## Remove Python cache and compiled files
	@echo "Cleaning Python artifacts..."
	@find . -type f -name '*.py[co]' -delete
	@find . -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name '*.egg-info' -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name '.pytest_cache' -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name '.mypy_cache' -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name '.ruff_cache' -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name '.coverage' -delete 2>/dev/null || true
	@find . -type d -name 'htmlcov' -exec rm -rf {} + 2>/dev/null || true
	@echo "  ✓ Python artifacts cleaned"

clean-docs: ## Clean Sphinx documentation build artifacts
	@echo "Cleaning documentation build..."
	@if [ -d "docs/_build" ]; then \
		cd docs && make clean; \
		echo "  ✓ Sphinx build cleaned"; \
	else \
		echo "  ℹ No docs/_build directory found"; \
	fi

clean-cache: ## Remove all cache directories (.DS_Store, .cache, etc.)
	@echo "Cleaning cache files..."
	@find . -type f -name '.DS_Store' -delete 2>/dev/null || true
	@find . -type d -name '.cache' -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name '.venv' -prune -o -type d -name 'node_modules' -prune -o -type f -name '*.log' -exec rm -f {} +
	@echo "  ✓ Cache files cleaned"

clean-build: ## Remove build artifacts (dist, build directories)
	@echo "Cleaning build artifacts..."
	@rm -rf build/ dist/ .eggs/
	@find . -type d -name 'build' -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name 'dist' -exec rm -rf {} + 2>/dev/null || true
	@echo "  ✓ Build artifacts cleaned"

clean-reports: ## Remove auto-generated reports and reviews
	@echo "Cleaning auto-generated reports..."
	@rm -rf reports/ reviews/ 2>/dev/null || true
	@rm -f DOCUMENTATION_UPDATE_SUMMARY.md VERSION_VERIFICATION_REPORT.md 2>/dev/null || true
	@echo "  ✓ Reports cleaned"

##@ Documentation

docs: ## Build Sphinx documentation
	@echo "Building documentation..."
	@cd docs && make html
	@echo "✓ Documentation built: docs/_build/html/index.html"

docs-live: ## Build and serve documentation with auto-reload
	@echo "Starting live documentation server..."
	@if command -v uv >/dev/null 2>&1; then \
		uv run sphinx-autobuild docs docs/_build/html --open-browser; \
	elif command -v sphinx-autobuild >/dev/null 2>&1; then \
		cd docs && sphinx-autobuild . _build/html --open-browser; \
	else \
		echo "Error: sphinx-autobuild not installed"; \
		echo "Install with: uv sync --group docs"; \
		exit 1; \
	fi

docs-linkcheck: ## Check documentation for broken links
	@echo "Checking documentation links..."
	@cd docs && make linkcheck

##@ Development

install: ## Install the marketplace and dependencies
	@echo "Installing marketplace..."
	@if command -v uv >/dev/null 2>&1; then \
		uv sync --group docs; \
	else \
		pip install .; \
	fi
	@echo "✓ Installation complete"

dev-install: install ## Install development dependencies
	@echo "Installing development dependencies..."
	@if command -v uv >/dev/null 2>&1; then \
		uv sync --group dev; \
	else \
		pip install .[dev,docs]; \
	fi
	@echo "✓ Development environment ready"

##@ Quality

lint: ## Run linters on Python code
	@echo "Running linters..."
	@if command -v uv >/dev/null 2>&1; then \
		uv run ruff check . || exit 1; \
		uv run mypy --ignore-missing-imports tools/ plugins/; \
	elif command -v ruff >/dev/null 2>&1; then \
		ruff check . || exit 1; \
		if command -v mypy >/dev/null 2>&1; then \
			mypy --ignore-missing-imports tools/ plugins/ || exit 1; \
		fi \
	fi
	@echo "✓ Linting complete"

format: ## Format Python code with black and ruff
	@echo "Formatting code..."
	@if command -v uv >/dev/null 2>&1; then \
		uv run black tools/ plugins/; \
		uv run ruff check --fix .; \
	elif command -v black >/dev/null 2>&1; then \
		black tools/ plugins/; \
		if command -v ruff >/dev/null 2>&1; then \
			ruff check --fix . || true; \
		fi \
	fi
	@echo "✓ Formatting complete"

validate: ## Validate plugin.json, command file structure, doc cross-links, skill context budget + agent prompt size, marketplace.json, trigger routing, and `claude plugin validate --strict`
	@echo "Validating plugins..."
	@if [ -f "tools/validation/metadata_validator.py" ]; then \
		for dir in plugins/*/; do \
			if [ -d "$$dir" ]; then \
				PYTHONPATH=. python3 tools/validation/metadata_validator.py "$$dir" || exit 1; \
			fi \
		done; \
	fi
	@if [ -f "tools/validation/command_file_linter.py" ]; then \
		echo "Linting command files..."; \
		PYTHONPATH=. python3 tools/validation/command_file_linter.py plugins/ || exit 1; \
	fi
	@if [ -f "tools/validation/doc_checker.py" ]; then \
		echo "Checking documentation (README + cross-plugin links)..."; \
		for dir in plugins/*/; do \
			if [ -d "$$dir" ]; then \
				PYTHONPATH=. python3 tools/validation/doc_checker.py "$$dir" || exit 1; \
			fi \
		done; \
	fi
	@if [ -f "tools/validation/context_budget_checker.py" ]; then \
		echo "Checking skill context budget and agent prompt size..."; \
		PYTHONPATH=. python3 tools/validation/context_budget_checker.py >/dev/null || exit 1; \
	fi
	@echo "Checking marketplace manifest..."
	@PYTHONPATH=. python3 tools/validation/marketplace_validator.py || exit 1
	@echo "Checking trigger routing..."
	@PYTHONPATH=. python3 tools/validation/routing_checker.py || exit 1
	@if command -v claude >/dev/null 2>&1; then \
		echo "Running claude plugin validate..."; \
		for target in . plugins/*/; do \
			out=$$(claude plugin validate --strict "$$target" </dev/null 2>&1) || { echo "$$out"; exit 1; }; \
			case "$$out" in *⚠*) echo "$$out";; *) echo "✔ $$target";; esac; \
		done; \
	fi
	@echo "✓ Validation complete"

##@ Testing

# The real engine for the daily-research-journal self-check, at the commit named in that skill's
# references/obsidian-contract.md. Fetched once; set DRJ_TEST_ENGINE to use another checkout.
DRJ_ENGINE_SHA := c4caf861f34bb53a6ee427b3722775e9a6122334
DRJ_ENGINE_DIR := $(or $(XDG_CACHE_HOME),$(HOME)/.cache)/myclaude/claude-obsidian-$(DRJ_ENGINE_SHA)

$(DRJ_ENGINE_DIR):
	@git init -q "$@.tmp"
	@git -C "$@.tmp" fetch -q --depth 1 https://github.com/AgriciDaniel/claude-obsidian $(DRJ_ENGINE_SHA)
	@git -C "$@.tmp" checkout -q FETCH_HEAD
	@mv "$@.tmp" "$@"

# JAX is no project dependency: stats_jax.py declares it, and uv adds it for the test run only.
WITH_JAX := --with-requirements plugins/science-suite/skills/statistical-analysis/scripts/stats_jax.py

test: ## Run tests with pytest
	@echo "Running tests..."
	@if [ -z "$$DRJ_TEST_ENGINE" ]; then \
		if $(MAKE) --no-print-directory "$(DRJ_ENGINE_DIR)"; then \
			export DRJ_TEST_ENGINE="$(DRJ_ENGINE_DIR)"; \
		else \
			echo "claude-obsidian could not be fetched: its real-engine test will be skipped"; \
		fi; \
	fi; \
	if command -v uv >/dev/null 2>&1; then \
		uv run $(WITH_JAX) pytest tools/tests/ -v && \
		uv run python agent-standards/scripts/validate_templates.py && \
		uv run pytest agent-standards/tests --ignore=agent-standards/tests/jax -q; \
	elif command -v pytest >/dev/null 2>&1; then \
		pytest tools/tests/ -v && \
		python3 agent-standards/scripts/validate_templates.py && \
		pytest agent-standards/tests --ignore=agent-standards/tests/jax -q; \
	else \
		echo "pytest not installed. Install with: pip install pytest"; exit 1; \
	fi

test-coverage: ## Run tests with coverage report
	@echo "Running tests with coverage..."
	@if command -v uv >/dev/null 2>&1; then \
		uv run $(WITH_JAX) pytest tools/tests/ --cov=. --cov-report=html --cov-report=term; \
	elif command -v pytest >/dev/null 2>&1; then \
		pytest tools/tests/ --cov=. --cov-report=html --cov-report=term; \
		echo "Coverage report: htmlcov/index.html"; \
	else \
		echo "pytest-cov not installed. Install with: pip install pytest-cov"; \
	fi

##@ Pre-push Verification

EVAL_ARGS ?= -j 4

# The Read grant lets a hub open its sub-skills; without it the runner denies every one
eval-triggers: ## Skill-triggering eval (spends API tokens; needs a logged-in claude CLI; not part of verify). Override with EVAL_ARGS='--model <m> --no-publish -j 1'
	@for s in dev-suite research-suite science-suite; do \
		claude plugin eval plugins/$$s --ablation none --trust-plugin --allow-tools "Read(/$(CURDIR)/plugins/$$s/skills/**)" $(EVAL_ARGS) || true; \
	done

verify: ## Full local CI (lint + validate + tests) — run before push
	@echo "\033[1;34m======================================\033[0m"
	@echo "\033[1;34m  FULL LOCAL CI VERIFICATION\033[0m"
	@echo "\033[1;34m======================================\033[0m"
	@echo ""
	@echo "\033[1mStep 1/3: Linting (ruff + mypy)\033[0m"
	@$(MAKE) --no-print-directory lint || (echo "\033[31mLint failed!\033[0m" && exit 1)
	@echo ""
	@echo "\033[1mStep 2/3: Plugin metadata validation\033[0m"
	@$(MAKE) --no-print-directory validate || (echo "\033[31mValidation failed!\033[0m" && exit 1)
	@echo ""
	@echo "\033[1mStep 3/3: Test suite\033[0m"
	@$(MAKE) --no-print-directory test || (echo "\033[31mTests failed!\033[0m" && exit 1)
	@echo ""
	@echo "\033[1;32m======================================\033[0m"
	@echo "\033[1;32m  ALL CHECKS PASSED - SAFE TO PUSH\033[0m"
	@echo "\033[1;32m======================================\033[0m"

verify-fast: ## Quick verification (lint + validate only, no tests)
	@echo "\033[1;34m======================================\033[0m"
	@echo "\033[1;34m  QUICK LOCAL CI VERIFICATION\033[0m"
	@echo "\033[1;34m======================================\033[0m"
	@echo ""
	@echo "\033[1mStep 1/2: Linting (ruff + mypy)\033[0m"
	@$(MAKE) --no-print-directory lint || (echo "\033[31mLint failed!\033[0m" && exit 1)
	@echo ""
	@echo "\033[1mStep 2/2: Plugin metadata validation\033[0m"
	@$(MAKE) --no-print-directory validate || (echo "\033[31mValidation failed!\033[0m" && exit 1)
	@echo ""
	@echo "\033[1;32m======================================\033[0m"
	@echo "\033[1;32m  QUICK CHECKS PASSED\033[0m"
	@echo "\033[1;32m======================================\033[0m"

##@ Security

audit: audit-deps audit-secrets audit-sast audit-deadcode ## Run full audit (deps + secrets + SAST + dead code)
	@echo "✓ Full audit complete"

audit-deps: ## pip-audit: known CVEs in Python dependencies
	@echo "[1/4] pip-audit (dependency CVEs)..."
	@if command -v uv >/dev/null 2>&1; then \
		uv run pip-audit; \
	else \
		pip-audit; \
	fi
	@echo "  ✓ no known vulnerabilities"

audit-secrets: ## gitleaks: secret-scan working tree (history skipped; working tree only)
	@echo "[2/4] gitleaks (working-tree secret scan)..."
	@if command -v gitleaks >/dev/null 2>&1; then \
		gitleaks detect --no-banner --no-git --report-format=json --report-path=reports/gitleaks-tree.json && \
		echo "  ✓ no secrets in working tree"; \
	else \
		echo "  ⊘ gitleaks not installed; install with 'brew install gitleaks'"; \
	fi

audit-sast: ## bandit: static security analysis on production Python sources (tests/ excluded — test code legitimately uses /tmp)
	@echo "[3/4] bandit (Python SAST, severity Medium+)..."
	@if command -v uv >/dev/null 2>&1; then \
		uv run bandit -r tools/validation/ tools/maintenance/ tools/common/ plugins/*/hooks/ \
			--severity-level medium -q 2>/dev/null && \
		echo "  ✓ no Medium/High severity issues in production sources"; \
	elif command -v bandit >/dev/null 2>&1; then \
		bandit -r tools/validation/ tools/maintenance/ tools/common/ plugins/*/hooks/ \
			--severity-level medium -q 2>/dev/null && \
		echo "  ✓ no Medium/High severity issues in production sources"; \
	else \
		echo "  ⊘ bandit not installed; install with 'uv add --dev bandit'"; \
	fi

audit-deadcode: ## vulture: dead-code detection (--min-confidence 80)
	@echo "[4/4] vulture (dead-code detection, min confidence 80%)..."
	@if command -v uv >/dev/null 2>&1; then \
		uv run vulture tools/ plugins/*/hooks/ --min-confidence 80 || \
		echo "  ℹ findings are advisory; review individually"; \
	elif command -v vulture >/dev/null 2>&1; then \
		vulture tools/ plugins/*/hooks/ --min-confidence 80 || \
		echo "  ℹ findings are advisory; review individually"; \
	else \
		echo "  ⊘ vulture not installed; install with 'uv add --dev vulture'"; \
	fi

##@ Git Operations

git-status: ## Show git status with helpful formatting
	@echo "=== Git Status ==="
	@git status --short
	@echo ""
	@echo "=== Recent Commits ==="
	@git log --oneline -5

git-clean: ## Remove untracked files (dry-run, use git-clean-force to actually delete)
	@echo "Files that would be removed:"
	@git clean -n -d -x

git-clean-force: ## Remove untracked files (WARNING: irreversible)
	@echo "⚠️  This will permanently delete untracked files!"
	@read -p "Are you sure? (yes/no): " confirm && [ "$$confirm" = "yes" ]
	@git clean -f -d -x
	@echo "✓ Untracked files removed"

##@ Plugin Operations

plugin-count: ## Count plugins and show breakdown
	@echo "=== Plugin Statistics ==="
	@echo "Total plugins: $$(ls -d plugins/*/ 2>/dev/null | wc -l | tr -d ' ')"
	@echo ""
	@echo "Plugins with plugin.json: $$(find plugins -name 'plugin.json' | wc -l | tr -d ' ')"
	@echo "Plugins with README: $$(find plugins -maxdepth 2 -name 'README.md' | wc -l | tr -d ' ')"
	@echo ""
	@echo "=== Category Breakdown ==="
	@python3 -c "import json,collections; c=collections.Counter(p.get('category','uncategorized') for p in json.load(open('.claude-plugin/marketplace.json'))['plugins']); [print(f'{n:7d} {k}') for k,n in c.most_common()]"

plugin-list: ## List all plugins with their versions
	@echo "=== Plugin List ==="
	@for dir in plugins/*/; do \
		plugin=$$(basename "$$dir"); \
		if [ -f "$$dir/.claude-plugin/plugin.json" ]; then \
			version=$$(grep '"version"' "$$dir/.claude-plugin/plugin.json" | head -1 | sed 's/.*: *"\([^"]*\)".*/\1/'); \
			printf "%-35s %s\n" "$$plugin" "v$$version"; \
		fi \
	done | sort

graph-refine: ## Refine graphify-out/ after a graphify update (even links, unique group names); run before committing the graph
	@PY=$$(cat graphify-out/.graphify_python 2>/dev/null || uv tool run --from graphifyy python -c "import sys; print(sys.executable)"); \
	"$$PY" tools/maintenance/refine_graph.py
	@graphify export html

plugin-enable-all: ## Enable all plugins in Claude Code (requires restart)
	@echo "Enabling all plugins in Claude Code..."
	@PYTHONPATH=. python3 tools/maintenance/enable_all_plugins.py

##@ Information

info: ## Show repository information
	@echo "=== Repository Information ==="
	@echo "Name: Claude Code Plugin Marketplace (MyClaude)"
	@echo "Version: $$(grep '^version' pyproject.toml | head -1 | sed 's/.*"\(.*\)"/\1/')"
	@echo "Author: Wei Chen"
	@echo "Documentation: https://myclaude.readthedocs.io/en/latest/"
	@echo "Repository: https://github.com/imewei/MyClaude"
	@echo ""
	@echo "=== Statistics ==="
	@echo "Total Plugins: $$(find plugins -maxdepth 1 -type d | tail -n +2 | wc -l | tr -d ' ')"
	@echo "RST Documentation Files: $$(find docs -name '*.rst' -type f 2>/dev/null | wc -l | tr -d ' ')"
	@echo "Python Scripts: $$(find . -name '*.py' -not -path './.venv/*' -not -path './docs/_build/*' | wc -l | tr -d ' ')"
	@echo "Total Lines of Code: $$(find . -name '*.py' -o -name '*.md' -o -name '*.rst' | xargs wc -l 2>/dev/null | tail -1 | awk '{print $$1}')"

version: ## Show current version
	@echo "v$$(grep '^version' pyproject.toml | head -1 | sed 's/.*"\(.*\)"/\1/')"

##@ Advanced Cleaning

clean-tools-output: ## Clean tool output files
	@echo "Cleaning tool outputs..."
	@find tools -name '*.log' -delete 2>/dev/null || true
	@find tools -name '*.tmp' -delete 2>/dev/null || true
	@echo "  ✓ Tool outputs cleaned"

nuke: clean-all clean-tools-output ## Nuclear option: remove everything that can be regenerated
	@echo "⚠️  Nuclear cleanup complete - regenerate docs with 'make docs'"
