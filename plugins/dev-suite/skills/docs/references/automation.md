# Automation (Comprehensive Mode)

## GitHub Actions
```yaml
name: Generate Docs
on:
  push:
    paths: ['src/**', 'docs/**']  # layout from generate.md: conf.py in docs/, sources in docs/source/
jobs:
  generate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: pip install sphinx
      - run: sphinx-build -b html -c docs docs/source docs/build
```

## Pre-commit
```yaml
repos:
  - repo: local
    hooks:
      - id: doc-coverage
        name: docstring coverage
        language: system
        pass_filenames: false
        entry: docstr-coverage --fail-under 80 --exclude ".*/tests"
```
