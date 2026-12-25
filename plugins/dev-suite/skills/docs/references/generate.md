# Generate

Create comprehensive documentation from scratch using AI-powered code analysis.

## Modes

| Mode | Time | Output |
|------|------|--------|
| Quick | 10-15min | README.md, basic API.md |
| Standard | 20-30min | Complete docs with examples |
| Comprehensive | 40-60min | Full doc site + CI/CD automation |

## Flags

- `--api` - Generate API documentation only
- `--readme` - Generate README only
- `--sphinx` - Generate Sphinx docs (Python)
- `--full` - Generate everything

## Process

1. **Code Analysis**:
   - Identify project type (Python, JS, Go, Rust)
   - Parse structure with AST
   - Extract API endpoints from decorators
   - Extract schemas (Pydantic, TypeScript, OpenAPI)
   - Analyze dependencies and configuration

2. **API Documentation**:
   | Component | Content |
   |-----------|---------|
   | OpenAPI 3.0 | Generated from endpoints |
   | Interactive | Swagger UI, Redoc |
   | Examples | Python, JS, cURL, Go |
   | Authentication | Methods, requirements |
   | Request/Response | Example payloads |

3. **README Generation**:
   | Section | Content |
   |---------|---------|
   | Badges | CI/CD, coverage, version |
   | Overview | 2-3 sentence description |
   | Features | Bulleted list |
   | Installation | Multiple methods |
   | Quick Start | Simple compelling example |
   | Configuration | Environment variables table |
   | Development | Setup and testing |

4. **Architecture Diagrams** (Mermaid):
   - System architecture: Components and connections
   - API flow: Request/response paths
   - Database schema: If applicable
   - Deployment: Infrastructure layout

5. **Sphinx** (Python with `--sphinx`):
   - Keep an existing Sphinx layout. For a new one, generate conf.py with autodoc, next to index.rst
   - Create index.rst with toctree
   - Generate API reference with autosummary
   - Add examples and tutorials
   - Configure theme and deployment

## Output Structure

**API Projects:**
```text
docs/
├── README.md
├── API.md
├── api/ (openapi.json, swagger-ui.html)
├── examples/
└── diagrams/
```

**Python with Sphinx:**
```text
docs/
├── source/ (conf.py, index.rst, api/, examples/)
└── Makefile
```
