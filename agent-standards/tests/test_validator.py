"""The validator must fail on each kind of defect it claims to catch. Each test breaks a
scratch copy of the repository in one way and checks for the specific error."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
IGNORE = shutil.ignore_patterns(".venv", "__pycache__", ".pytest_cache", "uv.lock", ".DS_Store")


@pytest.fixture
def repo(tmp_path):
    dst = tmp_path / "repo"
    shutil.copytree(REPO, dst, ignore=IGNORE)
    return dst


def validate(root: Path) -> tuple[int, str]:
    r = subprocess.run([sys.executable, "-I", str(root / "scripts/validate_templates.py")],
                       capture_output=True, text=True, check=False)
    return r.returncode, r.stdout


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text, old
    path.write_text(text.replace(old, new, 1))


def test_clean_copy_passes(repo):
    code, out = validate(repo)
    assert code == 0, out


@pytest.mark.parametrize("mutate, expected", [
    (lambda r: edit(r / "profiles/python-jax.md", "- **MUST** split PRNG", "- Split PRNG"),
     "does not start with a bold RFC keyword"),
    (lambda r: edit(r / "profiles/julia-sciml.md", "[JL-14]", "[JL-13]"), "duplicate ID JL-13"),
    (lambda r: edit(r / "profiles/julia-sciml.md", "- **SHOULD** use native loops", "* **SHOULD** use native loops"),
     "use '- ' for rule bullets"),
    (lambda r: edit(r / "policies/verification.md", "Three levels;", "Agents **MUST** respect three levels;"),
     "normative keyword outside a rule bullet"),
    (lambda r: edit(r / "profiles/julia-sciml.md", "[JL-06]", ""), "rule has no trailing [ID]"),
    (lambda r: edit(r / "EVIDENCE.md", "| JX-07 | docs |", "| JX-07 | hearsay |"), "basis 'hearsay'"),
    (lambda r: edit(r / "EVIDENCE.md", "test_JX07_lax_map_batch_size | PASS", "test_JX07_lax_map_batch_size | DONE"),
     "status 'DONE'"),
    (lambda r: edit(r / "EVIDENCE.md", "test_JX07_lax_map_batch_size", "test_JX07_does_not_exist"),
     "probe 'test_JX07_does_not_exist' not found"),
    (lambda r: edit(r / "EVIDENCE.md", "test_JX07_lax_map_batch_size | PASS", "; | PASS"), "probe '' not found"),
    (lambda r: edit(r / "EVIDENCE.md", "test_JX07_lax_map_batch_size | PASS", "jax | PASS"), "probe 'jax' not found"),
    (lambda r: edit(r / "EVIDENCE.md", "test_JX07_lax_map_batch_size | PASS", "test_JX07_lax_map_batch_size | extra | PASS"),
     "row has 6 columns"),
    (lambda r: (r / "profiles/mixed-julia-jax.md").write_text((r / "profiles/mixed-julia-jax.md").read_text() + "x" * 4000),
     "bytes once installed, over Antigravity's"),
    (lambda r: edit(r / "user/core.md", "[U-02]", "[U-99]"), "EQUIVALENTS: U-02 no longer exists"),
    (lambda r: edit(r / "EVIDENCE.md", "test_JX07_lax_map_batch_size | PASS", "test_JX07_lax_map | PASS"),
     "probe 'test_JX07_lax_map' not found"),
    (lambda r: edit(r / "generated/python-jax/AGENTS.md", "\n", "\r\n"), "generated/python-jax/AGENTS.md is stale or missing"),
    (lambda r: edit(r / "EVIDENCE.md", "| JX-07 |", "| JX-99 |"), "no such rule"),
    (lambda r: edit(r / "EVIDENCE.md", "| JX-07 |", "| JX-08 |"), "duplicate row"),
    (lambda r: edit(r / "EVIDENCE.md", "| JX-01 | docs | https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html |",
                    "| JX-01 | docs | Sharp Bits |"), "needs a URL"),
    (lambda r: edit(r / "EVIDENCE.md", "| JL-06 | docs |", "| JL-06 | convention |"), "DOC_ONLY requires basis 'docs'"),
    (lambda r: edit(r / "user/core.md", "every repository.", "every repository and every JAX project."),
     "language-specific term 'JAX'"),
    (lambda r: (r / "user/core.md").write_text((r / "user/core.md").read_text() + "\n" + "x" * 3000),
     "over the 8000-byte budget"),
    (lambda r: edit(r / "profiles/python-jax.md", "Optax", "Optax, Flax NNX"), "is stale or missing"),
    (lambda r: (r / "policies/extra.md").write_text("- **MUST** be rendered. [ZZ-01]\n"), "ZZ-01 is not in any generated file"),
    (lambda r: (r / "adapters/codex.md").write_text("- **MUST** be rendered. [ZZ-02]\n"), "ZZ-02 is not in any generated file"),
    (lambda r: edit(r / "README.md", "| U-02 | NI-01 |", "| U-02 | NI-99 |"), "README.md: refers to NI-99, which is not a rule"),
    (lambda r: (r / "policies/verification.md").write_text((r / "policies/verification.md").read_text() + "  - no keyword or ID\n"),
     "use '- ' for rule bullets, not indented"),
    (lambda r: (r / "generated/python-jax/OLD.md").write_text("leftover"), "is not produced by the generator"),
])
def test_each_defect_is_caught(repo, mutate, expected):
    mutate(repo)
    code, out = validate(repo)
    assert code == 1 and expected in out, out
