"""Julia examples in the plugins must not break rules that agent-standards sets for the same agents."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RULES = {
    "JL-09": r"[!=]=\s*(?:SciMLBase\.)?ReturnCode\.Success\b",
    "JL-03": r"function [^\n]*::(?:Vector|Matrix|Array)\{Float64\b",
    "JL-15": r"\b\d+\.\d+f0\b",
}


def julia_code():
    for path in sorted((ROOT / "plugins").rglob("*")):
        if path.suffix == ".jl":
            yield path, path.read_text(encoding="utf-8")
        elif path.suffix == ".md":
            for block in re.findall(r"```julia\n(.*?)```", path.read_text(encoding="utf-8"), re.DOTALL):
                yield path, block


@pytest.mark.parametrize("rule", RULES)
def test_julia_examples_follow(rule):
    standard = (ROOT / "agent-standards/profiles/julia-sciml.md").read_text(encoding="utf-8")
    assert f"[{rule}]" in standard
    bad = [
        f"{path.relative_to(ROOT)}: {line.strip()}"
        for path, code in julia_code()
        for line in code.splitlines()
        if re.search(RULES[rule], line.split("#", 1)[0])
    ]
    assert not bad, f"{rule}:\n" + "\n".join(bad)
