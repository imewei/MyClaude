#!/usr/bin/env python3
"""SubagentStop hook for dev-suite.

Logs subagent completion for dev workflow tracking (agent_name only — this
hook does not parse or validate any test/review payload; no such payload
is available at SubagentStop).

Also guards three-brain against fabricated reviews: if the subagent's own
transcript presents itself as a Codex or OMP review but contains no Bash
command naming that CLI, flag it (the skill's rule is otherwise prose only).
This is a text-scan heuristic on the transcript, not a structured tool-call
ledger; upgrade if false negatives show up in practice.
"""

import json
import re
import sys
from pathlib import Path

from _hook_io import get_field, read_payload, untrusted, wrap_context

# The headings three-brain's report format uses (SKILL.md, "Clean up and
# report"), plus the older "Content Review" variants.
CLAIMS_CODEX_RE = re.compile(r"\bCodex (?:Code|Content) Review\b", re.IGNORECASE)
CLAIMS_OMP_RE = re.compile(r"\bOMP (?:Code|Content) Review\b", re.IGNORECASE)
# `(?:[^"\\]|\\.)*` (not `[^"]*`) so a JSON-escaped quote inside an earlier
# argument (e.g. `codex exec --prompt \"review\"`) doesn't terminate the
# match before reaching "codex"/"omp".
CODEX_CMD_RE = re.compile(r'"command"\s*:\s*"(?:[^"\\]|\\.)*\bcodex\b', re.IGNORECASE)
OMP_CMD_RE = re.compile(r'"command"\s*:\s*"(?:[^"\\]|\\.)*\bomp\b', re.IGNORECASE)


def check_reviewer_transcript(transcript_path: str) -> str | None:
    """Flag a reviewer transcript that claims a Codex/OMP review without
    ever calling the CLI. Returns None if unreadable, irrelevant, or clean."""
    if not transcript_path:
        return None
    path = Path(transcript_path)
    if not path.is_file():
        print(f"SubagentStop: transcript_path not found: {path}", file=sys.stderr)
        return None
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError as e:
        print(f"SubagentStop: could not read transcript {path}: {e}", file=sys.stderr)
        return None

    claims_codex = CLAIMS_CODEX_RE.search(text) is not None
    claims_omp = CLAIMS_OMP_RE.search(text) is not None
    if not (claims_codex or claims_omp):
        return None

    missing = []
    if claims_codex and not CODEX_CMD_RE.search(text):
        missing.append("Codex")
    if claims_omp and not OMP_CMD_RE.search(text):
        missing.append("OMP")
    if not missing:
        return None

    names = "/".join(missing)
    return (
        f"three-brain integrity check: this subagent's transcript presents a {names} "
        f"Review section, but no Bash call to the {names.lower()} CLI was found "
        "in its transcript. Do not present this as an external-model review — "
        "relabel it '[Claude Fallback]' unless the CLI invocation is confirmed."
    )


def main() -> None:
    """Log subagent completion for dev workflow tracking."""
    try:
        payload = read_payload()
        # Claude Code's SubagentStop payload names the agent in `agent_type`; the
        # other keys are kept for older payload shapes and manual invocation.
        agent_name = get_field(
            payload,
            "agent_type",
            "agent_name",
            "subagent_type",
            "agent",
            "name",
            env_fallback="AGENT_NAME",
        )
        # `transcript_path` is the *parent* session's transcript. The subagent's
        # own transcript — the one whose claimed reviews we are checking — is
        # `agent_transcript_path`. Scanning the parent would match claims and CLI
        # calls from any earlier turn.
        transcript_path = get_field(payload, "agent_transcript_path", "transcript_path", default="")

        ctx = f"Dev-suite agent {untrusted(agent_name)} completed."
        flag = check_reviewer_transcript(transcript_path)
        if flag:
            ctx += f"\n\n{flag}"

        result = wrap_context("SubagentStop", ctx)
        json.dump(result, sys.stdout)
    except Exception as e:
        print(f"SubagentStop hook error: {e}", file=sys.stderr)
        json.dump({}, sys.stdout)


if __name__ == "__main__":
    main()
