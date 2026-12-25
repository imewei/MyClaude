#!/usr/bin/env python3
"""UserPromptSubmit hook for dev-suite: a conditional routing hint.

A skill-comply run (an external plugin, not in this repo) found models jump straight to
Bash/Write/Edit without checking whether a specialized hub skill applies. A standing reminder
fixed that but cost ~120 tokens on every prompt. This hook injects one short line only when the
prompt matches a hub's domain, names just the matching hubs, and repeats a hub's hint only after
REPEAT_AFTER prompts. Prompts that start with "/" (explicit commands) are left alone.
"""

SUITE = "dev-suite"
FALLBACK = "dev-hub"
HUBS = {
    "architecture-and-infra": r"(?:software|system|service|application) architect|microservice|monorepo|system design|docker|kubernetes|\bk8s\b|terraform|\bhelm\b|\bcontaineri[sz]|\bcontainer (?:image|build|exit|crash|fail)|\bcli\b",
    "backend-patterns": r"\brest(?:ful)? api|\brestful\b|\bapi (?:design|endpoint|version)|graphql|websocket|\bnode\.?js\b|\bexpress\.?js\b|fastapi|asyncio|message queue|kafka|rabbitmq|\bbackend (?:api|service|server)",
    "ci-cd-pipelines": r"\bci/?cd\b|\bci (?:run|job|fail|build|log|pipeline)|github actions|gitlab[- ]ci|(?:build|deploy(?:ment)?|release) pipeline|workflow file|\bdeploy|release process|\bcanary\b|blue-green",
    "data-and-security": r"\bdatabase|\bschema (?:for|design|migration)|\bsql\b|postgres|mysql|\bredis\b|\bcach(?:e|ing)\b|elasticsearch|\bauth(?:entication|orization)?\b|oauth|\bjwt\b|\bsecrets?\b|vulnerabilit|owasp|encrypt|\bsecurity\b",
    "dev-workflows": r"\bgit\b|(?:feature|release|topic) branch|branching|merge (?:this|the|my) branch|\brebase|merge conflict|pull request|\bprs?\b|changelog|airflow|\bdag\b|docstring|\breadme\b|\bdebug|stack ?trace|\bnans?\b|\btracer ?(?:error|leak|bool|array)|ConcretizationTypeError|code_warntype|type[- ](?:instability|unstable)",
    "observability-and-sre": r"prometheus|grafana|distributed tracing|opentelemetry|\botel\b|\bslos?\b|\bslis?\b|observability|incident (?:response|report|review)|postmortem|\balert(?:ing|s| rule| (?:for|when|on)\b)|\bp9[59]\b|on-?call",
    "testing-and-quality": r"(?:unit|integration|regression)[- ]tests?|test (?:suite|coverage|strategy)|(?:write|add|run|fix|failing|flaky) (?:the |a |all |some |more )?tests?\b|tests? (?:are |is |keep )?(?:fail|pass|broken|flaky)|pytest|\be2e\b|end-to-end test|playwright|cypress|code coverage|\btdd\b|(?:code|pr) review|review (?:this|my|the) (?:pr\b|pull|code|diff|change)|\blint",
}

import json
import os
import re
import sys
import tempfile
from pathlib import Path

from _hook_io import get_field, read_payload, wrap_context

REPEAT_AFTER = 12  # prompts before the same hub is hinted again
MAX_HUBS = 3
# Claude Code submits background-task results as prompts; nobody asked for what they mention.
NOTIFICATION = re.compile(r"<task-notification>.*?(?:</task-notification>|\Z)", re.DOTALL)

PATTERNS = {hub: re.compile(rx, re.IGNORECASE) for hub, rx in HUBS.items()}


def classify(prompt: str) -> list[str]:
    """Hubs whose domain the prompt touches, best match first."""
    scores = {hub: len(rx.findall(prompt)) for hub, rx in PATTERNS.items()}
    return [h for h, n in sorted(scores.items(), key=lambda kv: -kv[1]) if n][:MAX_HUBS]


def due_hubs(matched: list[str], session_id: str) -> list[str]:
    """Matched hubs not hinted in the last REPEAT_AFTER prompts of this session (state lives in the temp dir)."""
    uid = getattr(os, "getuid", lambda: 0)()
    base = Path(os.environ.get("MYCLAUDE_HINT_DIR") or tempfile.gettempdir()) / f"myclaude-route-hints-{uid}"
    try:
        base.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError:
        return matched  # no writable state: hint every time rather than fail the prompt
    path = base / f"{SUITE}-{re.sub(r'[^A-Za-z0-9_.-]', '_', session_id)[:80]}.json"
    try:
        state = json.loads(path.read_text())
    except (OSError, ValueError):
        state = {}
    n = int(state.get("n", 0)) + 1
    last = state.get("last", {})
    due = [h for h in matched if n - int(last.get(h, -REPEAT_AFTER)) >= REPEAT_AFTER]
    last.update({h: n for h in due})
    try:
        path.write_text(json.dumps({"n": n, "last": last}))
    except OSError:
        pass  # state is a convenience; a failed write only means the hint may repeat
    return due


def main() -> None:
    try:
        payload = read_payload()
        prompt = payload.get("prompt")
        result: dict = {}
        if isinstance(prompt, str):
            prompt = NOTIFICATION.sub("", prompt)
        if isinstance(prompt, str) and prompt.strip() and not prompt.lstrip().startswith("/"):
            hubs = due_hubs(classify(prompt), get_field(payload, "session_id", default="unknown"))
            if hubs:
                hint = (
                    f"Routing hint: this touches {', '.join(f'{SUITE}:{h}' for h in hubs)}. "
                    f"Load the matching hub skill before implementing ({SUITE}:{FALLBACK} if unsure)."
                )
                result.update(wrap_context("UserPromptSubmit", hint))
        json.dump(result, sys.stdout)
    except Exception as e:
        print(f"UserPromptSubmit hook error: {e}", file=sys.stderr)
        json.dump({}, sys.stdout)


if __name__ == "__main__":
    main()
