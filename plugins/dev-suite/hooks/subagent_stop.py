#!/usr/bin/env python3
"""SubagentStop hook for dev-suite.

Logs subagent completion for dev workflow tracking (agent_name only — this
hook does not parse or validate any test/review payload; no such payload
is available at SubagentStop).
"""

import json
import sys

from _hook_io import get_field, read_payload, untrusted, wrap_context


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

        ctx = f"Dev-suite agent {untrusted(agent_name)} completed."

        result = wrap_context("SubagentStop", ctx)
        json.dump(result, sys.stdout)
    except Exception as e:
        print(f"SubagentStop hook error: {e}", file=sys.stderr)
        json.dump({}, sys.stdout)


if __name__ == "__main__":
    main()
