#!/usr/bin/env python3
"""SubagentStop hook for research-suite.

Gates on the STOPPED subagent's identity. Only fires artifact-check logic for
research-spark-orchestrator. `scientific-review` is registered as a *skill*
(.claude-plugin/plugin.json's "skills" array), not an agent — it loads via the
Skill tool in the main session, never via Task-based subagent spawn, so
SubagentStop can never see agent_type == "scientific-review". That branch used
to exist here as dead code; the review-completeness check for that track now
lives in post_tool_use.py, gated on the actual Write of the deliverable file.

All other agent types exit silently with no output.
"""

import json
import re
import sys
from pathlib import Path

import _hook_io

# Canonical artifact expected once a stage NUMBER appears in stages_completed
# in _state.yaml (schema 2: nine stages, one artifact each; the optional
# theory and prototype tracks are unnumbered and never appear here).
#
# NOTE: current_stage is the stage IN PROGRESS, not yet done: the orchestrator
# SKILL.md pairs `current_stage: 4` with `stages_completed: [1, 2, 3]`, where
# stage 4's artifact does not exist yet. Checking current_stage's artifact
# would false-flag every normal mid-pipeline advance. stages_completed is the
# actual "done" set.
STAGE_ARTIFACTS = {
    1: ["01_primitives.md"],
    2: ["02_map.md"],
    3: ["03_candidates.md"],
    4: ["04_landscape.md"],
    5: ["05_selection.md"],
    6: ["06_argument.md"],
    7: ["07_architecture.md"],
    8: ["08_evidence.md"],
    9: ["09_review.md"],
}

# Workspaces created before schema 2 (no `schema: 2` line) used eight stages
# with different artifact names; verify them against the old map so an
# in-flight project is not false-flagged.
LEGACY_STAGE_ARTIFACTS = {
    1: ["01_spark.md"],
    2: ["02_landscape.md"],
    3: ["03_claim.md"],
    4: ["04_theory.md"],
    5: ["04_theory.md", "05_formalism.tex"],
    6: ["06_prototype.md"],
    7: ["07_plan.md"],
    8: ["08_premortem.md"],
}

ORCHESTRATOR = "research-spark-orchestrator"
_SCHEMA_2_RE = re.compile(r"^\s*schema:\s*2\b", re.MULTILINE)


def _stage_map(state_path: Path) -> dict[int, list[str]]:
    try:
        text = state_path.read_text(encoding="utf-8")
    except OSError:
        return STAGE_ARTIFACTS
    return STAGE_ARTIFACTS if _SCHEMA_2_RE.search(text) else LEGACY_STAGE_ARTIFACTS


def check_artifacts(cwd: str) -> tuple[str | None, bool]:
    """Real filesystem check replacing self-attestation; returns (report, all artifacts in place).

    Reads the actual stages_completed from each _state.yaml found under cwd
    and stats the canonical artifact path directly, instead of asking the
    model to eyeball its own transcript for a stage-completion marker.
    """
    lines = []
    ok = True
    for state_path in _hook_io.find_state_files(cwd):
        stage_map = _stage_map(state_path)
        completed, invalid = _hook_io.read_stages_completed_checked(state_path, max(stage_map))
        if invalid:
            ok = False
            lines.append(
                f"{_hook_io.untrusted(state_path.parent.name or str(state_path.parent))}: _state.yaml "
                f"stages_completed is invalid ({_hook_io.untrusted(invalid)}); fix it to a list of "
                f"stage numbers 1-{max(stage_map)} before reporting any stage complete."
            )
            continue
        if not completed:
            continue
        stage = max(completed)
        if stage not in stage_map:
            continue
        artifacts_dir = state_path.parent / "artifacts"
        missing = [name for name in stage_map[stage] if not (artifacts_dir / name).is_file()]
        project = state_path.parent.name or str(state_path.parent)
        if missing:
            ok = False
            lines.append(
                f"{_hook_io.untrusted(project)}: _state.yaml lists stage {stage} as completed but "
                f"{', '.join(_hook_io.untrusted(m) for m in missing)} not found in {_hook_io.untrusted(str(artifacts_dir))}/ — "
                "do not report this stage complete until the artifact exists on disk."
            )
        else:
            lines.append(f"{_hook_io.untrusted(project)}: stage {stage} artifact(s) verified present on disk.")
    return ("\n".join(lines) if lines else None), ok


def main() -> None:
    try:
        payload = _hook_io.read_payload()
        agent_type = _hook_io.get_field(
            payload,
            "subagent_type",
            "agent_type",
            "agent_name",
            "matcher_input",
            default="",
        ).strip()

        # Installed plugin agents report a scoped name (`<plugin>:<agent>`).
        if agent_type != ORCHESTRATOR and not agent_type.endswith(":" + ORCHESTRATOR):
            sys.exit(0)

        cwd = _hook_io.get_field(payload, "cwd", default="")
        ctx, ok = check_artifacts(cwd) if cwd else (None, True)
        if ctx and not ok and not payload.get("stop_hook_active"):
            # Only a block reaches the agent; systemMessage is shown to the user alone.
            json.dump({"decision": "block", "reason": f"For the project you worked on, fix this before you stop; ignore the others.\n{ctx}"}, sys.stdout)
        elif ctx:
            result = _hook_io.wrap_context("SubagentStop", ctx)
            json.dump(result, sys.stdout)
        else:
            sys.exit(0)
    except Exception as e:
        print(f"SubagentStop hook error: {e}", file=sys.stderr)
        json.dump(
            {},
            sys.stdout,
        )


if __name__ == "__main__":
    main()
