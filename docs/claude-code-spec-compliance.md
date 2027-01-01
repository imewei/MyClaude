---
orphan: true
---

# Claude Code Plugin Spec Compliance

**Audited against:** Claude Code v2.1.126 (full settings schema)
**Audit method:** Gemini changelog search (4 tool uses) + Codex file audit (1 tool use) + settings schema inspection
**Plugin suite version:** 4.3.0
**Date:** 2026-05-04 (version references re-verified 2026-07-31; skill counts, description lengths and the hook and skill-listing rows 2027-01-01)

---

## Compliance Checklist

| # | Item | Status | Notes |
|---|------|--------|-------|
| 1 | Hook events — deprecated events absent from hooks.json | ✅ Compliant | PreSubagentUse, ExecutionError, PermissionPrompt, ContextOverflow, CostThreshold appear only in docs, the changelog and a test allow-list, never in hooks.json |
| 2 | Hook events — all active events are valid | ✅ Compliant | All 7 events in use (PostToolUse, SessionEnd, SessionStart, Stop, TaskCompleted, UserPromptSubmit, SubagentStop) are confirmed valid in schema |
| 3 | plugin.json required fields present | ✅ Compliant | name, version, description, author, homepage, repository, license, keywords present in all 3 manifests; category is set in `marketplace.json` |
| 4 | Version consistency across all plugin.json | ✅ Compliant | All at 4.3.0 |
| 5 | Agent frontmatter — only valid fields used | ✅ Compliant | All fields confirmed valid by Codex audit; no unknown fields |
| 6 | SKILL.md frontmatter — required fields present, only valid fields used | ✅ Compliant | All skills have name + description; optional fields in use: disable-model-invocation, argument-hint, allowed-tools, compatibility, metadata |
| 7 | Command frontmatter — core fields valid | ✅ Compliant | Only standard fields in use: name, description, argument-hint, allowed-tools, disable-model-invocation |
| 8 | No wildcard tool permissions | ✅ Compliant | No `tools: "*"` in any agent |
| 9 | README version references | ✅ Fixed | Updated v2.1.113 → v2.1.126 in dev-suite, science-suite READMEs (2026-05-02) |
| 10 | v2.1.113→v2.1.126 delta | ✅ Compliant | Zero breaking changes. No new required fields. Three additive capabilities (see below). |
| 11 | skillListingMaxDescChars compliance (default 1536) | ✅ Compliant | Longest skill description: 1215 chars (experiment-designer). Longest agent description: 638 chars (research-expert). No description exceeds the cap for one entry; the budget for the whole list is separate (`skillListingBudgetFraction`). |
| 12 | Hook event coverage vs full schema | ✅ Compliant | Using 7/29 valid events — 22 unused events are optional capabilities, not compliance issues |

**Overall: 12/12 compliant. Zero action items required.**

---

## Full Valid Hook Event List (v2.1.126 schema)

Currently used events marked ✅. Unused but available marked ○.

| Event | Status | Notes |
|-------|--------|-------|
| `SessionStart` | ✅ Used | |
| `SessionEnd` | ✅ Used | |
| `PreToolUse` | ○ Available | Supports `if` conditional filter, `permissionDecision` output |
| `PostToolUse` | ✅ Used | `hookSpecificOutput.updatedToolOutput` now works for ALL tools (v2.1.121) |
| `StopFailure` | ○ Available | output is ignored by Claude Code, so a context hook here does nothing |
| `SubagentStart` | ○ Available | |
| `SubagentStop` | ✅ Used | |
| `PreCompact` | ○ Available | |
| `PostCompact` | ○ Available | |
| `PermissionDenied` | ○ Available | |
| `TaskCreated` | ○ Available | |
| `TaskCompleted` | ✅ Used | |
| `Stop` | ✅ Used | Fires when the main agent finishes responding, not on a user interrupt |
| `PostToolUseFailure` | ○ Available | Fires when a tool call fails — useful for logging/recovery |
| `PostToolBatch` | ○ Available | Fires after a batch of parallel tool calls completes |
| `UserPromptSubmit` | ✅ Used | dev-suite and science-suite inject a one-line hub-skill routing hint only when the prompt matches a hub's domain (at most once per 12 prompts per hub) |
| `UserPromptExpansion` | ○ Available | |
| `PermissionRequest` | ○ Available | Fires before permission prompt — can auto-allow/deny |
| `Notification` | ○ Available | |
| `Setup` | ○ Available | |
| `TeammateIdle` | ○ Available | Fires when a spawned teammate goes idle |
| `Elicitation` | ○ Available | |
| `ElicitationResult` | ○ Available | |
| `ConfigChange` | ○ Available | Fires when settings change |
| `WorktreeCreate` | ○ Available | Replaces the default `git worktree` creation; the hook must return the path of the new worktree |
| `WorktreeRemove` | ○ Available | |
| `InstructionsLoaded` | ○ Available | Fires when CLAUDE.md is loaded |
| `CwdChanged` | ○ Available | Fires when working directory changes |
| `FileChanged` | ○ Available | Fires when a watched file changes |

---

## New Capabilities (v2.1.113 → v2.1.126)

| Capability | Version | Description | Potential use in MyClaude |
|-----------|---------|-------------|--------------------------|
| `"type": "mcp_tool"` hook handler | v2.1.118 | Hooks invoke MCP tools directly | PostToolUse → context-mode MCP to auto-index JAX/Julia outputs |
| `themes/` directory in plugin | v2.1.118 | Plugins can ship named custom themes | "scientific-dark" theme for numerical output |
| `PostToolUse.updatedToolOutput` for all tools | v2.1.121 | Rewrite any tool's output before it hits context | Compress verbose JAX debug output in science-suite hooks |
| `claude_code.skill_activated` OTel event | v2.1.126 | Fires on skill activation — observable only | Feed ctx-insight analytics dashboard |
| Hook `if` conditional filter | schema | Permission-rule syntax filter before subprocess spawns | Reduce hook overhead for non-matching commands |
| Hook `once` option | schema | Hook auto-removes after first execution | Works only for hooks in skill frontmatter |
| Hook `async` / `asyncRewake` | schema | Background hook execution; `asyncRewake` can re-wake model | Long-running post-processing without blocking |
| `skillListingMaxDescChars` setting | schema | Caps description length in skill listing (default: 1536) | All 239 MyClaude skills are within limit ✅ (`routing_checker.py` checks the 44 model-invocable ones) |
| `skillListingBudgetFraction` setting | schema | Context fraction for skill listing (default: 0.01) | Only 44 of the 46 registered skills are listed (`daily-research-journal` and `fix-commit-errors` are user-invoked; sub-skills opt out). Their descriptions are about 21,400 characters, plus 3,300 for 11 commands, so on a 200k-token window the default 1% drops some of them; raise it in your own settings. The plugins set 0.08 in their `settings.json`, but no official page says that Claude Code reads it there |
| `skillOverrides` setting | schema | Per-skill: "name-only", "user-invocable-only", "off" | Does not apply to skills from marketplace plugins; sub-skills use `disable-model-invocation: true` instead |

---

## Recommended Next Actions (optional enhancements, not compliance)

1. **`PostToolUseFailure` hook** — add to science-suite for JAX/Julia tool failures (currently unhandled)
   - ~~`UserPromptSubmit`~~ — done: dev-suite and science-suite both now use it for hub-skill routing reminders
