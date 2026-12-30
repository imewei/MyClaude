@~/.config/agent-standards/AGENTS.md

## Claude Code

- **SHOULD** use Plan Mode for ambiguous requirements or architectural changes, not for routine edits. [UC-01]
- **MAY** use subagents for independent or context-heavy investigations. **MUST** verify and integrate delegated results yourself. [UC-02]
- **MUST** treat auto memory as a hint: when it conflicts with current repository evidence, the repository wins. [UC-03]
- **MUST NOT** change permission modes, `settings.json`, hooks, or instruction files unless that change is the task. [UC-04]
