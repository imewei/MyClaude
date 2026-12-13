# Launch flags

Why each part of the dispatch block in `SKILL.md` section 4 is there. Read this before changing a launch line, or when one is rejected.

- `env "PATH=$PATH"`: `hc` starts programs with its own login environment, which may not find `codex` or `node`.
- `--no-daemon`: without it Codex runs its commands outside `hc`.
- `--disable hooks`: a trusted Codex hook runs outside the read-only sandbox, and a new or changed one stops the launch at a trust question.
- `--disable apps` and `plugins`, `web_search="disabled"`, and `mcp_servers.<name>.enabled=false`: connectors (GitHub, Google Drive and others can write), web search and MCP servers all run outside the sandbox. Overriding the whole `mcp_servers` table does not remove them. If Codex rejects a feature name, check `codex features list`.
- `--settings`: the user's saved `agy` settings may auto-approve everything. Deny rules hold in every mode and these apply to this session only. `--mode plan` and `--sandbox` are not substitutes.
- The task goes on the launch line, because a send to a booting agent can be dropped.
