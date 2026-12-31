# Launch blocks

Run only the blocks for the reviewers in the roster, each in one Bash call (arrays do not survive between calls). Every reviewer starts as a background child terminal with `--cwd "$REVIEW"`, its task on the launch line (a send to a booting agent can be dropped), and `env "PATH=$PATH"` (`hc` starts programs with its own login environment, which may not find `codex` or `node`). Check first that each prompt file exists.

```bash
REVIEW="<review worktree>"; RUN="$REVIEW/.run"
[ -s "$RUN/<agent>.md" ] || { echo "missing prompt file in RUN=$RUN: nothing started"; exit 1; }
```

## agy

The user's saved `agy` settings may auto-approve everything. Deny rules hold in every mode and `--settings` applies to this session only (it takes inline JSON or a file path). `--mode plan` and `--sandbox` are not substitutes.

```bash
REVIEW="<review worktree>"; RUN="$REVIEW/.run"
printf '%s' '{"agentMode":"","toolPermission":"request-review","allowNonWorkspaceAccess":false,"permissions":{"deny":["write_file(*)","command(*)","unsandboxed(*)","mcp(*)","read_url(*)","execute_url(*)","download_url(*)"]}}' > "$RUN/agy-settings.json"
hc run --bg --name "hr-agy-$HC_TERMINAL_ID" --label owner=herdr-review --cwd "$REVIEW" \
  env "PATH=$PATH" agy --settings "$RUN/agy-settings.json" -i "$(cat "$RUN/agy.md")"
```

`agy` may default to a Claude model, the lead's own family. To keep model diversity, add `--model <a non-Anthropic model from agy --help>` and say which one in the report.

## omp

Run live once under `hc` (2026-12-18, through the herdr-flow transport, same flags): it started and took the prompt, but it ran on a retired model (`410 Gone`) because `GEMINI_API_KEY`, which its own default needs, was not in the `hc` terminal's environment, so no review finished. Confirm the first launch on screen. `--tools` limits OMP's built-in tools to reading, so it has no shell; `--only-mcp` loads only the named servers, so a name that matches none loads none; `--no-lsp` drops LSP tools. Do not add `--no-tools` or `--no-extensions`: Herdr reads OMP's state through an extension. Omit a flag the installed version rejects (`omp --help`) and list it in the report as not enforced.

```bash
REVIEW="<review worktree>"; RUN="$REVIEW/.run"
hc run --bg --name "hr-omp-$HC_TERMINAL_ID" --label owner=herdr-review --cwd "$REVIEW" \
  env "PATH=$PATH" omp --tools=read,grep,glob --no-lsp --only-mcp=herdr-review-none "$(cat "$RUN/omp.md")"
```
No `--model` is passed, so OMP uses its own default. If OMP runs on an unexpected or retired model, check that the API key its default needs is in the terminal's environment: an `hc` terminal does not read `.zshrc`, and `/login` in OMP stores a key where it finds it.

## codex

```bash
REVIEW="<review worktree>"; RUN="$REVIEW/.run"
OFF=(); for f in hooks apps plugins browser_use browser_use_external computer_use in_app_browser image_generation; do OFF+=(--disable $f); done
json=$(codex "${OFF[@]}" mcp list --json) && jq -es 'length == 1 and (.[0] | type == "array" and all(.[]; .name | type == "string"))' <<<"$json" >/dev/null ||
  { echo "cannot read the MCP server list: nothing started"; exit 1; }
MCP=(); for s in $(jq -r '.[].name' <<<"$json"); do case $s in *[!A-Za-z0-9_-]*) echo "unsafe MCP server name: $s"; exit 1;; esac; MCP+=(-c "mcp_servers.$s.enabled=false"); done
hc run --bg --name "hr-codex-$HC_TERMINAL_ID" --label owner=herdr-review --cwd "$REVIEW" \
  env "PATH=$PATH" codex --no-daemon --sandbox read-only --ask-for-approval never "${OFF[@]}" "${MCP[@]}" -c 'web_search="disabled"' --no-alt-screen "$(cat "$RUN/codex.md")"
```

- `--no-daemon`: without it Codex runs its commands outside `hc`.
- `--disable hooks`: a trusted Codex hook runs outside the read-only sandbox, and a new or changed one stops the launch at a trust question.
- `--disable apps` and `plugins`, `web_search="disabled"`, `mcp_servers.<name>.enabled=false`: connectors (GitHub and Google Drive can write), web search and MCP servers all run outside the sandbox. Overriding the whole `mcp_servers` table does not remove them. The list is read with the same `--disable` flags, because Codex rejects an `enabled=false` for a server that only a disabled plugin or app provides ("invalid transport"). If Codex rejects a feature name, check `codex features list`.
- If Codex's sandbox fails to start, do not switch to `danger-full-access`: tell the user and ask.

A restriction that cannot be applied goes in the report. Never relaunch with fewer restrictions without telling the user.
