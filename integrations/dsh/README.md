# DSH integration

This component connects DSH to Memory MCP without importing Memory Kernel.

## Profiles

- `config/memory-mcp.patch.yml`: Web MCP Manager configuration for local or remote Memory.
- `config/memory-mcp-headless.patch.yml`: static MCP client for headless runs.
- `config/remote-memory.patch.yml`: remote Web example. Replace `MEMORY_SERVER_IP`.
- `config/kimi-model.patch.yml`: real Kimi Coding model route used by the headless smoke.

Set `MEMORY_MCP_URL`, `MEMORY_MCP_TOKEN`, `KIMI_API_KEY`, then run:

```bash
integrations/dsh/tools/dsh-headless.sh \
  'Call mcp__memory__search_dsh_sessions with query_text=deployment and top_k=1.'
```

`episode-writer/` contains a native DSH plugin that listens for `agent/turn-stopping`, reads `.memory/episode.json`, and calls `record_dsh_session` with `MEMORY_MCP_ADMIN_TOKEN`. Merge `episode-writer/cordis.patch.yml` after replacing the absolute plugin path. The model-facing MCP connection should use a reader token; only the writer plugin should hold the admin token.

## Troubleshooting

- `admin_token_required`: the model-facing client is using the reader token. Keep it read-only; configure only `episode-writer` with the admin token.
- `read_only_mode`: the server has `MEMORY_MCP_READ_ONLY=1`. Do not bypass it for evaluation runs.
- A frozen-version write error: select a writable `MEMORY_VERSION`; do not rebuild or modify a frozen collection in place.
- `record_episode` cannot read `run_state_dir`: use a loopback Memory service or an identical shared absolute path. Remote DSH session JSON does not have this restriction.
- Slow first semantic queries: model loading and real embedding can take time on CPU. Keep the configured MCP startup and tool-call timeouts, and check the Memory embedding log for `mock=False`.

Run `make e2e` from the repository root for the complete remote DSH and local RPent acceptance path. It requires a locally installed Memory runtime and the external Qwen model weight.
