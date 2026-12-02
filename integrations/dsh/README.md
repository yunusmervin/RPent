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
