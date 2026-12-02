# Deployment components

- `compose/`: four-service Docker deployment and demo.
- `process/`: user-space deployment using bundled uv, AGFS and local Milvus Lite.
- `models/`: Qwen support files; `model.safetensors` is intentionally excluded.
- `packaging/`: offline Docker image/package assembly.
- `../third_party/`: AGFS, musl and uv binaries with attribution.

Both deployment forms share the same Memory Kernel release, model directory semantics and `record_dsh_session` / `search_dsh_sessions` / `read_dsh_session` tools. DSH and RPent reach Memory only through MCP.
