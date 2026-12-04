# Deployment components

- `compose/`: four-service Docker deployment and demo.
- `process/`: user-space deployment using bundled uv, AGFS and local Milvus Lite.
- `models/`: Qwen support files; `model.safetensors` is intentionally excluded.
- `packaging/`: offline Docker image/package assembly.
- `../third_party/`: AGFS, musl and uv binaries with attribution.

Both deployment forms share the same Memory Kernel release, model directory semantics and `record_dsh_session` / `search_dsh_sessions` / `read_dsh_session` tools. DSH and RPent reach Memory only through MCP.

## Real dual-path acceptance

Install the local-process runtime and place `model.safetensors` in the model directory, then run `make e2e` from the repository root. In addition to the legacy T14 regression, this starts isolated full and edge runtimes with real HTTP MCP and real embedding, verifies DSH and RPent writes/search/readback, and exercises restart, backup, rebuild, read-only and freeze guards. Override `E2E_SERVICE_PYTHON` or `E2E_MODEL_DIR` when using another installed runtime or model directory.

## Build release packages

Run `make package` from the repository root. It builds the kernel wheel and both process and Docker archives under `deploy/dist/`. The process archive installs from its bundled wheel without RPent/DSH source; the Docker archive supports offline image loading. Neither archive contains credentials, runtime data or model weights. See `packaging/README.md` for installation commands.
