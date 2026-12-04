# Local-process deployment

完整的 DSH/RPent 配置与 MCP 调用说明见 [使用说明书.md](使用说明书.md)。

No Docker daemon is required. AGFS and its musl runtime are included in `third_party/`; bundled uv provisions Python 3.11 and runs `uv pip`. Source checkouts install Memory Kernel from `memory-kernel/`; release packages install the bundled wheel without requiring RPent/DSH source. `MEMORY_TORCH_WHEEL` can reuse an existing CPU PyTorch wheel. `MEMORY_UV_CACHE_DIR` and `MEMORY_UV_PYTHON_INSTALL_DIR` can reuse an existing uv dependency cache and Python installation.

## Install and test

```bash
cp /path/to/model.safetensors ../models/Qwen3-VL-Embedding-2B/model.safetensors
./install.sh
./demo.sh
```

Or point `QWEN_MODEL_DIR` at a directory that contains only `model.safetensors`; the installer copies the remaining model files from `deploy/models/`.

The installer initializes canonical data and a local Milvus Lite database. The default `full` profile starts AGFS, embedding and Memory MCP in the background.

For an RPent dog-side instance, set `MEMORY_PROFILE=edge`, a robot-specific `MEMORY_ROBOT`, and `MEMORY_MCP_HOST=127.0.0.1` in `memory.env`. Edge skips AGFS, reads `agfs://frames/...` through the robot's LocalFS `_internal/agfs` directory, appends episode references to `_internal/outbox/`, and rejects `merge_memory`. Its demo records and semantically retrieves an Episode using the real local embedding, then stops and restarts the services and verifies persistence.

```bash
./status.sh
./stop.sh
./backup.sh   # requires stopped services; writes data-only archive and SHA256
./start.sh
```

`MEMORY_MCP_HOST=0.0.0.0` allows remote DSH access. Use a firewall or HTTPS reverse proxy for untrusted networks. Reader/admin tokens are generated when missing and never use fixed defaults.
