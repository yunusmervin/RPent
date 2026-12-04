# Docker Compose deployment

The Compose stack runs Memory MCP, Milvus Lite, AGFS and a real Qwen embedding service. The embedding image installs `torch`, `torchvision`, `sentence-transformers` and `socksio`; `mock` is not the default.

## Install and test

```bash
cp /path/to/model.safetensors ../models/Qwen3-VL-Embedding-2B/model.safetensors
./install.sh
./demo.sh
```

`QWEN_MODEL_DIR` can point to a directory containing only `model.safetensors`; the installer completes the other model files from `deploy/models/`.

Defaults:

- robot `dsh`, version `prod-v1`
- AGFS config `agfs-config.dsh.yaml`; use `agfs-config.yaml` for Libero compatibility
- MCP `127.0.0.1:8765`, AGFS `18080`, embedding `8001`
- real embedding `mock=False`

For an existing offline image archive:

```bash
LOAD_IMAGES=1 SKIP_BUILD=1 ./install.sh
```

For a remote DSH server, set `MEMORY_BIND_IP` to this host's private IP and rerun the installer. Only the DSH server should be allowed to reach port 8765.
