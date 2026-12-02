# Offline Docker package

Run `build_docker_package.sh` on a machine that already has the four deployment images. It writes `deploy/dist/dsh-memory-docker-0.2.0.tar.gz` and a SHA256 file.

The package includes the Compose configuration, MCP bootstrap/smoke tools, model support files and `images/memory-stack.tar`. It excludes `memory.env`, data, logs and `model.safetensors`.

Install on an offline server:

```bash
tar -xzf dsh-memory-docker-0.2.0.tar.gz
cd dsh-memory-docker
LOAD_IMAGES=1 SKIP_BUILD=1 ./install.sh
./demo.sh
```

`LOAD_IMAGES=1` loads the bundled images. `SKIP_BUILD=1` prevents any image build or dependency installation. Only the Qwen model weight needs to be supplied separately; other model files are copied from `models/`.
