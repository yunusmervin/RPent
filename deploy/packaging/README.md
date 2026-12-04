# Release packages

Run `make package` from the repository root. It synchronizes contract mirrors, builds the Memory Kernel and Data Pipeline wheels and both deployment archives using the deployment version in `release.yaml`, then verifies component SHAs and archive boundaries. Build outputs are written to `deploy/dist/` and are excluded from Git.

## Local-process package

`dsh-memory-process-0.2.0.tar.gz` contains the kernel wheel, versioned contracts through the wheel, process scripts, model support files, AGFS/musl and uv. It contains no RPent/DSH source, credentials, runtime data or model weights.

Install on a server without a preinstalled Python/pip:

```bash
tar -xzf dsh-memory-process-0.2.0.tar.gz
cd dsh-memory-process/deploy/process
QWEN_MODEL_DIR=/absolute/path/to/Qwen3-VL-Embedding-2B ./install.sh
./demo.sh
```

The installer uses the bundled wheel. Python, PyTorch and other dependencies are provisioned by uv; `MEMORY_TORCH_WHEEL` can point to a previously downloaded CPU PyTorch wheel when the download site is unavailable. Stop services before `./backup.sh`.

## Offline Docker package

Run `deploy/packaging/build_docker_package.sh` separately when only the Docker archive is needed. It requires the four deployment images and writes `dsh-memory-docker-0.2.0.tar.gz` plus a SHA256 file. The archive includes Compose configuration, MCP bootstrap/smoke tools, model support files and `images/memory-stack.tar`; it excludes `memory.env`, data, logs and `model.safetensors`.

Install on an offline server:

```bash
tar -xzf dsh-memory-docker-0.2.0.tar.gz
cd dsh-memory-docker
LOAD_IMAGES=1 SKIP_BUILD=1 QWEN_MODEL_DIR=/absolute/path/to/Qwen3-VL-Embedding-2B ./install.sh
./demo.sh
```

`LOAD_IMAGES=1` loads the bundled images. `SKIP_BUILD=1` prevents image builds and dependency installation. Only the Qwen model weight needs to be supplied separately; other model files are copied from `models/`.
