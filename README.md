# MemoryPlatform

MemoryPlatform is a component-based memory platform for embodied agents.

## Components

- `memory-kernel/`: independent Memory Kernel, canonical storage, MCP, Milvus, embedding and freeze support.
- `embodiment/rpent/`: RPent runtime and robot integrations. RPent accesses memory only through MCP.
- `integrations/dsh/`: DSH integration and remote validation, developed in later migration cards.
- `contracts/`: mirrors of versioned Episode, DSH Session and MCP contracts owned by `memory_kernel/contracts`.
- `deploy/`: Compose, local-process and release deployment assets.
- `docs/` and `tasks/`: architecture and migration task cards.

## Validation

```bash
make test
make test-memory
make lint
make e2e
make package
```

Memory service can run independently on a remote server or beside RPent on a robot terminal. Both paths use real MCP and independent embedding processes.
