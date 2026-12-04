# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Exercise outbox sync and hot-window restore using real services and embedding."""

from __future__ import annotations

import argparse
import asyncio
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from memory_dual_path import (
    ADMIN_TOKEN,
    PROCESS,
    ROOT,
    Runtime,
    _call,
    _check_service_python,
    _find_episode,
    _record_rpent_episode,
    _session,
)

UTC = timezone.utc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--service-python",
        type=Path,
        default=PROCESS / ".venv" / "bin" / "python",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=ROOT / "deploy" / "models" / "Qwen3-VL-Embedding-2B",
    )
    args = parser.parse_args()
    work = Path(tempfile.mkdtemp(prefix="memory-sync-hot-window-"))
    runtimes: list[Runtime] = []
    try:
        service_python = args.service_python.absolute()
        model_dir = args.model_dir.resolve()
        _check_service_python(service_python, model_dir, work)
        sys.path.insert(0, str(ROOT / "memory-kernel"))
        from memory_kernel.hot_window import filter_snapshot
        from memory_kernel.sync.snapshot import publish_snapshot
        from memory_kernel.sync.uploader import McpIngestor, upload_outbox

        remote = Runtime(
            work,
            profile="full",
            robot="libero",
            version="sync-e2e",
            service_python=service_python,
            model_dir=model_dir,
        )
        edge = Runtime(
            work / "edge-original",
            profile="edge",
            robot="libero",
            version="sync-e2e",
            service_python=service_python,
            model_dir=model_dir,
        )
        restored = Runtime(
            work / "edge-restored",
            profile="edge",
            robot="libero",
            version="sync-e2e",
            service_python=service_python,
            model_dir=model_dir,
        )
        runtimes = [remote, edge, restored]
        remote.initialize()
        edge.initialize()
        remote.start()
        edge.start()
        episode = _record_rpent_episode(edge)
        assert episode["result"]["embedding_pending"] is False, episode
        edge.stop()

        ingestor = McpIngestor(
            url=remote.url,
            token=ADMIN_TOKEN,
            agfs_endpoint=f"http://127.0.0.1:{remote.agfs_port}",
        )
        root = edge.base / "data" / "corpus" / "libero"
        uploaded = upload_outbox(root, ingestor)
        assert uploaded["uploaded"] == 1, uploaded
        assert uploaded["pending"] == 0, uploaded
        assert upload_outbox(root, ingestor)["uploaded"] == 0
        asyncio.run(_find_episode(remote, episode))
        print("sync upload: frame, Episode, idempotence and remote search passed")
        remote.stop()

        package = work / "full-snapshot.tar.gz"
        publish_snapshot(
            remote.base / "data" / "corpus" / "libero",
            memory_version="sync-e2e",
            output=package,
            milvus_uri=str(remote.base / "data" / "milvus" / "episodes.db"),
        )
        filtered = filter_snapshot(
            package,
            work / "hot-snapshot.tar.gz",
            task_families={"global_deployment"},
            now=datetime.now(UTC),
        )
        remote.stop()
        apply_root = restored.base / "data" / "corpus" / "libero"
        apply_root.parent.mkdir(parents=True, exist_ok=True)
        from memory_kernel.sync.snapshot import apply_snapshot

        apply_snapshot(filtered, apply_root)
        restored.initialize()
        restored.start()

        async def rebuild() -> None:
            async with _session(restored.url, ADMIN_TOKEN) as session:
                rebuilt = await _call(session, "rebuild_index", {})
                assert rebuilt["episodes_rebuilt"] == 1, rebuilt

        asyncio.run(rebuild())
        asyncio.run(_find_episode(restored, episode))
        restored.stop()
        print("hot window: publish, filter, atomic apply and offline search passed")
    except (AssertionError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
        for runtime in runtimes:
            runtime.print_logs()
        print(
            f"sync/hot-window E2E failed: {type(exc).__name__}: {exc}", file=sys.stderr
        )
        return 1
    finally:
        for runtime in reversed(runtimes):
            if runtime.base.is_dir():
                subprocess.run(
                    [str(runtime.base / "stop.sh")],
                    cwd=runtime.base,
                    env=runtime.env,
                    capture_output=True,
                    timeout=60,
                )
        shutil.rmtree(work, ignore_errors=True)
    print("T23/T24 real sync and hot-window E2E: all assertions passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
