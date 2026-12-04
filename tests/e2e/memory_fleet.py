# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Verify fleet promotion, isolation, search and demotion over real MCP."""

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
    _session,
    _write_png,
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
    work = Path(tempfile.mkdtemp(prefix="memory-fleet-"))
    runtime: Runtime | None = None
    clients = []
    try:
        service_python = args.service_python.absolute()
        model_dir = args.model_dir.resolve()
        _check_service_python(service_python, model_dir, work)
        sys.path.insert(0, str(ROOT / "memory-kernel"))
        from memory_kernel.embedding.client import EmbeddingClient
        from memory_kernel.episode.milvus_sink import MilvusEpisodeSink
        from memory_kernel.episode.model import Episode, EpisodeAssets
        from memory_kernel.episode.writer import EpisodeWriter
        from memory_kernel.memory.agfs_backend import AGFSBackend

        runtime = Runtime(
            work,
            profile="full",
            robot="robot-a",
            version="fleet-e2e",
            service_python=service_python,
            model_dir=model_dir,
        )
        runtime.initialize()
        (runtime.base / "memory.env").write_text(
            (runtime.base / "memory.env").read_text() + "MEMORY_FLEET_ID=fleet-e2e\n",
            encoding="utf-8",
        )
        runtime.start()
        encoder = EmbeddingClient(f"http://127.0.0.1:{runtime.embedding_port}")
        frame = work / "frame.png"
        _write_png(frame)
        for robot in ("robot-a", "robot-b"):
            root = runtime.base / "data" / "corpus" / robot
            store = AGFSBackend(
                root,
                agfs_endpoint=f"http://127.0.0.1:{runtime.agfs_port}",
                robot=robot,
                record_episodes=True,
            )
            episode = Episode(
                episode_id=f"episode-{robot}",
                cell_tag=f"cell-{robot}",
                robot=robot,
                suite="fleet",
                regime="task",
                task_id=0,
                seed=0,
                task_language="shared successful grasp",
                outcome="success",
                confidence="verified",
                memory_ids=["global_deployment"],
                memory_version="fleet-e2e",
                embedding_model="Qwen3-VL-Embedding-2B@2026.10",
                embodiment_id="dog-v1",
                source_robot=robot,
                fleet_id="fleet-e2e",
                created_at=datetime.now(UTC),
                stats={"elapsed_s": 1, "tool_calls": 1, "output_tokens": 0},
                assets=EpisodeAssets(first_frame=store.put_frame(frame.read_bytes())),
            )
            uri = EpisodeWriter(store).write(episode)
            sink = MilvusEpisodeSink(encoder, memory_root=root)
            sink.upsert(episode, uri)
            assert sink.client.has_collection(collection_name="episodes__fleet_e2e")
            sink.client.flush(collection_name="episodes__fleet_e2e")
            sink.close()
            clients.append(store)

        async def verify() -> None:
            async with _session(runtime.url, ADMIN_TOKEN) as session:
                promoted = await _call(
                    session, "promote_fleet", {"task_family": "global_deployment"}
                )
                assert promoted["status"] == "promoted", promoted
                assert promoted["experience"]["source_robots"] == ["robot-a", "robot-b"]
                fleet = await _call(
                    session,
                    "search_episodes",
                    {"query_text": "shared successful grasp", "scope": "fleet"},
                )
                assert len(fleet["episodes"]) == 1, fleet
                assert fleet["episodes"][0]["source_robots"] == ["robot-a", "robot-b"]
                rebuilt = await _call(session, "rebuild_index", {})
                assert rebuilt["episodes_rebuilt"] == 1, rebuilt
                private = await _call(
                    session,
                    "search_episodes",
                    {"query_text": "shared successful grasp", "scope": "robot"},
                )
                assert "episodes" in private, private
                assert [item["episode_id"] for item in private["episodes"]] == [
                    "episode-robot-a"
                ]
                demoted = await _call(
                    session,
                    "demote_fleet",
                    {"experience_id": promoted["experience"]["experience_id"]},
                )
                assert demoted["status"] == "demoted", demoted
                empty = await _call(
                    session,
                    "search_episodes",
                    {"query_text": "shared successful grasp", "scope": "fleet"},
                )
                assert empty["episodes"] == [], empty

        asyncio.run(verify())
        print("fleet: private isolation, real promotion/search/demote passed")
    except (
        AssertionError,
        KeyError,
        RuntimeError,
        subprocess.TimeoutExpired,
        ExceptionGroup,
    ) as exc:
        if runtime is not None:
            runtime.print_logs()
        print(f"fleet E2E failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        for client in clients:
            client.close()
        if runtime is not None and runtime.base.is_dir():
            subprocess.run(
                [str(runtime.base / "stop.sh")],
                cwd=runtime.base,
                env=runtime.env,
                capture_output=True,
                timeout=60,
            )
        shutil.rmtree(work, ignore_errors=True)
    print("T26 real fleet E2E: all assertions passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
