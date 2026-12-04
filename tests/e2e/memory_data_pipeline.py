# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Verify lake isolation and curated Episode return over real MCP and embedding."""

from __future__ import annotations

import argparse
import asyncio
import json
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
    _check_service_python,
    _find_episode,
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
    parser.add_argument("--sam3-endpoint")
    args = parser.parse_args()
    work = Path(tempfile.mkdtemp(prefix="memory-data-pipeline-"))
    runtime: Runtime | None = None
    sink = None
    try:
        service_python = args.service_python.absolute()
        model_dir = args.model_dir.resolve()
        _check_service_python(service_python, model_dir, work)
        sys.path.insert(0, str(ROOT / "data-pipeline"))
        from memory_data_pipeline.clients import EmbeddingClient, McpCuratedWriter
        from memory_data_pipeline.milvus_sink import (
            MilvusLakeSink,
            lake_collection_name,
        )
        from memory_data_pipeline.pipeline import DataPipeline
        from memory_data_pipeline.store import LakeStore

        runtime = Runtime(
            work,
            profile="full",
            robot="libero",
            version="lake-e2e",
            service_python=service_python,
            model_dir=model_dir,
        )
        runtime.initialize()
        runtime.start()
        root = runtime.base / "data" / "corpus" / "libero" / "_internal" / "agfs"
        sink = MilvusLakeSink(runtime.base / "data" / "milvus" / "lake.db")
        pipeline = DataPipeline(
            LakeStore(root, "lake-e2e"),
            sink=sink,
            encoder=EmbeddingClient(f"http://127.0.0.1:{runtime.embedding_port}"),
            curated_writer=McpCuratedWriter(
                url=runtime.url, admin_token=ADMIN_TOKEN
            ),
        )
        frame = work / "frame.png"
        _write_png(frame)
        captured = datetime.now(UTC)
        asset, created = pipeline.ingest(
            frame.read_bytes(),
            source_robot="libero",
            captured_at=captured,
            media_type="image/png",
        )
        _, duplicate = pipeline.ingest(
            frame.read_bytes(),
            source_robot="robot-b",
            captured_at=captured,
            media_type="image/png",
        )
        assert created and not duplicate
        assert len(pipeline.store.list()) == 1
        pipeline.review(asset.asset_id, approved=True, reviewer="operator")
        result = pipeline.curate(asset.asset_id, task_language="curated lake image")
        assert result["episode_id"] == asset.asset_id, result
        episode = {
            "episode_id": asset.asset_id,
            "task_language": "curated lake image",
        }
        asyncio.run(_find_episode(runtime, episode))
        rows = sink.client.query(
            collection_name=lake_collection_name("lake-e2e"),
            output_fields=["asset_id", "source_robots"],
            limit=10,
        )
        assert len(rows) == 1
        assert rows[0]["source_robots"] == ["libero", "robot-b"]
        manifest = pipeline.export("acceptance")
        exported = json.loads(manifest.read_text(encoding="utf-8"))
        assert exported["assets"][0]["curated_episode"] is True
        assert len(exported["stage_sha256"][asset.asset_id]) == 3
        print("lake: dedup, isolated index, lineage, curated MCP return and search passed")
        if args.sam3_endpoint:
            from memory_data_pipeline.clients import Sam3Client

            pipeline.sam3 = Sam3Client(args.sam3_endpoint)
            annotated = pipeline.annotate(asset.asset_id, text_prompt="object")
            assert annotated.annotation_status == "pre-annotated"
            print("SAM3 real HTTP pre-annotation passed")
        else:
            print("SAM3 real component: NOT RUN (no endpoint configured)")
    except (AssertionError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
        if runtime is not None:
            runtime.print_logs()
        print(f"data-pipeline E2E failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if sink is not None:
            sink.close()
        if runtime is not None and runtime.base.is_dir():
            subprocess.run(
                [str(runtime.base / "stop.sh")],
                cwd=runtime.base,
                env=runtime.env,
                capture_output=True,
                timeout=60,
            )
        shutil.rmtree(work, ignore_errors=True)
    print("T25 real data-pipeline E2E: all configured assertions passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
