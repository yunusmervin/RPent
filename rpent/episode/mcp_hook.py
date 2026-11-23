# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Record run episodes through the standalone memory kernel's MCP gateway."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from packaging.version import Version

from rpent.utils.logging import get_logger

UTC = timezone.utc
MINIMUM_MEMORY_KERNEL_VERSION = "0.1.0"
logger = get_logger("episode")


def _payload(result: Any) -> dict[str, Any]:
    if result.structuredContent is not None:
        return dict(result.structuredContent)
    if result.content:
        text = result.content[0].text
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return {"detail": text}
        if isinstance(payload, dict):
            return payload
    return {"error": "invalid_mcp_response"}


async def _record_episode(
    arguments: dict[str, Any], *, url: str, token: str, timeout_s: float
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    timeout = httpx.Timeout(timeout_s)
    async with httpx.AsyncClient(
        headers=headers, timeout=timeout, trust_env=False
    ) as http_client:
        async with streamable_http_client(url, http_client=http_client) as (
            read,
            write,
            _,
        ):
            async with ClientSession(read, write) as session:
                initialized = await session.initialize()
                server_info = initialized.serverInfo
                if Version(server_info.version) < Version(
                    MINIMUM_MEMORY_KERNEL_VERSION
                ):
                    raise RuntimeError(
                        f"memory kernel {server_info.version} is older than required "
                        f"{MINIMUM_MEMORY_KERNEL_VERSION}"
                    )
                result = await session.call_tool("record_episode", arguments)
                payload = _payload(result)
                if result.isError:
                    return {"error": "mcp_tool_error", "detail": payload}
                return payload


def _write_outbox(
    store: Any, arguments: dict[str, Any], robot: str, memory_version: str
) -> Path:
    root = Path(store.root).resolve()
    outbox = root / "_internal" / "outbox"
    outbox.mkdir(parents=True, exist_ok=True)
    path = outbox / f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex}.json"
    payload = {
        "schema_version": 1,
        "robot": robot,
        "memory_version": memory_version,
        "tool": "record_episode",
        "arguments": arguments,
        "queued_at": datetime.now(UTC).isoformat(),
    }
    fd, temporary_name = tempfile.mkstemp(dir=outbox, prefix=".episode-", suffix=".tmp")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, default=str)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def record_episode_via_mcp(
    store: Any,
    *,
    run_state_dir: str | Path,
    cell_tag: str,
    robot: str,
    task_desc: Mapping[str, Any],
    finish_result: Mapping[str, Any] | None,
    stats: Mapping[str, Any] | None,
    elapsed_s: float,
    memory_version: str | None = None,
    environment_success: bool | None = None,
    created_at: datetime | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Finish normally after remote recording, queueing only connection failures."""
    arguments: dict[str, Any] = {
        "run_state_dir": str(Path(run_state_dir).resolve()),
        "cell_tag": cell_tag,
        "task_desc": dict(task_desc),
        "finish_result": dict(finish_result) if finish_result is not None else None,
        "stats": dict(stats) if stats is not None else None,
        "elapsed_s": elapsed_s,
        "environment_success": environment_success,
        "created_at": created_at.isoformat() if created_at is not None else None,
    }
    url = os.environ.get("MEMORY_MCP_URL", "").strip()
    token = os.environ.get("MEMORY_MCP_TOKEN", "")
    try:
        if not url:
            raise ConnectionError("MEMORY_MCP_URL is not configured")
        result = asyncio.run(
            _record_episode(arguments, url=url, token=token, timeout_s=timeout_s)
        )
    except Exception as exc:
        try:
            path = _write_outbox(
                store, arguments, robot, memory_version or "unversioned"
            )
        except Exception as outbox_exc:
            logger.error(
                "episode MCP unavailable and outbox write failed; run result is "
                "unchanged: %s: %s; outbox: %s: %s",
                type(exc).__name__,
                exc,
                type(outbox_exc).__name__,
                outbox_exc,
            )
            return {"error": "outbox_write_failed"}
        logger.warning(
            "episode MCP unavailable; queued %s and left the run result unchanged: "
            "%s: %s",
            path,
            type(exc).__name__,
            exc,
        )
        return {"error": "mcp_unavailable", "outbox_path": str(path)}
    if result.get("error"):
        logger.warning("memory kernel rejected episode recording: %s", result)
    else:
        logger.info("episode recorded through MCP: %s", result.get("episode_uri"))
    return result
