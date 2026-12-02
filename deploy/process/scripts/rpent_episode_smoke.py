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

"""Exercise the edge RPent episode path over real MCP and local embedding."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

UTC = timezone.utc


def _payload(result: Any) -> dict[str, Any]:
    if result.structuredContent is not None:
        return dict(result.structuredContent)
    if result.content:
        return json.loads(result.content[0].text)
    raise RuntimeError("MCP tool returned no content")


async def _call(
    session: ClientSession, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    result = await session.call_tool(name, arguments)
    payload = _payload(result)
    if result.isError:
        raise RuntimeError(f"{name} failed: {payload}")
    return payload


def _write_run(run: Path, task_language: str) -> None:
    from PIL import Image

    frame = run / "agentview.png" / "00.png"
    frame.parent.mkdir(parents=True)
    Image.new("RGB", (16, 16), color=(32, 96, 160)).save(frame)
    (run / "states.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "step_idx": 0,
                        "artifacts": ["agentview.png"],
                        "terminated": True,
                        "truncated": False,
                        "extras": {"task_language": task_language},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


async def _find_and_read(session: ClientSession, state: dict[str, Any]) -> None:
    found = await _call(
        session,
        "search_episodes",
        {"query_text": state["task_language"], "top_k": 100},
    )
    episodes = found.get("episodes") or []
    assert any(item["episode_id"] == state["episode_id"] for item in episodes), found
    print(f"search_episodes: hit {state['episode_id']}")
    read = await _call(
        session,
        "memory_read_text_file",
        {"path": "global/deployment.md"},
    )
    assert "deployment" in read.get("content", "").lower(), read
    print(f"memory_read_text_file: {read['path']}")


async def run_smoke(
    url: str,
    token: str,
    reader_token: str,
    state_path: Path,
    *,
    query_only: bool,
) -> None:
    if query_only:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        token = reader_token
    else:
        state = {}
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(
        headers=headers, trust_env=False, timeout=httpx.Timeout(300)
    ) as http_client:
        async with streamable_http_client(url, http_client=http_client) as (
            read,
            write,
            _,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                status = await _call(session, "get_freeze_status", {})
                assert status["profile"] == "edge", status
                assert status["embedding_configured"], status
                if query_only:
                    await _find_and_read(session, state)
                    print("restart persistence: episode and canonical read succeeded")
                    return

                cell_tag = f"edge_smoke_{uuid.uuid4().hex}"
                created_at = datetime.now(UTC).replace(microsecond=0)
                task_language = f"offline robot inspection {cell_tag}"
                episode_id = f"{cell_tag}_{created_at.strftime('%Y%m%dT%H%M%S')}"
                with tempfile.TemporaryDirectory(
                    prefix="edge-episode-", dir=state_path.parent
                ) as name:
                    run = Path(name)
                    _write_run(run, task_language)
                    recorded = await _call(
                        session,
                        "record_episode",
                        {
                            "run_state_dir": str(run),
                            "cell_tag": cell_tag,
                            "task_desc": {
                                "suite": "edge_smoke",
                                "regime": "task",
                                "task_id": 0,
                                "seed": 0,
                                "memory_ids": ["global_deployment"],
                            },
                            "finish_result": {"status": "success"},
                            "stats": {"tool_calls": 1, "output_tokens": 0},
                            "elapsed_s": 0.1,
                            "environment_success": True,
                            "created_at": created_at.isoformat(),
                        },
                    )
                assert recorded.get("episode_uri"), recorded
                assert recorded["episode_id"] == episode_id, recorded
                assert recorded["embedding_pending"] is False, recorded
                assert Path(recorded["outbox_path"]).is_file(), recorded
                print(f"record_episode: {recorded['episode_uri']}")
                state = {
                    "episode_id": episode_id,
                    "task_language": task_language,
                }
                state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

                rebuilt = await _call(session, "rebuild_index", {})
                assert rebuilt["episodes_rebuilt"] >= 1, rebuilt
                print(f"rebuild_index: episodes={rebuilt['episodes_rebuilt']}")
                await _find_and_read(session, state)

    async with httpx.AsyncClient(
        headers={"Authorization": f"Bearer {reader_token}"},
        trust_env=False,
        timeout=httpx.Timeout(30),
    ) as http_client:
        async with streamable_http_client(url, http_client=http_client) as (
            read,
            write,
            _,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                denied = await _call(session, "record_episode", {})
                assert denied == {"error": "admin_token_required"}, denied
                print("reader record_episode: admin_token_required")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765/mcp")
    parser.add_argument("--token", required=True, help="Admin bearer token")
    parser.add_argument("--reader-token", required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--query-only", action="store_true")
    args = parser.parse_args()
    try:
        args.state.parent.mkdir(parents=True, exist_ok=True)
        asyncio.run(
            run_smoke(
                args.url,
                args.token,
                args.reader_token,
                args.state,
                query_only=args.query_only,
            )
        )
    except (AssertionError, KeyError, RuntimeError) as exc:
        print(f"RPent edge smoke failed: {type(exc).__name__}: {exc}")
        return 1
    print("RPent edge smoke: all assertions passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
