# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Verify remote DSH and local RPent against real Memory services and embedding."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import uuid
import zlib
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

ROOT = Path(__file__).resolve().parents[2]
PROCESS = ROOT / "deploy" / "process"
RPENT = ROOT / "embodiment" / "rpent"
if str(RPENT) not in sys.path:
    sys.path.insert(0, str(RPENT))
UTC = timezone.utc
READER_TOKEN = "dual-path-reader"
ADMIN_TOKEN = "dual-path-admin"


def _run(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float = 400,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if completed.returncode:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {' '.join(command)}\n"
            f"{completed.stdout}{completed.stderr}"
        )
    return completed


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _payload(result: Any) -> dict[str, Any]:
    if result.structuredContent is not None:
        return dict(result.structuredContent)
    if result.content:
        try:
            payload = json.loads(result.content[0].text)
        except json.JSONDecodeError:
            return {"detail": result.content[0].text}
        if isinstance(payload, dict):
            return payload
    return {}


@asynccontextmanager
async def _session(url: str, token: str) -> AsyncIterator[ClientSession]:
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
                yield session


async def _call(
    session: ClientSession, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    result = await session.call_tool(name, arguments)
    payload = _payload(result)
    if result.isError:
        raise RuntimeError(f"{name} failed: {payload}")
    return payload


class Runtime:
    def __init__(
        self,
        work: Path,
        *,
        profile: str,
        robot: str,
        version: str,
        service_python: Path,
        model_dir: Path,
    ) -> None:
        self.base = work / profile
        self.base.mkdir(parents=True)
        self.profile = profile
        self.robot = robot
        self.version = version
        self.service_python = service_python
        self.model_dir = model_dir
        self.port = _free_port()
        self.agfs_port = _free_port()
        self.embedding_port = _free_port()
        self.env = os.environ.copy()
        for key in (
            "PYTHONPATH",
            "MEMORY_MCP_URL",
            "MEMORY_MCP_TOKEN",
            "MEMORY_MCP_TOKENS",
            "MEMORY_VENV",
            "THIRD_PARTY_DIR",
        ):
            self.env.pop(key, None)
        self.env.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            MEMORY_VENV=str(service_python.parent.parent),
            THIRD_PARTY_DIR=str(ROOT / "third_party"),
            MEMORY_ROBOT=robot,
            MEMORY_VERSION=version,
            MEMORY_PROFILE=profile,
            MEMORY_MCP_READ_ONLY="0",
            AGFS_HOST="127.0.0.1",
            AGFS_PORT=str(self.agfs_port),
        )
        for script in PROCESS.glob("*.sh"):
            shutil.copy2(script, self.base / script.name)
        (self.base / "scripts").mkdir()
        for script in (PROCESS / "scripts").glob("*.py"):
            shutil.copy2(script, self.base / "scripts" / script.name)
        shutil.copy2(
            PROCESS / "agfs-config.template.yaml",
            self.base / "agfs-config.template.yaml",
        )
        (self.base / "memory.env").write_text(
            f"MEMORY_ROBOT={robot}\n"
            f"MEMORY_VERSION={version}\n"
            f"MEMORY_PROFILE={profile}\n"
            "MEMORY_MCP_HOST=127.0.0.1\n"
            f"MEMORY_MCP_PORT={self.port}\n"
            f"AGFS_HOST=127.0.0.1\nAGFS_PORT={self.agfs_port}\n"
            f"EMBEDDING_HOST=127.0.0.1\nEMBEDDING_PORT={self.embedding_port}\n"
            f"MEMORY_READER_TOKEN={READER_TOKEN}\n"
            f"MEMORY_ADMIN_TOKEN={ADMIN_TOKEN}\n"
            "MEMORY_MCP_READ_ONLY=0\n"
            f"QWEN_MODEL_DIR={model_dir}\n"
            f"MEMORY_VENV={service_python.parent.parent}\n"
            f"THIRD_PARTY_DIR={ROOT / 'third_party'}\n",
            encoding="utf-8",
        )

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    def initialize(self) -> None:
        _run(
            [
                str(self.service_python),
                str(self.base / "scripts" / "init_runtime.py"),
                str(self.base),
            ],
            cwd=self.base,
            env=self.env,
        )

    def start(self) -> None:
        completed = _run(
            [str(self.base / "start.sh")], cwd=self.base, env=self.env
        )
        print(completed.stdout, end="")
        embedding_log = (self.base / "logs" / "embedding.log").read_text(
            encoding="utf-8", errors="replace"
        )
        assert "mock=False" in embedding_log, embedding_log
        assert "Qwen3-VL-Embedding-2B@2026.10" in embedding_log

    def stop(self) -> None:
        _run([str(self.base / "stop.sh")], cwd=self.base, env=self.env, timeout=60)

    def restart(self, *, read_only: bool = False) -> None:
        self.stop()
        env_path = self.base / "memory.env"
        content = env_path.read_text(encoding="utf-8")
        content = content.replace(
            "MEMORY_MCP_READ_ONLY=0", f"MEMORY_MCP_READ_ONLY={int(read_only)}"
        )
        env_path.write_text(content, encoding="utf-8")
        self.start()

    def backup(self) -> Path:
        completed = _run(
            [str(self.base / "backup.sh")], cwd=self.base, env=self.env, timeout=120
        )
        archive = Path(completed.stdout.strip().removeprefix("Backup: "))
        assert archive.is_file() and archive.stat().st_size > 0
        assert Path(f"{archive}.sha256").is_file()
        print(f"{self.profile} backup: {archive.name}")
        return archive

    def commit_corpus_index(self) -> None:
        corpus = self.base / "data" / "corpus" / self.robot
        _run(
            ["git", "-C", str(corpus), "add", "MEMORY.md"],
            cwd=self.base,
            env=self.env,
            timeout=60,
        )
        _run(
            [
                "git",
                "-C",
                str(corpus),
                "-c",
                "user.name=T21 E2E",
                "-c",
                "user.email=t21@example.invalid",
                "commit",
                "-qm",
                "Snapshot rebuilt memory index",
            ],
            cwd=self.base,
            env=self.env,
            timeout=60,
        )

    def print_logs(self) -> None:
        for path in sorted((self.base / "logs").glob("*.log")):
            print(
                f"--- {self.profile}/{path.name} ---\n"
                f"{path.read_text(encoding='utf-8', errors='replace')}",
                file=sys.stderr,
            )


def _check_service_python(service_python: Path, model_dir: Path, work: Path) -> None:
    if not service_python.is_file():
        raise RuntimeError(
            f"Memory service Python is missing: {service_python}; "
            "run deploy/process/install.sh first"
        )
    if not (model_dir / "model.safetensors").is_file():
        raise RuntimeError(f"real model weight is required: {model_dir}")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    completed = _run(
        [
            str(service_python),
            "-c",
            "import importlib.util, memory_kernel, pathlib, sys; "
            "package = pathlib.Path(memory_kernel.__file__).resolve(); "
            "assert package.is_relative_to(pathlib.Path(sys.prefix).resolve()); "
            "assert importlib.util.find_spec('rpent') is None; "
            "print(f'installed kernel: {package}')",
        ],
        cwd=work,
        env=env,
        timeout=60,
    )
    print(completed.stdout, end="")


def _session_record(runtime: Runtime, session_id: str) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "turn": 0,
        "robot": runtime.robot,
        "memory_version": runtime.version,
        "embedding_model": "Qwen3-VL-Embedding-2B@2026.10",
        "created_at": datetime.now(UTC).isoformat(),
        "summary": f"remote deployment checklist {session_id}",
        "payload": {
            "kind": "conversation",
            "messages": [{"role": "assistant", "content": "preserve nested JSON"}],
            "nested": {"preserved": True},
        },
        "memory_ids": ["global_deployment"],
    }


async def _find_dsh_session(runtime: Runtime, session_id: str) -> None:
    async with _session(runtime.url, READER_TOKEN) as session:
        found = await _call(
            session,
            "search_dsh_sessions",
            {
                "query_text": "remote deployment checklist",
                "session_id": session_id,
                "top_k": 1,
            },
        )
        sessions = found.get("sessions") or []
        assert len(sessions) == 1, found
        read = await _call(
            session, "read_dsh_session", {"session_id": session_id, "turn": 0}
        )
        assert read["session"]["payload"]["nested"] == {"preserved": True}, read


async def _remote_dsh(runtime: Runtime) -> None:
    session_id = f"dsh_{uuid.uuid4().hex}"
    record = _session_record(runtime, session_id)
    async with _session(runtime.url, ADMIN_TOKEN) as session:
        recorded = await _call(session, "record_dsh_session", {"session": record})
        assert recorded["session_uri"].endswith(f"/{session_id}/0.json"), recorded
        rebuilt = await _call(session, "rebuild_index", {})
        assert rebuilt["dsh_sessions_rebuilt"] == 1, rebuilt
        print(f"DSH record and rebuild: {recorded['session_uri']}")
    await _find_dsh_session(runtime, session_id)
    async with _session(runtime.url, READER_TOKEN) as session:
        denied = await _call(session, "record_dsh_session", {"session": record})
        assert denied == {"error": "admin_token_required"}, denied
    runtime.stop()
    runtime.backup()
    runtime.restart(read_only=True)
    await _find_dsh_session(runtime, session_id)
    async with _session(runtime.url, ADMIN_TOKEN) as session:
        denied = await _call(session, "record_dsh_session", {"session": record})
        assert denied == {"error": "read_only_mode"}, denied
    print("DSH path: search/readback, restart, backup and write guards passed")


def _write_png(path: Path) -> None:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    rows = b"".join(b"\x00" + bytes((32, 96, 160)) * 16 for _ in range(16))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 16, 16, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def _record_rpent_episode(runtime: Runtime) -> dict[str, Any]:
    from rpent.episode.mcp_hook import record_episode_via_mcp
    from rpent.memory.manager import FileSystemBackend

    run = runtime.base / "run"
    frame = run / "agentview.png" / "00.png"
    frame.parent.mkdir(parents=True, exist_ok=True)
    _write_png(frame)
    cell_tag = f"rpent_{uuid.uuid4().hex}"
    created_at = datetime.now(UTC).replace(microsecond=0)
    task_language = f"local robot frame inspection {cell_tag}"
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
    previous_url = os.environ.get("MEMORY_MCP_URL")
    previous_token = os.environ.get("MEMORY_MCP_TOKEN")
    os.environ["MEMORY_MCP_URL"] = runtime.url
    os.environ["MEMORY_MCP_TOKEN"] = ADMIN_TOKEN
    try:
        result = record_episode_via_mcp(
            FileSystemBackend(runtime.base / "client-memory" / runtime.robot),
            run_state_dir=run,
            cell_tag=cell_tag,
            robot=runtime.robot,
            task_desc={
                "suite": "dual_path",
                "regime": "task",
                "task_id": 0,
                "seed": 0,
                "memory_ids": ["global_deployment"],
            },
            finish_result={"status": "success"},
            stats={"tool_calls": 1, "output_tokens": 0},
            elapsed_s=0.1,
            memory_version=runtime.version,
            environment_success=True,
            created_at=created_at,
            timeout_s=300,
        )
    finally:
        if previous_url is None:
            os.environ.pop("MEMORY_MCP_URL", None)
        else:
            os.environ["MEMORY_MCP_URL"] = previous_url
        if previous_token is None:
            os.environ.pop("MEMORY_MCP_TOKEN", None)
        else:
            os.environ["MEMORY_MCP_TOKEN"] = previous_token
    return {
        "result": result,
        "episode_id": f"{cell_tag}_{created_at.strftime('%Y%m%dT%H%M%S')}",
        "task_language": task_language,
        "run": run,
    }


async def _find_episode(runtime: Runtime, episode: dict[str, Any]) -> None:
    async with _session(runtime.url, READER_TOKEN) as session:
        found = await _call(
            session,
            "search_episodes",
            {"query_text": episode["task_language"], "top_k": 100},
        )
        episodes = found.get("episodes") or []
        assert any(item["episode_id"] == episode["episode_id"] for item in episodes), found
        read = await _call(
            session, "memory_read_text_file", {"path": "global/deployment.md"}
        )
        assert "deployment" in read.get("content", "").lower(), read


def _local_rpent(runtime: Runtime) -> None:
    episode = _record_rpent_episode(runtime)
    result = episode["result"]
    assert result["episode_id"] == episode["episode_id"], result
    assert result["embedding_pending"] is False, result
    assert Path(result["outbox_path"]).is_file(), result
    asyncio.run(_find_episode(runtime, episode))
    print(f"RPent record and search: {result['episode_uri']}")
    runtime.stop()
    runtime.backup()
    runtime.restart()
    asyncio.run(_find_episode(runtime, episode))
    async def rebuild() -> None:
        async with _session(runtime.url, ADMIN_TOKEN) as session:
            rebuilt = await _call(session, "rebuild_index", {})
            assert rebuilt["episodes_rebuilt"] == 1, rebuilt
    asyncio.run(rebuild())
    asyncio.run(_find_episode(runtime, episode))
    runtime.commit_corpus_index()
    async def freeze() -> None:
        async with _session(runtime.url, ADMIN_TOKEN) as session:
            frozen = await _call(session, "freeze_version", {})
            assert frozen["status"]["frozen"], frozen
            assert not frozen["status"]["errors"], frozen
    asyncio.run(freeze())
    rejected = _record_rpent_episode(runtime)["result"]
    assert "frozen" in json.dumps(rejected), rejected
    print("RPent path: restart, backup, rebuild and frozen write guard passed")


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
    parser.add_argument("--only", choices=("both", "dsh", "rpent"), default="both")
    args = parser.parse_args()
    runtimes: list[Runtime] = []
    work = Path(tempfile.mkdtemp(prefix="memory-dual-path-"))
    try:
        service_python = args.service_python.absolute()
        model_dir = args.model_dir.resolve()
        _check_service_python(service_python, model_dir, work)
        remote = Runtime(
            work,
            profile="full",
            robot="dsh",
            version="remote-e2e",
            service_python=service_python,
            model_dir=model_dir,
        )
        local = Runtime(
            work,
            profile="edge",
            robot="libero",
            version="local-e2e",
            service_python=service_python,
            model_dir=model_dir,
        )
        runtimes = [remote, local]
        if args.only in {"both", "dsh"}:
            remote.initialize()
            remote.start()
            asyncio.run(_remote_dsh(remote))
            remote.stop()
        if args.only in {"both", "rpent"}:
            local.initialize()
            local.start()
            _local_rpent(local)
            local.stop()
    except (AssertionError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
        for runtime in runtimes:
            runtime.print_logs()
        print(f"T21 dual-path E2E failed: {type(exc).__name__}: {exc}", file=sys.stderr)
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
    print(f"T21 real E2E ({args.only}): all assertions passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
