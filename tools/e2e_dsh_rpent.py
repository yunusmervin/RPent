# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Exercise RPent, the Memory MCP gateway, and a simulated DSH over real HTTP."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

ROOT = Path(__file__).resolve().parents[1]
RPENT = ROOT / "embodiment" / "rpent"
COMPOSE = ROOT / "deploy" / "compose" / "docker-compose.yml"
if str(RPENT) not in sys.path:
    sys.path.insert(0, str(RPENT))
UTC = timezone.utc
VERSION = "e2e"
READER_TOKEN = "e2e-reader-secret"
ADMIN_TOKEN = "e2e-admin-secret"
CREATED_AT = datetime(2026, 11, 23, tzinfo=UTC)
EPISODE_ID = "mock_cell_20261123T000000"
SERVICES = {"memory-mcp-server", "milvus", "agfs", "embedding-server"}


def _run(command: list[str], *, env: dict[str, str], timeout: float = 300) -> None:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if completed.returncode:
        display = " ".join(command)
        if len(display) > 240:
            display = display[:240] + " ..."
        raise RuntimeError(
            f"command failed ({completed.returncode}): {display}\n"
            f"{completed.stdout}{completed.stderr}"
        )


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
    async with httpx.AsyncClient(headers=headers, trust_env=False) as http_client:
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


def _bootstrap_corpus(compose: list[str], env: dict[str, str]) -> None:
    source = """
from pathlib import Path
import subprocess
root = Path('/data/corpus/libero')
for relative in ('task-family', 'global', '_internal/agfs/frames', '_internal/agfs/episodes'):
    (root / relative).mkdir(parents=True, exist_ok=True)
(root / 'task-family/task-family_liberomock_task_t0.md').write_text('''---
scope: task-family
suite: libero_mock
regime: task
task_id: 0
task_language: complete the mock task
confidence: verified
evidence:
  cells: [fixture-a, fixture-b, fixture-c]
---
Read the mock task state and report its outcome concisely.
''', encoding='utf-8')
subprocess.run(['git', 'init', '-q', str(root)], check=True)
subprocess.run(['git', '-C', str(root), 'add', 'task-family', 'global'], check=True)
subprocess.run(['git', '-C', str(root), '-c', 'user.name=T14 E2E', '-c', 'user.email=t14@example.invalid', 'commit', '-qm', 'E2E corpus'], check=True)
"""
    _run(
        [
            *compose,
            "run",
            "--rm",
            "--no-deps",
            "--entrypoint",
            "python",
            "memory-mcp-server",
            "-c",
            source,
        ],
        env=env,
    )


def _wait_for_health(compose: list[str], env: dict[str, str], timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        completed = subprocess.run(
            [*compose, "ps", "--format", "json"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        if completed.returncode == 0:
            try:
                decoded = json.loads(completed.stdout)
                rows = decoded if isinstance(decoded, list) else [decoded]
            except json.JSONDecodeError:
                rows = [
                    json.loads(line) for line in completed.stdout.splitlines() if line
                ]
            healthy = {
                row.get("Service")
                for row in rows
                if str(row.get("Health", "")).lower() == "healthy"
            }
            if SERVICES <= healthy:
                print("compose health: all four services healthy")
                return
        time.sleep(1)
    logs = subprocess.run(
        [*compose, "logs", "--no-color"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    raise TimeoutError(
        f"compose services did not become healthy\n{logs.stdout}{logs.stderr}"
    )


def _mock_rpent_run(
    run: Path, memory_root: Path, url: str, env: dict[str, str]
) -> dict:
    from rpent.episode.mcp_hook import record_episode_via_mcp
    from rpent.memory import MemoryManager

    frame = run / "agentview.png" / "00.png"
    frame.parent.mkdir(parents=True, exist_ok=True)
    frame.write_bytes(b"e2e-first-and-success-frame")
    (run / "states.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "step_idx": 0,
                        "artifacts": ["agentview.png"],
                        "terminated": True,
                        "truncated": False,
                        "extras": {"task_language": "complete the mock task"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    child_env = os.environ.copy()
    child_env.update(env)
    os.environ["MEMORY_MCP_URL"] = url
    os.environ["MEMORY_MCP_TOKEN"] = ADMIN_TOKEN
    try:
        return record_episode_via_mcp(
            MemoryManager(memory_root),
            run_state_dir=run,
            cell_tag="mock_cell",
            robot="libero",
            task_desc={
                "suite": "libero_mock",
                "regime": "task",
                "task_id": 0,
                "seed": 0,
                "memory_ids": ["task-family_liberomock_task_t0"],
            },
            finish_result={"status": "success"},
            stats={"tool_calls": 1, "output_tokens": 0},
            elapsed_s=0.1,
            memory_version=VERSION,
            environment_success=True,
            created_at=CREATED_AT,
            timeout_s=10,
        )
    finally:
        if "MEMORY_MCP_URL" in child_env:
            os.environ["MEMORY_MCP_URL"] = child_env["MEMORY_MCP_URL"]
        else:
            os.environ.pop("MEMORY_MCP_URL", None)
        if "MEMORY_MCP_TOKEN" in child_env:
            os.environ["MEMORY_MCP_TOKEN"] = child_env["MEMORY_MCP_TOKEN"]
        else:
            os.environ.pop("MEMORY_MCP_TOKEN", None)


async def _dsh_positive_and_freeze(url: str) -> None:
    async with _session(url, READER_TOKEN) as session:
        found = await _call(
            session, "search_episodes", {"query_text": "mock task", "top_k": 5}
        )
        episodes = found.get("episodes") or []
        assert any(item["episode_id"] == EPISODE_ID for item in episodes), found
        episode = next(item for item in episodes if item["episode_id"] == EPISODE_ID)
        print(f"positive: search_episodes hit {EPISODE_ID}")

        read = await _call(
            session,
            "memory_read_text_file",
            {"path": "task-family/task-family_liberomock_task_t0.md"},
        )
        assert "mock task state" in read.get("content", ""), read
        assert episode["memory_ids"] == ["task-family_liberomock_task_t0"]
        print(f"positive: memory_read_text_file read {read['path']}")

        preferences = await _call(
            session, "recall_preferences", {"topic": "mock task", "top_k": 5}
        )
        assert isinstance(preferences.get("results"), list), preferences
        print(
            f"positive: recall_preferences returned {len(preferences['results'])} result(s)"
        )

    async with _session(url, ADMIN_TOKEN) as session:
        frozen = await _call(session, "freeze_version", {})
        assert frozen["status"]["frozen"], frozen
        assert frozen["status"]["manifest"]["kernel_version"]
        assert not frozen["status"]["errors"], frozen
        print(
            f"freeze: kernel_version={frozen['status']['manifest']['kernel_version']}"
        )


def _assert_rejected(result: dict[str, Any], expected: str) -> None:
    encoded = json.dumps(result, sort_keys=True)
    assert expected in encoded, result
    assert "outbox_path" not in result, result
    print(f"negative: {expected} rejected the write")


def _exercise(
    url: str, run: Path, memory_root: Path, env: dict[str, str], restart_read_only: Any
) -> None:
    recorded = _mock_rpent_run(run, memory_root, url, env)
    assert recorded.get("episode_uri"), recorded
    assert "outbox_path" not in recorded, recorded
    print(f"positive: RPent MCP hook recorded {recorded['episode_uri']}")
    asyncio.run(_dsh_positive_and_freeze(url))
    _assert_rejected(_mock_rpent_run(run, memory_root, url, env), "frozen")
    restart_read_only()
    _assert_rejected(_mock_rpent_run(run, memory_root, url, env), "read_only_mode")


def _prepare_local_corpus(root: Path) -> None:
    for relative in (
        "task-family",
        "global",
        "_internal/agfs/frames",
        "_internal/agfs/episodes",
    ):
        (root / relative).mkdir(parents=True, exist_ok=True)
    (root / "task-family/task-family_liberomock_task_t0.md").write_text(
        "---\n"
        "scope: task-family\n"
        "suite: libero_mock\n"
        "regime: task\n"
        "task_id: 0\n"
        "task_language: complete the mock task\n"
        "confidence: verified\n"
        "evidence:\n"
        "  cells: [fixture-a, fixture-b, fixture-c]\n"
        "---\n"
        "Read the mock task state and report its outcome concisely.\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "task-family", "global"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=T14 E2E",
            "-c",
            "user.email=t14@example.invalid",
            "commit",
            "-qm",
            "E2E corpus",
        ],
        check=True,
    )


class _LocalAgfsHandler(BaseHTTPRequestHandler):
    root: Path

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/api/v1/health":
            body = b'{"status":"ok"}'
        elif parsed.path == "/api/v1/files":
            requested = urllib.parse.parse_qs(parsed.query).get("path", [""])[0]
            relative = requested.removeprefix("/frames/")
            if requested == f"/frames/{relative}":
                path = (
                    self.root / "_internal" / "agfs" / "frames" / relative
                ).resolve()
                if not path.is_relative_to(self.root):
                    self.send_response(403)
                    self.end_headers()
                    return
                try:
                    body = path.read_bytes()
                except OSError:
                    self.send_response(404)
                    self.end_headers()
                    return
            else:
                self.send_response(404)
                self.end_headers()
                return
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _wait_tcp(port: int, process: subprocess.Popen, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"local service exited with {process.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f"local service on port {port} did not become ready")


async def _wait_local_mcp(url: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            async with _session(url, ADMIN_TOKEN):
                return
        except Exception:
            await asyncio.sleep(0.2)
    raise TimeoutError("local MCP service did not become ready")


def _local_e2e(timeout_s: float) -> int:
    with tempfile.TemporaryDirectory(prefix="e2e-dsh-rpent-local-") as name:
        work = Path(name)
        run = work / "run"
        run.mkdir()
        corpus = work / "corpus"
        root = corpus / "libero"
        _prepare_local_corpus(root)
        env = os.environ.copy()
        env.update(
            PYTHONPATH=os.pathsep.join((str(ROOT / "memory-kernel"), str(RPENT))),
            MEMORY_MCP_TOKENS=f"reader:{READER_TOKEN},admin:{ADMIN_TOKEN}",
            MEMORY_MCP_READ_ONLY="0",
        )
        agfs_port, embedding_port, milvus_port, mcp_port = (
            _free_port() for _ in range(4)
        )
        handler = type("LocalAgfsHandler", (_LocalAgfsHandler,), {"root": root})
        agfs = ThreadingHTTPServer(("127.0.0.1", agfs_port), handler)
        threading.Thread(target=agfs.serve_forever, daemon=True).start()
        processes: list[subprocess.Popen] = []
        logs = []
        try:

            def spawn(name: str, arguments: list[str]) -> subprocess.Popen:
                log = (work / f"{name}.log").open("w")
                logs.append(log)
                process = subprocess.Popen(
                    arguments, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
                )
                processes.append(process)
                return process

            milvus = spawn(
                "milvus",
                [
                    sys.executable,
                    "-m",
                    "memory_kernel.milvus_lite_service",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(milvus_port),
                    "--database",
                    str(work / "milvus" / "episodes.db"),
                ],
            )
            _wait_tcp(milvus_port, milvus, timeout_s)
            embedding = spawn(
                "embedding",
                [
                    sys.executable,
                    "-m",
                    "memory_kernel.embedding.server",
                    "--mock",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(embedding_port),
                    "--agfs-endpoint",
                    f"http://127.0.0.1:{agfs_port}",
                ],
            )
            _wait_tcp(embedding_port, embedding, timeout_s)
            mcp_arguments = [
                sys.executable,
                "-m",
                "memory_kernel.mcp_server",
                "--host",
                "127.0.0.1",
                "--port",
                str(mcp_port),
                "--memory-dir",
                str(corpus),
                "--robot",
                "libero",
                "--memory-version",
                VERSION,
                "--milvus-uri",
                str(work / "milvus" / "episodes.db"),
                "--embedding-endpoint",
                f"http://127.0.0.1:{embedding_port}",
                "--agfs-endpoint",
                f"http://127.0.0.1:{agfs_port}",
            ]
            mcp = spawn("mcp", mcp_arguments)
            url = f"http://127.0.0.1:{mcp_port}/mcp"
            _wait_tcp(mcp_port, mcp, timeout_s)
            asyncio.run(_wait_local_mcp(url, timeout_s))

            def restart_read_only() -> None:
                nonlocal mcp
                mcp.terminate()
                mcp.wait(timeout=15)
                processes.remove(mcp)
                env["MEMORY_MCP_READ_ONLY"] = "1"
                mcp = spawn("mcp-readonly", mcp_arguments)
                _wait_tcp(mcp_port, mcp, timeout_s)
                asyncio.run(_wait_local_mcp(url, timeout_s))

            _exercise(url, run, work / "memory" / "libero", env, restart_read_only)
        except Exception:
            for log in logs:
                log.flush()
            for path in sorted(work.glob("*.log")):
                print(
                    f"--- {path.name} ---\n{path.read_text(errors='replace')}",
                    file=sys.stderr,
                )
            raise
        finally:
            for process in reversed(processes):
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            agfs.shutdown()
            agfs.server_close()
            for log in logs:
                log.close()
    print("T14 local E2E: all assertions passed")
    return 0


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-stack", action="store_true")
    parser.add_argument("--startup-timeout-s", type=float, default=300)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use local processes for development; the default acceptance path uses compose.",
    )
    args = parser.parse_args()
    if args.local:
        return _local_e2e(args.startup_timeout_s)
    if shutil.which("docker") is None:
        print(
            "E2E blocked: docker with the compose plugin is required", file=sys.stderr
        )
        return 1
    port = _free_port()
    url = f"http://127.0.0.1:{port}/mcp"
    (ROOT / "logs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="e2e-dsh-rpent-", dir=ROOT / "logs"
    ) as name:
        work = Path(name)
        run = work / "run"
        run.mkdir()
        override = work / "compose.override.yml"
        override.write_text(
            f"services:\n  memory-mcp-server:\n    volumes:\n      - {work}:{work}\n",
            encoding="utf-8",
        )
        project = f"rpent-memory-e2e-{os.getpid()}"
        compose = [
            "docker",
            "compose",
            "-p",
            project,
            "-f",
            str(COMPOSE),
            "-f",
            str(override),
        ]
        env = os.environ.copy()
        env.update(
            MEMORY_MCP_TOKENS=f"reader:{READER_TOKEN},admin:{ADMIN_TOKEN}",
            MEMORY_MCP_PORT=str(port),
            MEMORY_VERSION=VERSION,
            MEMORY_MCP_READ_ONLY="0",
            EMBEDDING_ARGS="--mock",
        )
        try:
            _bootstrap_corpus(compose, env)
            _run([*compose, "up", "--build", "-d"], env=env)
            _wait_for_health(compose, env, args.startup_timeout_s)

            def restart_read_only() -> None:
                env["MEMORY_MCP_READ_ONLY"] = "1"
                _run(
                    [*compose, "up", "-d", "--force-recreate", "memory-mcp-server"],
                    env=env,
                )
                _wait_for_health(compose, env, args.startup_timeout_s)

            _exercise(url, run, work / "memory" / "libero", env, restart_read_only)
        finally:
            if not args.keep_stack:
                env["MEMORY_MCP_READ_ONLY"] = "0"
                subprocess.run(
                    [*compose, "down", "-v", "--remove-orphans"],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
    print("T14 E2E: all assertions passed")
    return 0


def main() -> int:
    try:
        return _main()
    except (AssertionError, RuntimeError, TimeoutError) as exc:
        print(f"T14 E2E failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
