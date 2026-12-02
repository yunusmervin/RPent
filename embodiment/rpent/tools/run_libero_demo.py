# Copyright 2026 The RPent Authors.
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

"""Run the first LIBERO-PRO demo with separate planner and model environments.

The local JSON config defaults to resources/first-demo.json and contains only
runtime_python, pi05_checkpoint, sam3_checkpoint, and libero_pro_assets paths.
Relative paths are resolved against the repository root. Authentication remains
in the planner environment. SAM3 inference runs on CPU but initializes on CUDA,
so it must start before Pi0.5. CLI exit status does not establish task success.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONFIG_KEYS = {
    "runtime_python",
    "pi05_checkpoint",
    "sam3_checkpoint",
    "libero_pro_assets",
}


def _path(value: str) -> Path:
    path = Path(value).expanduser()
    # Preserve a venv Python symlink: resolving it would select the base interpreter.
    return path.absolute() if path.is_absolute() else (ROOT / path).absolute()


def _load_config(args: argparse.Namespace) -> dict[str, Path]:
    try:
        data = json.loads(args.config.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"cannot read demo config {args.config}: {exc}. "
            f"Create a local JSON object with paths: {', '.join(sorted(CONFIG_KEYS))}"
        ) from exc
    if not isinstance(data, dict) or set(data) - CONFIG_KEYS:
        raise ValueError("demo config must contain only the four documented path keys")
    if args.runtime_python:
        data["runtime_python"] = args.runtime_python
    for key in sorted(CONFIG_KEYS):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"demo config requires a non-empty {key} path")
    paths = {key: _path(data[key]) for key in CONFIG_KEYS}
    for key, path in paths.items():
        valid = (
            path.is_file()
            if key in {"runtime_python", "sam3_checkpoint"}
            else path.is_dir()
        )
        if not valid:
            raise ValueError(
                f"{key} does not point to an existing {'file' if key in {'runtime_python', 'sam3_checkpoint'} else 'directory'}: {path}"
            )
    if not os.access(paths["runtime_python"], os.X_OK):
        raise ValueError(f"runtime_python is not executable: {paths['runtime_python']}")
    for name in ("model.safetensors", "physical-intelligence/libero/norm_stats.json"):
        if not (paths["pi05_checkpoint"] / name).is_file():
            raise ValueError(
                f"Pi0.5 checkpoint is missing {name}: {paths['pi05_checkpoint']}"
            )
    return paths


def _prepare_libero_config(
    paths: dict[str, Path], output: Path, env: dict[str, str]
) -> None:
    """Keep LIBERO configuration in this run while reusing installed BDDL files."""
    probe = (
        "import importlib.util,json; from pathlib import Path; "
        "s=importlib.util.find_spec('liberopro'); "
        "assert s is not None, 'runtime_python is missing rpent-liberopro'; "
        "p=Path(s.origin).parent/'liberopro'; "
        "print(json.dumps({'benchmark_root':str(p),'bddl_files':str(p/'bddl_files'),"
        "'init_states':str(p/'init_files'),'datasets':str(p.parent/'datasets')}))"
    )
    metadata = subprocess.check_output(
        [str(paths["runtime_python"]), "-c", probe],
        env=env,
        cwd=ROOT,
        text=True,
        timeout=30,
    )
    config = json.loads(metadata)
    config["assets"] = str(paths["libero_pro_assets"])
    target = output / "libero-config"
    target.mkdir()
    # JSON is valid YAML, which LIBERO's existing reader accepts.
    (target / "config.yaml").write_text(json.dumps(config, indent=2) + "\n")


def _memory_hashes() -> tuple[dict[str, Any], dict[str, str]]:
    """Hash robot files without copying their contents or following symlinks."""
    root = ROOT / "memory/libero"
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            digest = hashlib.sha256(os.readlink(path).encode()).hexdigest()
        elif path.is_file():
            with path.open("rb") as stream:
                checksum = hashlib.sha256()
                while chunk := stream.read(1024 * 1024):
                    checksum.update(chunk)
                digest = checksum.hexdigest()
        else:
            continue
        files[path.relative_to(root).as_posix()] = digest
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"root": str(root), "files": len(files), "sha256": digest}, files


def _run(args: argparse.Namespace, paths: dict[str, Path], output: Path) -> int:
    from rpent.utils.daemon import ProcessDaemon, pick_free_port
    from rpent.utils.logging import get_logger
    from rpent.utils.rpc import make_rpc_client, wait_for_ready

    logger = get_logger("libero_demo")
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(ROOT / "embodiment" / "rpent"),
        RPENT_REPO_ROOT=str(ROOT / "embodiment" / "rpent"),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS=str(args.cpu_threads),
        MKL_NUM_THREADS=str(args.cpu_threads),
        TORCHINDUCTOR_COMPILE_THREADS="1",
        LIBERO_TYPE="pro",
        ROBOT_PLATFORM="LIBERO",
        LIBERO_CONFIG_PATH=str(output / "libero-config"),
        MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"),
        PYOPENGL_PLATFORM=os.environ.get("PYOPENGL_PLATFORM", "egl"),
        NUMBA_CACHE_DIR=str(output / "numba-cache"),
        MPLCONFIGDIR=str(output / "matplotlib"),
        TORCHINDUCTOR_CACHE_DIR=str(output / "torchinductor"),
        TRITON_CACHE_DIR=str(output / "triton"),
    )
    result: dict[str, Any] = {
        "status": "starting",
        "planner_python": sys.executable,
        "paths": {key: str(value) for key, value in paths.items()},
        "owned_processes": [],
        "benchmark_success_claim": False,
    }
    owned: list[tuple[ProcessDaemon, dict[str, Any]]] = []
    planner: subprocess.Popen | None = None
    memory_before = None
    code = 1
    started = time.monotonic()

    def terminate(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    previous_term = signal.signal(signal.SIGTERM, terminate)
    try:
        _prepare_libero_config(paths, output, env)
        servers = [
            (
                "sam3",
                [
                    str(ROOT / "tools/sam3_cpu_server.py"),
                    "--checkpoint",
                    str(paths["sam3_checkpoint"]),
                    "--cpu-threads",
                    str(args.cpu_threads),
                ],
            ),
            (
                "env",
                [
                    "-m",
                    "robots.libero.env_server",
                    "--suite",
                    "libero_object_swap",
                    "--task",
                    "2",
                    "--seed",
                    "0",
                    "--max-episode-steps",
                    "10000",
                ],
            ),
            (
                "vla",
                [
                    "-m",
                    "rpent.robots.components.pi05_vla_server",
                    "--embodiment",
                    "libero",
                    "--model-path",
                    str(paths["pi05_checkpoint"]),
                ],
            ),
        ]
        endpoints = {}
        for name, command in servers:
            port = pick_free_port()
            endpoint = f"http://127.0.0.1:{port}"
            log = output / f"{name}_server.log"
            daemon = ProcessDaemon(
                name,
                [
                    str(paths["runtime_python"]),
                    *command,
                    "--transport",
                    "http",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--parent-watch",
                ],
                env_overrides=env,
                log_path=str(log),
                cwd=str(ROOT),
            )
            # Use the selected environment's RLinf, not a neighboring checkout.
            daemon.subprocess_env.update(env)
            record = {
                "name": name,
                "endpoint": endpoint,
                "log": str(log),
                "ready": False,
            }
            owned.append((daemon, record))
            result["owned_processes"].append(record)
            logger.info("starting %s; log: %s", name, log)
            daemon.start()
            wait_for_ready(
                make_rpc_client(endpoint),
                daemon=daemon,
                timeout_s=args.startup_timeout_s,
            )
            record["ready"] = True
            endpoints[name] = endpoint
            logger.info("%s ready: %s", name, endpoint)

        command = [
            sys.executable,
            "-m",
            "rpent.cli.main",
            *shlex.split(
                "--robot libero --libero-type pro --suite libero_object_swap "
                "--task 2 --seed 0 --max-episode-steps 10000 "
                "--planner codex --model gpt-6-astra --reasoning-effort low "
                "--memory-profile hf --memory-backend filesystem "
                "--memory-version GPT_6_astra_low --am-backend pi05"
            ),
            "--planner-timeout-s",
            str(args.planner_timeout_s),
            "--max-turns",
            str(args.max_turns),
            "--output-dir",
            str(output),
            "--env-endpoint",
            endpoints["env"],
            "--am-endpoint",
            endpoints["vla"],
            "--sam3-endpoint",
            endpoints["sam3"],
        ]
        result["planner_command"] = command
        summary, memory_before = _memory_hashes()
        result["memory"] = {"before": summary}
        logger.info("starting Codex planner; log: %s", output / "planner.log")
        with (output / "planner.log").open("w") as log:
            planner = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
            )
            code = planner.wait()
        result["status"] = "cli_completed" if code == 0 else "cli_failed"
    except (KeyboardInterrupt, SystemExit) as exc:
        code = int(exc.code) if isinstance(exc, SystemExit) else 130
        result["status"] = "interrupted"
        logger.info("interrupted; stopping owned processes")
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        logger.exception("demo failed; inspect logs in %s", output)
    finally:
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            if planner is not None:
                if planner.poll() is None:
                    planner.terminate()
                    try:
                        planner.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        planner.kill()
                        planner.wait()
                result["planner_exit_code"] = planner.returncode
            for daemon, record in reversed(owned):
                try:
                    daemon.stop()
                except Exception as exc:
                    record["cleanup_error"] = f"{type(exc).__name__}: {exc}"
                    code = code or 1
                finally:
                    record["exit_code"] = daemon.poll()
            result["launcher_exit_code"] = code
            result["elapsed_s"] = round(time.monotonic() - started, 3)
            if memory_before is not None:
                try:
                    summary, memory_after = _memory_hashes()
                    differences = sorted(
                        name
                        for name in memory_before.keys() | memory_after.keys()
                        if memory_before.get(name) != memory_after.get(name)
                    )
                    result["memory"].update(
                        after=summary,
                        unchanged=not differences,
                        changed_paths=differences,
                    )
                except OSError as exc:
                    result["memory"]["verification_error"] = str(exc)
            (output / "run.json").write_text(json.dumps(result, indent=2) + "\n")
            logger.info(
                "CLI exit=%d; process cleanup recorded in %s",
                code,
                output / "run.json",
            )
        finally:
            signal.signal(signal.SIGINT, previous)
            signal.signal(signal.SIGTERM, previous_term)
    return code


def main() -> int:
    """Validate local paths and own the demo's three HTTP service processes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "embodiment" / "rpent" / "resources" / "first-demo.json"
    )
    parser.add_argument(
        "--runtime-python", help="Override runtime_python in the local JSON config"
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate paths without starting services or the planner",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="New run directory; must not already exist"
    )
    parser.add_argument("--planner-timeout-s", type=int, default=900)
    parser.add_argument("--max-turns", type=int, default=60)
    parser.add_argument("--startup-timeout-s", type=float, default=300)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    try:
        paths = _load_config(args)
        if (
            min(
                args.planner_timeout_s,
                args.max_turns,
                args.startup_timeout_s,
                args.cpu_threads,
            )
            <= 0
        ):
            raise ValueError(
                "timeouts, --max-turns, and --cpu-threads must be positive"
            )
    except ValueError as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    from rpent.utils.logging import get_logger

    logger = get_logger("libero_demo")
    if args.check_config:
        logger.info("demo paths validated; planner Python: %s", sys.executable)
        return 0
    try:
        if args.output_dir:
            output = args.output_dir.absolute()
            output.mkdir(parents=True, exist_ok=False)
        else:
            (ROOT / "logs").mkdir(exist_ok=True)
            output = Path(
                tempfile.mkdtemp(prefix="first-libero-pro-", dir=ROOT / "logs")
            )
    except OSError as exc:
        parser.error(f"cannot create a new output directory: {exc}")
    logger.info("demo output: %s", output)
    return _run(args, paths, output)


if __name__ == "__main__":
    raise SystemExit(main())
