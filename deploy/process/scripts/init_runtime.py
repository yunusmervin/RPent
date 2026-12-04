# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

import json
import os
import subprocess
import sys
from pathlib import Path

from milvus_lite.server_manager import server_manager_instance
from pymilvus import MilvusClient

base = Path(sys.argv[1]).resolve()
robot = os.environ.get("MEMORY_ROBOT", "dsh")
version = os.environ.get("MEMORY_VERSION", "prod-v1")
if not robot or robot in {".", ".."} or Path(robot).name != robot:
    raise ValueError(f"invalid MEMORY_ROBOT: {robot!r}")
corpus = base / "data/corpus" / robot
for relative in (
    "task-family",
    "global",
    "_internal/agfs/frames",
    "_internal/agfs/episodes",
    "_internal/agfs/dsh-sessions",
    "_internal/agfs/lake",
    "_internal/outbox",
):
    (corpus / relative).mkdir(parents=True, exist_ok=True)
marker = corpus / "global/deployment.md"
if not marker.exists():
    marker.write_text(
        "---\nscope: global\nconfidence: verified\n---\n"
        f"Memory deployment for robot {robot}, version {version}.\n",
        encoding="utf-8",
    )
subprocess.run(["git", "init", "-q", str(corpus)], check=True)
subprocess.run(["git", "-C", str(corpus), "add", "task-family", "global"], check=True)
if (
    subprocess.run(["git", "-C", str(corpus), "diff", "--cached", "--quiet"]).returncode
    == 1
):
    subprocess.run(
        [
            "git",
            "-C",
            str(corpus),
            "-c",
            "user.name=DSH Memory",
            "-c",
            "user.email=dsh-memory@example.invalid",
            "commit",
            "-qm",
            "Initialize DSH memory corpus",
        ],
        check=True,
    )

milvus = base / "data/milvus/episodes.db"
if not milvus.exists():
    milvus.parent.mkdir(parents=True, exist_ok=True)
    client = MilvusClient(uri=str(milvus))
    client.list_collections()
    client.close()
    server_manager_instance.release_server(str(milvus))

set_a = os.environ
replacements = {
    "__AGFS_ADDRESS__": json.dumps(f"{set_a['AGFS_HOST']}:{set_a['AGFS_PORT']}"),
    "__ROBOT_NAME__": json.dumps(f"corpus-{robot}"),
    "__ROBOT_MOUNT__": json.dumps(f"/corpus/{robot}"),
    "__CORPUS_ROOT__": json.dumps(str(corpus)),
    "__FRAMES_ROOT__": json.dumps(str(corpus / "_internal/agfs/frames")),
    "__EPISODES_ROOT__": json.dumps(str(corpus / "_internal/agfs/episodes")),
    "__DSH_SESSIONS_ROOT__": json.dumps(str(corpus / "_internal/agfs/dsh-sessions")),
    "__LAKE_ROOT__": json.dumps(str(corpus / "_internal/agfs/lake")),
}
config = (base / "agfs-config.template.yaml").read_text(encoding="utf-8")
for key, value in replacements.items():
    config = config.replace(key, value)
(base / "agfs-config.generated.yaml").write_text(config, encoding="utf-8")
