# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Verify component pins, contract mirrors and release archive boundaries."""

from __future__ import annotations

import configparser
import re
import subprocess
import tarfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PATHS = {
    "memory-kernel": "memory-kernel",
    "rpent": "embodiment/rpent",
    "dsh-integration": "integrations/dsh",
    "data-pipeline": "data-pipeline",
}


def _head(path: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(ROOT / path), "rev-parse", "HEAD"], text=True
    ).strip()


def _check_archives(release: dict) -> None:
    for kind in ("process", "docker"):
        name = release["artifacts"][kind]
        path = ROOT / "deploy" / "dist" / name
        with tarfile.open(path, "r:gz") as archive:
            names = archive.getnames()
            assert not [
                name
                for name in names
                if name.endswith(("model.safetensors", "memory.env", ".pid"))
                or "/data/" in name
                or name.startswith("/")
            ], name
            for member in archive.getmembers():
                if member.isfile() and member.size <= 2_000_000:
                    stream = archive.extractfile(member)
                    assert stream is not None
                    content = stream.read()
                    assert not re.search(rb"/home/[^\s/]+/", content), member.name
                    assert not re.search(rb"/Users/[^\s/]+/", content), member.name
        print(f"archive: {name} boundaries passed")


def main() -> None:
    release = yaml.safe_load((ROOT / "release.yaml").read_text(encoding="utf-8"))
    modules = configparser.ConfigParser()
    modules.read(ROOT / ".gitmodules")
    for name, path in PATHS.items():
        expected = release["repositories"][name]
        assert expected["url"] == modules[f'submodule "{path}"']["url"], name
        assert _head(path) == expected["commit"], (name, _head(path), expected)
        print(f"pin: {name} {expected['commit']}")
    for name in ("episode.schema.json", "dsh-session.schema.json", "mcp-tools.yaml"):
        assert (ROOT / "contracts" / name).resolve() == (
            ROOT / "memory-kernel" / "memory_kernel" / "contracts" / name
        ).resolve(), name
    assert (ROOT / "contracts" / "lake-asset.schema.json").read_bytes() == (
        ROOT
        / "data-pipeline"
        / "memory_data_pipeline"
        / "contracts"
        / "lake-asset.schema.json"
    ).read_bytes()
    assert list((ROOT / "memory-kernel" / "dist").glob("memory_kernel-*.whl"))
    assert list((ROOT / "data-pipeline" / "dist").glob("memory_data_pipeline-*.whl"))
    _check_archives(release)
    print("release: all component and artifact checks passed")


if __name__ == "__main__":
    main()
