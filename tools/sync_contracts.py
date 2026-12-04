# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Synchronize versioned component contracts into the integration mirror."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "episode.schema.json": ROOT
    / "memory-kernel"
    / "memory_kernel"
    / "contracts"
    / "episode.schema.json",
    "dsh-session.schema.json": ROOT
    / "memory-kernel"
    / "memory_kernel"
    / "contracts"
    / "dsh-session.schema.json",
    "mcp-tools.yaml": ROOT
    / "memory-kernel"
    / "memory_kernel"
    / "contracts"
    / "mcp-tools.yaml",
    "lake-asset.schema.json": ROOT
    / "data-pipeline"
    / "memory_data_pipeline"
    / "contracts"
    / "lake-asset.schema.json",
}


def main() -> None:
    mirror = ROOT / "contracts"
    for name, source in SOURCES.items():
        target = mirror / name
        content = source.read_bytes()
        if target.is_symlink() and target.resolve() == source.resolve():
            pass
        elif target.exists() and target.read_bytes() == content:
            pass
        else:
            target.write_bytes(content)
        assert target.resolve() == source.resolve() or target.read_bytes() == content
        print(f"contract: {name} <- {source.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
