# Copyright 2026 The RPent Authors.

"""SAM3 CPU inference using RPent's existing segmentation RPC.

Start this worker before Pi0.5: upstream SAM3 construction briefly uses CUDA.
Only model placement and non-buffer device caches differ from Sam3Facade.
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

from rpent.robots.components.sam3_server import Sam3Facade, _build_argparser
from rpent.utils.logging import get_logger

logger = get_logger("sam3_cpu_server")


def tensor_attributes(model: Any, torch: Any) -> list[tuple[str, Any]]:
    """Inspect ordinary tensor attributes without serializing their contents."""
    found: list[tuple[str, Any]] = []

    def visit(value: Any, name: str, seen: set[int]) -> None:
        if isinstance(value, torch.Tensor):
            found.append((name, value))
            return
        if not isinstance(value, (dict, list, tuple)) or id(value) in seen:
            return
        seen.add(id(value))
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in items:
            visit(item, f"{name}[{key!r}]", seen)

    for module_name, module in model.named_modules():
        for name, value in vars(module).items():
            if name not in {"_parameters", "_buffers", "_modules"}:
                visit(value, f"{module_name}.{name}", set())
    return found


def report_devices(model: Any, torch: Any, phase: str) -> None:
    """Log counts and bytes, never tensor values or image data."""
    for kind, tensors in (
        ("parameters", list(model.named_parameters())),
        ("buffers", list(model.named_buffers())),
        ("ordinary_tensor_attributes", tensor_attributes(model, torch)),
    ):
        devices = Counter(str(tensor.device) for _, tensor in tensors)
        sizes: Counter[str] = Counter()
        for _, tensor in tensors:
            sizes[str(tensor.device)] += tensor.numel() * tensor.element_size()
        logger.info("%s %s counts=%s bytes=%s", phase, kind, dict(devices), dict(sizes))
    logger.info(
        "%s CUDA allocated=%d reserved=%d peak_allocated=%d bytes",
        phase,
        torch.cuda.memory_allocated(),
        torch.cuda.memory_reserved(),
        torch.cuda.max_memory_allocated(),
    )


class CpuSam3Facade(Sam3Facade):
    """Place a real SAM3 model on CPU after standard upstream initialization."""

    def _load(self, checkpoint: str) -> None:
        import torch
        from sam3.model import decoder
        from sam3.model.position_encoding import PositionEmbeddingSine
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.sam.transformer import RoPEAttention

        rope_types = (RoPEAttention,)
        simple_rope = getattr(decoder, "SimpleRoPEAttention", None)
        if simple_rope is not None:
            rope_types += (simple_rope,)
        started = time.monotonic()
        super()._load(checkpoint)
        report_devices(self._model, torch, "standard_cuda_load")
        self._model.to("cpu")
        changed: Counter[str] = Counter()
        for module in self._model.modules():
            if isinstance(module, PositionEmbeddingSine):
                # Its cache is keyed by resolution, not device, and is not a buffer.
                module.cache.clear()
                changed["position_caches_cleared"] += 1
            if isinstance(module, decoder.TransformerDecoder) and hasattr(
                module, "coord_cache"
            ):
                # The existing lazy path rebuilds coordinates on reference_boxes.device.
                module.coord_cache.clear()
                module.compilable_cord_cache = None
                module.compilable_stored_size = None
                changed["decoder_coordinate_caches_cleared"] += 1
            if isinstance(module, rope_types):
                module.freqs_cis = module.freqs_cis.to("cpu")
                if hasattr(module, "freqs_cis_real"):
                    module.freqs_cis_real = module.freqs_cis.real
                if hasattr(module, "freqs_cis_imag"):
                    module.freqs_cis_imag = module.freqs_cis.imag
                changed["rope_frequency_caches_moved"] += 1

        self._processor = Sam3Processor(
            self._model, device="cpu", confidence_threshold=0.0
        )
        self._device = "cpu"
        self._image_digest = None
        self._image_state = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        logger.info("CPU device cache changes: %s", dict(changed))
        report_devices(self._model, torch, "cpu_ready")

        tensors = (
            list(self._model.named_parameters())
            + list(self._model.named_buffers())
            + tensor_attributes(self._model, torch)
        )
        remaining = [name for name, tensor in tensors if tensor.device.type != "cpu"]
        if remaining:
            raise RuntimeError(f"SAM3 retained non-CPU model tensors: {remaining}")
        torch.cuda.reset_peak_memory_stats()
        logger.info("real SAM3 CPU worker ready in %.2fs", time.monotonic() - started)

    def segment(
        self,
        image_base64: str,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
    ) -> dict[str, Any]:
        started = time.monotonic()
        response = super().segment(
            image_base64, text_prompt=text_prompt, point=point, min_score=min_score
        )
        logger.info(
            "segment mode=%s elapsed_s=%.3f found=%s score=%s mask_shape=%s",
            "text" if text_prompt is not None else "point",
            time.monotonic() - started,
            response.get("found"),
            response.get("score"),
            response.get("mask_shape"),
        )
        report_devices(self._model, self._torch, "after_segment")
        return response


def build_parser() -> argparse.ArgumentParser:
    parser = _build_argparser()
    parser.description = (
        "RPent SAM3 CPU inference server (CUDA required during initialization)"
    )
    parser.add_argument("--checkpoint", default=os.environ.get("SAM3_CHECKPOINT_PATH"))
    parser.add_argument("--cpu-threads", type=int, default=4)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    if args.cuda_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)
    if not args.checkpoint:
        raise RuntimeError("set SAM3_CHECKPOINT_PATH or pass --checkpoint")
    if args.cpu_threads < 1:
        raise ValueError("--cpu-threads must be positive")
    import torch

    torch.set_num_threads(args.cpu_threads)
    logger.info(
        "startup checkpoint=%s transport=%s host=%s port=%d CPU_threads=%d torch=%s CUDA_available=%s",
        Path(args.checkpoint).expanduser().resolve(),
        args.transport,
        args.host,
        args.port,
        torch.get_num_threads(),
        torch.__version__,
        torch.cuda.is_available(),
    )
    facade = CpuSam3Facade(args.checkpoint)
    facade.serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
