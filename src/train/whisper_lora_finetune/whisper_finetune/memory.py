# Copyright (c) 2026 Paulo Condado
# License: MIT
"""Detect "out of memory" errors and explain them to the user.

When the graphics chip (NVIDIA / CUDA, Apple / MPS) or the computer runs
out of memory, PyTorch raises a long, technical error. This module
recognises those errors and prints a short explanation with the exact
change to make in the training command.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from .config import ExperimentConfig

logger = logging.getLogger("train")

# Exit code used when training stops because memory ran out
# (lets scripts such as run_lora.sh tell it apart from other errors).
EXIT_OUT_OF_MEMORY = 3

# Fragments found in PyTorch's messages when memory runs out.
_OOM_MESSAGES = (
    "out of memory",                    # CUDA and MPS ("MPS backend out of memory")
    "can't allocate memory",            # CPU
    "invalid buffer size",              # MPS, when a single tensor is too large
    "failed to allocate",
)

#_SMALLER_MODEL = {"large-v3": "medium", "medium": "small"}
_SMALLER_MODEL = {"large-v3": "large-v3-turbo", "large-v3-turbo": "medium", "medium": "small"}

PHASE_SEGMENTATION = "segmenting long recordings"
PHASE_LOADING = "loading the model"
PHASE_TRAINING = "training"
PHASE_EVALUATION = "checking the results on the validation sentences"


def is_out_of_memory(error: BaseException) -> bool:
    """True if `error` (or an error it wraps) means memory ran out."""
    oom_types = tuple(
        t
        for t in (
            MemoryError,
            getattr(torch, "OutOfMemoryError", None),
            getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
        )
        if isinstance(t, type)
    )
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, oom_types):
            return True
        if isinstance(error, RuntimeError) and any(
            fragment in str(error).lower() for fragment in _OOM_MESSAGES
        ):
            return True
        error = error.__cause__ or error.__context__
    return False


def report_out_of_memory(
    cfg: ExperimentConfig,
    phase: str,
    output_dir: Path | None,
) -> None:
    """Log a plain-language explanation and the suggested next command options."""
    t = cfg.training
    lines = [
        f"The computer ran out of memory while {phase}.",
        "Training was stopped safely. Nothing is wrong with your recordings.",
        "",
        "What you can do (try the first suggestion first):",
    ]

    if phase == PHASE_SEGMENTATION:
        lines += [
            f"  - Add  --segment-batch-size 1  (now {cfg.data.segment_batch_size}).",
            "  - Or add  --segment-model medium  to cut long recordings with a smaller model.",
            "  - Or add  --long-audio keep  to skip cutting long recordings.",
        ]
    else:
        if t.batch_size > 1:
            new_batch = max(1, t.batch_size // 2)
            new_accum = t.grad_accum * t.batch_size // new_batch
            lines.append(
                f"  - Add  --batch-size {new_batch} --grad-accum {new_accum}  "
                f"(now {t.batch_size} and {t.grad_accum}). The model learns the same way, "
                "only more slowly."
            )
        smaller = _SMALLER_MODEL.get(cfg.model.size)
        if smaller:
            lines.append(
                f"  - Use a smaller model:  --model {smaller}  (now {cfg.model.size}). "
                "Remember to use the same size in the test."
            )
        elif t.batch_size == 1:
            lines.append("  - You are already using the smallest settings: try a computer with more memory.")
    lines.append("  - Close other programs (browsers, video calls) and run the command again.")

    if output_dir is not None and output_dir.exists():
        lines += [
            "",
            f"The unfinished output folder can be deleted: {output_dir}",
        ]

    logger.error("=" * 70)
    logger.error("NOT ENOUGH MEMORY")
    logger.error("=" * 70)
    for line in lines:
        logger.error(line)
    logger.error("=" * 70)
