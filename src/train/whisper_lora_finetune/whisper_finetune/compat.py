# Copyright (c) 2026 Paulo Condado
# License: MIT
"""Small helpers to support several Transformers versions (4.45 to 5.x)."""

from __future__ import annotations

import torch
import transformers
from packaging.version import Version

_TRANSFORMERS = Version(transformers.__version__)


def dtype_kwargs(dtype: torch.dtype = torch.float32) -> dict:
    """Keyword that sets the weight precision in `from_pretrained()` and `pipeline()`.

    Transformers 4.56 renamed `torch_dtype` to `dtype` (the old name is
    deprecated). Since Transformers 5, models are loaded in the precision
    stored in the checkpoint unless one is given (whisper-large-v3 is stored
    in float16), so it is always passed explicitly.
    """
    if _TRANSFORMERS >= Version("4.56"):
        return {"dtype": dtype}
    return {"torch_dtype": dtype}
