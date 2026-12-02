"""What a precision format plugin declares. One format per file, exported as `PLUGIN`."""
from __future__ import annotations

import json
from dataclasses import dataclass

FLOAT_SOURCES = ("BF16", "F16", "F32", "F64")


@dataclass(frozen=True)
class LayerPlan:
    """How one weight will be stored, decided from its dtype and shape alone."""
    opts: dict                                   # passed back to encode()
    outputs: tuple[tuple[str, str, tuple[int, ...]], ...]   # (suffix replacing "weight", dtype, shape)
    marker: dict                                 # the comfy_quant JSON
    tag: str = ""                                # bucket for the report, e.g. "ConvRot group 256"


@dataclass(frozen=True)
class Refusal:
    reason: str


def marker_bytes(conf: dict) -> bytes:
    """Exactly the bytes ComfyUI reads back: UTF-8 JSON, default separators."""
    return json.dumps(conf).encode("utf-8")


@dataclass
class Codec:
    id: str = ""
    label: str = ""
    file_tag: str = ""                           # goes into saved file names
    min_comfyui: str = ""
    needs: str = ""                              # runtime requirement in plain words
    quant_format: str = ""                       # stock comfy_quant format; ComfyUI may run it emulated
    # A layer whose relative error exceeds max_error is encoded again with `safer`, a codec
    # with more bits ("" = kept in source precision). Limits sit 2-3x above the typical error
    # measured on real DiT weights (INT8 ~0.009, W6A8 ~0.02, W4A8 ~0.07; reviews/F1.md).
    max_error: float = 0.05
    safer: str = ""

    def plan(self, dtype: str, shape: tuple[int, ...], recipe) -> LayerPlan | Refusal:
        raise NotImplementedError

    def encode(self, weight, plan: LayerPlan) -> tuple[dict, float]:
        """Returns ({suffix: tensor}, relative reconstruction error)."""
        raise NotImplementedError

    def _marker_tensor(self, plan: LayerPlan):
        import torch
        return torch.tensor(list(marker_bytes(plan.marker)), dtype=torch.uint8)
