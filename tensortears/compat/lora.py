"""Run the stock LoRA loading path up to the point of patching, and report what it would patch.

This replicates `comfy.sd.load_lora_for_models` (key map -> convert_lora -> load_lora) and the
`key in model_sd` test of `ModelPatcher.add_patches`, without cloning or patching the model.
It is the only file of the LoRA check that imports comfy.*.
"""
from __future__ import annotations

import inspect
import logging
import math
import os
from collections import Counter

from . import comfy as stock
from ..core import lora_check, roles
from ..core.lora_check import LoraCheck, Patch

NONE = "none"
MEASURE_CUDA, MEASURE_CPU = 64, 16     # layers measured for survival; each one is dequantized and re-rounded
LABELS = {"int8_tensorwise": "INT8", "float8_e4m3fn": "FP8", "asym_w4a8_int8": "W4A8", "w6a8_int8": "W6A8"}


class _Tracking(dict):
    """A state dict that remembers which keys the stock loader actually read."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.read: set[str] = set()

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.read.add(key)
        return value

    def get(self, key, default=None):
        if key in self:
            return self[key]
        return default


def list_loras() -> list[str]:
    import folder_paths
    return [NONE] + list(folder_paths.get_filename_list("loras"))


def lora_path(name: str) -> str:
    import folder_paths
    path = folder_paths.get_full_path("loras", name)
    if path is None:
        raise FileNotFoundError(f"{name} is no longer in models/loras. Refresh the node list.")
    return path


def _shape(t) -> tuple[int, ...] | None:
    return tuple(int(d) for d in t.shape) if t is not None and hasattr(t, "shape") else None


def _is_quantized(t) -> bool:
    import torch
    if type(t).__name__ == "QuantizedTensor":
        return True
    return t.dtype in (torch.int8, getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None))


# Positions of tensors inside the stock adapters' `weights` tuples (comfy/weight_adapter/*.py).
_FACTORS = {
    "lora": {"up": 0, "down": 1, "mid": 3},
    "loha": {"w1a": 0, "w1b": 1, "w2a": 3, "w2b": 4, "t1": 5},
    "lokr": {"w1": 0, "w2": 1, "w1_a": 3, "w1_b": 4, "w2_a": 5, "w2_b": 6, "t2": 7},
}


def _describe(value) -> tuple[str, dict, list]:
    """(kind, factor shapes, every tensor inside) for one entry of load_lora's patch dict."""
    from comfy.weight_adapter import WeightAdapterBase
    if isinstance(value, WeightAdapterBase):
        kind, weights = value.name, tuple(value.weights)
        factors = {}
        for role, i in _FACTORS.get(kind, {}).items():
            s = _shape(weights[i]) if i < len(weights) else None
            if s is not None:
                factors[role] = s
        if kind == "lora" and len(weights) > 5 and weights[5] is not None:
            factors["reshape"] = tuple(int(d) for d in weights[5])
        return kind, factors, list(weights)
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str):
        kind, data = value
        factors = {kind: _shape(data[0])} if kind in ("diff", "set") and _shape(data[0]) is not None else {}
        return kind, factors, list(data)
    return "unknown", {}, []


def _flatten(items) -> list:
    out = []
    for x in items:
        if isinstance(x, (tuple, list)):
            out += _flatten(x)
        elif hasattr(x, "shape"):
            out.append(x)
    return out


def _target(key, model_sd: dict, clip_sd: dict):
    """Resolve a patch-dict key like add_patches does: str, or (key, (dim, start, length)[, fn])."""
    name, offset = (key, None) if isinstance(key, str) else (key[0], key[1])
    t = model_sd.get(name)
    if t is None:
        t = clip_sd.get(name)
    if t is None:
        return name, None, False
    shape = list(_shape(t))
    if offset is not None:
        shape[offset[0]] = offset[2]
    return name, tuple(shape), _is_quantized(t)


def base_name(model) -> str:
    try:
        return type(model.model.model_config).__name__
    except Exception:
        return type(model.model).__name__


def _is_configurable(model, key) -> bool:
    try:
        import comfy.utils
        from comfy.configurable import ConfigurableModule
        name = key[0] if isinstance(key, tuple) else key
        return isinstance(comfy.utils.get_attr(model.model, name.rsplit(".", 1)[0]), ConfigurableModule)
    except Exception:
        return False


def _sample(items: list, limit: int) -> list:
    """At most `limit` items, spread evenly over the list; the same ones on every run."""
    return items[::max(1, math.ceil(len(items) / max(1, limit)))]


def can_measure() -> bool:
    """True when the bake engine's measuring API (task L1) is in this build."""
    return (hasattr(stock, "measure_patch")
            and all(hasattr(lora_check, n) for n in ("LayerBake", "survival_summary", "DROWNED", "WEAK"))
            and "survival" in inspect.signature(lora_check.check).parameters)


def _survival(model, candidates: list) -> list:
    """LayerBake for a sample of (patch key, patch value) pairs that target quantized weights.

    Read-only: no clone, no add_patches; each weight is dequantized and re-rounded in temporaries."""
    import torch
    device = stock.compute_device()
    out, failed = [], Counter()
    with torch.no_grad():
        for key, value in _sample(candidates, MEASURE_CUDA if device.type == "cuda" else MEASURE_CPU):
            name, offset, fn = (key, None, None) if isinstance(key, str) else (tuple(key) + (None, None))[:3]
            try:
                bake = stock.measure_patch(model, name, [(1.0, value, 1.0, offset, fn)], device)
            except Exception as e:  # one odd layer (or out of memory) must not hide the rest
                failed[type(e).__name__] += 1
                continue
            if bake is not None:
                out.append(bake)
    if failed:
        logging.warning("TensorTears: LoRA survival was not measured on %d layers (%s)", sum(failed.values()),
                        ", ".join(failed))
    return out


def survival_line(c) -> str:
    """One line for the node face: does this LoRA come through the base's rounding. "" = not measured."""
    items = list(getattr(c, "survival", None) or ())
    if not items:
        return ""
    median, _drowned, n = lora_check.survival_summary(items)
    fmt = Counter(b.fmt for b in items).most_common(1)[0][0]
    label = LABELS.get(fmt, fmt)
    ratio = ">99x" if median > 99 else f"{median:.1f}x"
    seen = f"{n} of {getattr(c, 'survival_of', 0) or n} layers"
    if median < lora_check.DROWNED:
        return f"Survival:  bake before quantizing - {label} rounding drowns this LoRA ({ratio} the noise, {seen})"
    if median < lora_check.WEAK:
        return f"Survival:  LoRA is weakened by {label} ({ratio} the noise, {seen}) - bake before quantizing"
    return f"Survival:  LoRA will survive {label} ({ratio} the rounding noise, {seen})"


def check_lora(model, path: str, clip=None, measure: bool = True) -> LoraCheck:
    """What stock 'Load LoRA' would do with this file on this base, without patching anything."""
    import comfy.lora
    import comfy.lora_convert
    import comfy.utils

    lora, _meta = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)  # nodes.py LoraLoader
    key_map: dict = {}  # a fresh dict: the stock functions default to one shared mutable {}
    key_map = comfy.lora.model_lora_keys_unet(model.model, key_map)
    if clip is not None:
        key_map = comfy.lora.model_lora_keys_clip(clip.cond_stage_model, key_map)
    converted = comfy.lora_convert.convert_lora(lora)
    tracked = _Tracking(converted)
    loaded = comfy.lora.load_lora(tracked, key_map, log_missing=False)

    model_sd = model.model.state_dict()
    clip_sd = clip.cond_stage_model.state_dict() if clip is not None else {}
    names = {id(v): k for k, v in converted.items()}
    patches, quantized = [], []
    for key, value in loaded.items():
        kind, factors, tensors = _describe(value)
        target, shape, quant = _target(key, model_sd, clip_sd)
        if kind == "config":
            # stock applies a config patch only to a ConfigurableModule; anything else is dropped
            shape = () if _is_configurable(model, key) else None
        sources = tuple(sorted({names[id(t)] for t in _flatten(tensors) if id(t) in names}))
        patches.append(Patch(target=target, kind=kind, sources=sources, target_shape=shape,
                             factors=factors, quantized=quant))
        if (quant and target in model_sd and kind not in ("config", "set")
                and lora_check.shape_ok(patches[-1]) is not False):
            quantized.append((key, value))

    # How much of the LoRA is left after the base's own rounding: measured, when the bake engine is there.
    survival = _survival(model, quantized) if measure and quantized and can_measure() else []
    extra = {"survival": survival, "survival_of": len(quantized)} if survival else {}
    return lora_check.check(converted.keys(), tracked.read, patches, lora=os.path.basename(path),
                            base=base_name(model), scheme=roles.lora_scheme(lora.keys()),
                            converted=converted is not lora, clip_checked=clip is not None, **extra)
