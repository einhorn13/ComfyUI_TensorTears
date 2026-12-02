"""Building blocks for a family's layout rules.

A family's `layout` is a function `tensors -> Layout`. These helpers cover the common
cases so a family file stays a few lines long.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping

from ..core.plan import PlanError
from ..core.state import TensorSpec


@dataclass
class Layout:
    key_map: dict[str, object]
    unmapped: str = "error"                 # "error" or "keep"
    drop: tuple[str, ...] = ()
    notes: list[str] = field(default_factory=list)


def count_blocks(keys, template: str) -> int:
    """How many consecutive indices exist for a pattern such as 'transformer_blocks.{}.'"""
    n = 0
    while any(k.startswith(template.format(n)) for k in keys):
        n += 1
    return n


def stock_map(name: str, config: Callable[[Mapping[str, TensorSpec]], dict], *,
              unmapped: str = "error", drop: tuple[str, ...] = (),
              note: str = "") -> Callable[[Mapping[str, TensorSpec]], Layout]:
    """Use one of ComfyUI's own `*_to_diffusers` key maps, built for this model's size."""

    def build(tensors: Mapping[str, TensorSpec]) -> Layout:
        from ..compat import comfy as stock
        key_map = stock.stock_key_map(name, config(tensors))
        return Layout(key_map, unmapped=unmapped, drop=drop, notes=[note] if note else [])

    return build


def flatten(tensor):
    """Key-map transform: store a tensor 1-D (same elements, same order). Used as
    `(dest, None, flatten)`; `out_shape` tells the planner the shape it produces."""
    return tensor.reshape(-1)


flatten.out_shape = lambda shape: (math.prod(shape),)


def swap_halves(weight):
    """Key-map transform: the two halves along dim 0 in the other order. Diffusers' final
    AdaLayerNorm projection stores (scale, shift), the original models (shift, scale)."""
    import torch
    first, second = weight.chunk(2, dim=0)
    return torch.cat([second, first], dim=0)


def fuse_rows(key_map: dict, tensors: Mapping[str, TensorSpec], pattern, parts, dest: str) -> None:
    """Projections Diffusers keeps apart and the native layout stores as one weight, rows in
    `parts` order (q, k, v). `pattern` matches one part's key in full and names the varying
    piece `part`; `dest` is a template over its groups. All slots are declared from whichever
    part is present, so a missing part (even the last one) leaves a hole that check_complete reports."""
    for key, spec in tensors.items():
        m = pattern.fullmatch(key)
        if m:
            rows = spec.shape[0]
            for i, part in enumerate(parts):
                key_map[key[:m.start("part")] + part + key[m.end("part"):]] = (m.expand(dest), (0, i * rows, rows))


def refuse_leftovers(tensors, key_map: dict, pattern, label: str) -> None:
    """For unmapped="keep" layouts: a Diffusers-only name no rule renamed (an unexpected
    position) would pass through under a wrong name, so it is refused instead."""
    left = [k for k in tensors if k not in key_map and pattern.search(k)]
    if left:
        raise PlanError(f"no {label} rule for Diffusers-only names: {', '.join(left[:5])}")


def identity(tensors: Mapping[str, TensorSpec]) -> Layout:
    """Native and Diffusers layouts share key names; only assembly is needed."""
    return Layout({k: k for k in tensors})
