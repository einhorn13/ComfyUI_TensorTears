"""Recipe: which layers of a family get quantized. Data, not code.

A module is quantized when a glob in `include` matches its name and none in `keep` does.
Names are native module paths without the trailing ".weight"; `*` also matches dots.
"""
from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, replace
from typing import Mapping

from .state import TensorSpec


@dataclass(frozen=True)
class Recipe:
    include: tuple[str, ...]
    keep: tuple[str, ...] = ()
    groupsizes: tuple[int, ...] = (256, 64, 16)   # first one that divides in_features is used
    min_dim: int = 0                              # skip Linear layers narrower than this
    origin: str = ""                              # where the layer list comes from
    generic: bool = False

    def wants(self, module: str) -> bool:
        if any(fnmatch.fnmatchcase(module, p) for p in self.keep):
            return False
        return any(fnmatch.fnmatchcase(module, p) for p in self.include)

    def with_keep(self, keep: tuple[str, ...]) -> "Recipe":
        """This recipe plus the user's `keep_layers` globs."""
        return replace(self, keep=self.keep + keep, origin=self.origin + " + keep_layers") if keep else self


def parse_patterns(text: str) -> tuple[str, ...]:
    """One glob per line or comma; blank lines and # comments are ignored."""
    out = []
    for line in (text or "").replace(",", "\n").splitlines():
        line = line.split("#", 1)[0].strip()
        if line.endswith(".weight"):
            line = line[: -len(".weight")]      # people paste tensor keys; recipes name modules
        if line:
            out.append(line)
    return tuple(out)


# An index followed by a named child: blocks.3.attn.q. A bare `text_embedding.0` is a layer
# of a Sequential (an embedder MLP), not a block.
_BLOCK = re.compile(r"(^|\.)(?P<i>\d+)\.(?!weight$|bias$)[A-Za-z_]")


def generic(tensors: Mapping[str, TensorSpec]) -> Recipe:
    """Fallback for families without a recipe: large Linear layers inside repeated blocks.

    Every published recipe quantizes those and keeps embedders, heads and modulation; which
    of the repeated blocks are sensitive differs per family, so this is a guess to verify.
    """
    count, indices, large = {}, {}, {}
    for key, spec in tensors.items():
        m = _BLOCK.search(key)
        if m and key.endswith(".weight"):
            pattern = re.sub(r"\.\d+(?=\.|$)", ".*", key[:-7])
            count[pattern] = count.get(pattern, 0) + 1
            indices.setdefault(key[: m.start("i")], set()).add(m.group("i"))
            if len(spec.shape) == 2 and min(spec.shape) >= 1024:
                large[pattern] = key[: m.start("i")]
    # A block layer repeats: a layer met once in a container with a single index
    # (t_embedder.1.linear_1) is an embedder or head built as a Sequential, not a block, and stays
    # at full precision. The per-pattern count keeps nested UNet names (input_blocks.4.1.transformer_blocks.0...).
    include = {p for p, c in large.items() if count[p] > 1 or len(indices[c]) > 1}
    # min_dim repeats the size test per layer: a glob made from one large layer also matches
    # small layers of the same name in other blocks.
    return Recipe(tuple(sorted(include)), min_dim=1024, generic=True,
                  origin="generic rule (large Linear layers in repeated blocks)")


def derive(tensors: Mapping[str, TensorSpec], prefix: str = "") -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Read a recipe off an existing quantized file: (quantized patterns, kept 2-D patterns) with counts."""
    quant: dict[str, int] = {}
    kept: dict[str, int] = {}
    for key, spec in tensors.items():
        if not key.startswith(prefix) or not key.endswith(".weight") or len(spec.shape) != 2:
            continue
        module = key[len(prefix):-7]
        pattern = re.sub(r"\.\d+(?=\.|$)", ".*", module)
        bucket = quant if prefix + module + ".comfy_quant" in tensors else kept
        bucket[pattern] = bucket.get(pattern, 0) + 1
    order = lambda d: sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))  # noqa: E731
    return order(quant), order(kept)
