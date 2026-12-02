from __future__ import annotations

import re
from typing import Mapping

from ..core.recipe import Recipe
from ..core.state import TensorSpec
from ..rules import Layout, fuse_rows, refuse_leftovers
from ..rules.rename import PARAM, rename_keys, table_rules
from ._base import Family

# Inverse of Z_IMAGE_KEYS_RENAME_DICT in diffusers `convert_z_image_transformer_checkpoint_to_diffusers`
# (loaders/single_file_utils.py), cross-checked with ComfyUI `comfy.utils.z_image_to_diffusers`.
# Own table instead of the stock map: the stock one hard-codes two refiner layers, needs ComfyUI
# imported, and so could not be proven by a unit test.
_BLOCK = r"(?:layers|context_refiner|noise_refiner)\.\d+\.attention\."
RULES = (table_rules({"all_final_layer.2-1": "final_layer", "all_x_embedder.2-1": "x_embedder"}, suffix=r"\..+")
         + table_rules({"to_out.0": "out", "norm_q": "q_norm", "norm_k": "k_norm"}, prefix=_BLOCK))
_QKV = re.compile(f"(?P<pre>{_BLOCK})to_(?P<part>[qkv])(?P<post>{PARAM})")
# Diffusers-only names; one left over after the rules would pass through under a wrong name.
_DIFFUSERS_ONLY = re.compile(r"(?:^|\.)(?:to_[qkv]|to_out|norm_[qk]|all_final_layer|all_x_embedder)(?:\.|$)")


def layout(tensors: Mapping[str, TensorSpec]) -> Layout:
    key_map: dict[str, object] = dict(rename_keys(tensors, RULES))
    # native attention keeps one fused projection: rows are q, then k, then v
    fuse_rows(key_map, tensors, _QKV, "qkv", r"\g<pre>qkv\g<post>")
    refuse_leftovers(tensors, key_map, _DIFFUSERS_ONLY, "Z-Image")
    # Every other name is the same in both layouts. Like the stock loader ("for zeta chroma"),
    # pass those through: a variant's extra weights reach the model instead of being refused.
    return Layout(key_map, unmapped="keep",
                  notes=["Z-Image Diffusers -> native rules: attention to_q/to_k/to_v fused into qkv."])


PLUGIN = Family(
    id="z_image", label="Z-Image",
    stock_classes=("ZImage*",),
    diffusers_classes=("ZImageTransformer2DModel",),
    native_keys=("cap_embedder.1.weight", "noise_refiner.0.attention.qkv.weight"),
    diffusers_keys=("noise_refiner.0.attention.to_q.weight",),
    stock_diffusers="converts",
    # Stock ZImage is a Lumina2 config; a Qwen3 4B encoder becomes z_image.te under any type but FLUX/FLUX2.
    layout=layout, clip_type="LUMINA2",
    text_encoders="Qwen3 4B", vae="FLUX VAE (ae.safetensors)",
    # The layers all three published files quantize; two of them also take layers.*.adaLN_modulation.
    recipe=Recipe(include=tuple(f"{b}.*.{m}" for b in ("layers", "context_refiner", "noise_refiner")
                                for m in ("attention.qkv", "attention.out", "feed_forward.w?")),
                  origin="layer set shared by the published Z-Image INT8 ConvRot files (Winnougan, martin-rizzo, PulpCut)"),
)
