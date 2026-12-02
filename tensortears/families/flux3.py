from __future__ import annotations

import re
from typing import Mapping

from ..core.recipe import Recipe
from ..core.state import TensorSpec
from ..rules import Layout, count_blocks, swap_halves
from ..rules.rename import rename_keys, table_rules
from ._base import Family

# Diffusers -> native names: the inverse of `convert_flux3_transformer_checkpoint_to_diffusers`
# (diffusers main, loaders/single_file_utils.py), checked key by key and shape by shape against
# the published headers of flux-3-image-klein: transformer/ (359 tensors, Flux3Transformer2DModel)
# and the native flux3-image-klein-bf16.safetensors (359 tensors). Native module names are those
# of comfy/ldm/flux3/model.py; detection keys are those of comfy/model_detection.py ("FLUX.3").
# The model has no biases, so only the listed parameters exist.
_BLOCK = {
    "attn.to_q.weight": "q_proj.weight", "attn.to_k.weight": "k_proj.weight", "attn.to_v.weight": "v_proj.weight",
    "attn.to_out.0.weight": "attn_out.weight",
    "attn.norm_q.weight": "norm.query_norm.scale", "attn.norm_k.weight": "norm.key_norm.scale",
    "ff.linear_in.weight": "mlp_in.weight", "ff.linear_out.weight": "mlp_out.weight",
}
_BLOCK_PREFIX = {
    r"mode_blocks\.(?P<m>\w+)\.(?P<n>\d+)\.": r"content_mode_blocks.\g<m>.\g<n>.",
    r"txt_mode_blocks\.(?P<n>\d+)\.": r"txt_mode_blocks.\g<n>.",
    r"single_transformer_blocks\.(?P<n>\d+)\.": r"single_blocks.\g<n>.",
}
_TOP = {
    r"x_embedders\.(?P<m>\w+)\.weight": r"emb_in.\g<m>.weight",
    r"context_embedder\.weight": "txt_in.weight",
    r"(?P<s>early|single)_stream_modulations\.(?P<m>\w+)\.linear\.weight": r"\g<s>_stream_modulations.\g<m>.lin.weight",
    r"timestep_embedder\.linear_1\.weight": "time_in.in_layer.weight",
    r"timestep_embedder\.linear_2\.weight": "time_in.out_layer.weight",
    # flow map (the step-distilled model only): embedder of the timestep each step jumps to
    r"target_timestep_embedder\.linear_1\.weight": "ref_time_in.in_layer.weight",
    r"target_timestep_embedder\.linear_2\.weight": "ref_time_in.out_layer.weight",
    r"proj_out\.weight": "final_layer.image.linear.weight",
}
RULES = ([(re.compile(src), dest) for src, dest in _TOP.items()]
         + [r for pre, to in _BLOCK_PREFIX.items() for r in table_rules(_BLOCK, pre, "", to)])

# Diffusers' Flux3AdaLayerNorm reads [scale, shift] from this layer, the native LastLayer reads
# [shift, scale] (comfy/ldm/flux/layers.py): the same rows in the other order (swap_halves).
_NORM_OUT = "norm_out.linear.weight"
_NORM_OUT_NATIVE = "final_layer.image.adaLN_modulation.1.weight"


def layout(tensors: Mapping[str, TensorSpec]) -> Layout:
    keys = list(tensors)
    key_map: dict[str, object] = dict(rename_keys(keys, RULES))
    if _NORM_OUT in tensors:
        key_map[_NORM_OUT] = (_NORM_OUT_NATIVE, None, swap_halves)
    note = (f"FLUX.3 Diffusers -> native rules: {count_blocks(keys, 'txt_mode_blocks.{}.')} blocks per mode, "
            f"{count_blocks(keys, 'single_transformer_blocks.{}.')} single blocks"
            + (", flow map (distilled)." if "target_timestep_embedder.linear_1.weight" in tensors else "."))
    return Layout(key_map, unmapped="error", notes=[note])


_BLOCKS = ("content_mode_blocks.*", "txt_mode_blocks.*", "single_blocks.*")

PLUGIN = Family(
    id="flux3", label="FLUX.3",
    stock_classes=("Flux3",),
    diffusers_classes=("Flux3Transformer2DModel",),
    native_keys=("content_mode_blocks.image.0.attn_out.weight", "single_stream_modulations.txt.lin.weight"),
    diffusers_keys=("mode_blocks.image.0.attn.to_out.0.weight", "single_stream_modulations.txt.linear.weight",
                    "x_embedders.image.weight"),
    stock_diffusers="no",
    layout=layout, clip_type="FLUX3",
    text_encoders="Qwen3-VL 4B", vae="FLUX.2 VAE",
    # The published INT8 files store q/k/v fused as `qkv`; the BF16 files (and this pack's output
    # for a Diffusers folder) keep q_proj/k_proj/v_proj. Stock ComfyUI loads both (`fused_qkv`).
    recipe=Recipe(include=tuple(f"{b}.{m}" for b in _BLOCKS for m in ("qkv", "?_proj", "attn_out", "mlp_in", "mlp_out")),
                  origin="layer set read from the published flux3-image-klein(-base)-int8-convrot files"),
)
