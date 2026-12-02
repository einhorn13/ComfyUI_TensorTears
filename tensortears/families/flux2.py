from __future__ import annotations

import re
from typing import Mapping

from ..core.recipe import Recipe
from ..core.state import TensorSpec
from ..rules import Layout, fuse_rows, swap_halves
from ..rules.rename import PARAM, rename_keys, table_rules
from ._base import Family

# Inverse of the tables in diffusers `convert_flux2_transformer_checkpoint_to_diffusers`
# (loaders/single_file_utils.py). Native RMS-norm parameters are spelled `.weight`, as ComfyUI
# and the published Klein files spell them (BFL's own `.scale` is renamed by ComfyUI on load).
_TOP = {
    "x_embedder": "img_in",
    "context_embedder": "txt_in",
    "time_guidance_embed.timestep_embedder.linear_1": "time_in.in_layer",
    "time_guidance_embed.timestep_embedder.linear_2": "time_in.out_layer",
    "time_guidance_embed.guidance_embedder.linear_1": "guidance_in.in_layer",    # dev only, Klein has none
    "time_guidance_embed.guidance_embedder.linear_2": "guidance_in.out_layer",
    "double_stream_modulation_img.linear": "double_stream_modulation_img.lin",
    "double_stream_modulation_txt.linear": "double_stream_modulation_txt.lin",
    "single_stream_modulation.linear": "single_stream_modulation.lin",
    "proj_out": "final_layer.linear",
}
_DOUBLE = {
    "attn.norm_q": "img_attn.norm.query_norm", "attn.norm_k": "img_attn.norm.key_norm",
    "attn.to_out.0": "img_attn.proj", "ff.linear_in": "img_mlp.0", "ff.linear_out": "img_mlp.2",
    "attn.norm_added_q": "txt_attn.norm.query_norm", "attn.norm_added_k": "txt_attn.norm.key_norm",
    "attn.to_add_out": "txt_attn.proj", "ff_context.linear_in": "txt_mlp.0", "ff_context.linear_out": "txt_mlp.2",
}
_SINGLE = {
    "attn.to_qkv_mlp_proj": "linear1", "attn.to_out": "linear2",
    "attn.norm_q": "norm.query_norm", "attn.norm_k": "norm.key_norm",
}
# Split in Diffusers, one fused projection natively (rows: q, k, v).
_QKV = {"img_attn": ("to_q", "to_k", "to_v"), "txt_attn": ("add_q_proj", "add_k_proj", "add_v_proj")}
_DOUBLE_PRE, _SINGLE_PRE = r"transformer_blocks\.(?P<i>\d+)\.", r"single_transformer_blocks\.(?P<i>\d+)\."

RULES = (table_rules(_TOP) + table_rules(_DOUBLE, _DOUBLE_PRE, to_prefix=r"double_blocks.\g<i>.")
         + table_rules(_SINGLE, _SINGLE_PRE, to_prefix=r"single_blocks.\g<i>."))


def layout(tensors: Mapping[str, TensorSpec]) -> Layout:
    key_map: dict[str, object] = dict(rename_keys(tensors, RULES))
    for stream, parts in _QKV.items():
        fuse_rows(key_map, tensors, re.compile(rf"{_DOUBLE_PRE}attn\.(?P<part>{'|'.join(parts)})(?P<post>{PARAM})"),
                  parts, rf"double_blocks.\g<i>.{stream}.qkv\g<post>")
    # The model has no biases; a `norm_out.linear.bias` would need the same swap and is left
    # unmapped on purpose so the planner reports it instead of guessing.
    if "norm_out.linear.weight" in tensors:
        key_map["norm_out.linear.weight"] = ("final_layer.adaLN_modulation.1.weight", None, swap_halves)
    guidance = "time_guidance_embed.guidance_embedder.linear_1.weight" in tensors
    return Layout(key_map, unmapped="error",
                  notes=["FLUX.2 Diffusers -> native rules: attention q/k/v fused, final modulation halves "
                         "swapped" + (", guidance embedder present (dev)." if guidance else ", no guidance embedder (Klein).")])


PLUGIN = Family(
    id="flux2", label="FLUX.2",
    stock_classes=("Flux2*",),
    diffusers_classes=("Flux2Transformer2DModel",),
    native_keys=("double_blocks.0.img_attn.qkv.weight", "double_stream_modulation_img.lin.weight"),
    diffusers_keys=("double_stream_modulation_img.linear.weight", "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight"),
    stock_diffusers="partial",
    layout=layout, clip_type="FLUX2",   # Mistral 3 -> flux2_te; Qwen3 4B/8B -> klein_te only under FLUX/FLUX2
    text_encoders="Mistral Small 3 (dev) or Qwen3 (Klein)", vae="FLUX.2 VAE",
    recipe=Recipe(include=("double_blocks.*", "single_blocks.*"),
                  origin="Comfy-Org/comfy-quants flux2_int8_tensorwise.yaml"),
)
