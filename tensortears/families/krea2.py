from __future__ import annotations

from typing import Mapping

from ..core.recipe import Recipe
from ..core.state import TensorSpec
from ..rules import Layout, count_blocks, flatten
from ..rules.rename import rename_keys, table_rules
from ._base import Family

# Diffusers -> native rules, the inverse of `convert_krea2_transformer_checkpoint_to_diffusers` in
# https://github.com/huggingface/diffusers/blob/main/src/diffusers/loaders/single_file_utils.py
# checked against the module names in diffusers' models/transformers/transformer_krea2.py and
# ComfyUI's comfy/ldm/krea2/model.py. Both sides use zero-centred RMSNorm scales ((1 + w) * x),
# so values pass through untouched. The one shape change: a main block's `scale_shift_table` is
# (6, dim) in Diffusers and a flat (6 * dim,) `mod.lin` natively (DoubleSharedModulation);
# the final layer's table is (2, dim) on both sides. Nothing is split, fused or dropped.
_TOP = {   # module renames, .weight/.bias carried over
    "img_in": "first",
    "time_embed.linear_1": "tmlp.0",
    "time_embed.linear_2": "tmlp.2",
    "time_mod_proj": "tproj.1",
    "txt_in.linear_1": "txtmlp.1",
    "txt_in.linear_2": "txtmlp.3",
    "text_fusion.projector": "txtfusion.projector",
    "final_layer.linear": "last.linear",
}
_TOP_PARAMS = {   # whole key names
    "txt_in.norm.weight": "txtmlp.0.scale",
    "final_layer.norm.weight": "last.norm.scale",
    "final_layer.scale_shift_table": "last.modulation.lin",
}
_BLOCK = {   # inside main and text-fusion blocks, .weight/.bias carried over
    "attn.to_q": "attn.wq", "attn.to_k": "attn.wk", "attn.to_v": "attn.wv",
    "attn.to_out.0": "attn.wo", "attn.to_gate": "attn.gate",
    "ff.gate": "mlp.gate", "ff.up": "mlp.up", "ff.down": "mlp.down",
}
_BLOCK_PARAMS = {
    "attn.norm_q.weight": "attn.qknorm.qnorm.scale",
    "attn.norm_k.weight": "attn.qknorm.knorm.scale",
    "norm1.weight": "prenorm.scale",
    "norm2.weight": "postnorm.scale",
}
# block prefix (Diffusers regex) -> native prefix template
_MAIN = (r"transformer_blocks\.(?P<i>\d+)\.", r"blocks.\g<i>.")
_TEXT = (r"text_fusion\.(?P<kind>layerwise|refiner)_blocks\.(?P<i>\d+)\.", r"txtfusion.\g<kind>_blocks.\g<i>.")

RULES = (table_rules(_TOP) + table_rules(_TOP_PARAMS, suffix="")
         + [r for pre, to in (_MAIN, _TEXT)
            for r in table_rules(_BLOCK, pre, to_prefix=to) + table_rules(_BLOCK_PARAMS, pre, "", to)]
         + table_rules({"scale_shift_table": "mod.lin"}, _MAIN[0], "", _MAIN[1]))


def layout(tensors: Mapping[str, TensorSpec]) -> Layout:
    keys = list(tensors)
    key_map: dict[str, object] = dict(rename_keys(keys, RULES))
    for src, dest in key_map.items():
        if dest.endswith(".mod.lin"):
            key_map[src] = (dest, None, flatten)
    note = (f"Krea 2 Diffusers -> native rules: {count_blocks(keys, 'transformer_blocks.{}.')} blocks, "
            f"{count_blocks(keys, 'text_fusion.layerwise_blocks.{}.')}+"
            f"{count_blocks(keys, 'text_fusion.refiner_blocks.{}.')} text-fusion blocks.")
    return Layout(key_map, unmapped="error", notes=[note])


PLUGIN = Family(
    id="krea2", label="Krea 2",
    stock_classes=("Krea2*",),
    diffusers_classes=("Krea2Transformer2DModel",),
    native_keys=("txtfusion.projector.weight", "blocks.0.attn.wq.weight"),   # the first is stock detection's key
    diffusers_keys=("text_fusion.projector.weight", "transformer_blocks.0.attn.to_q.weight"),
    stock_diffusers="no",
    layout=layout, clip_type="KREA2", text_encoders="Qwen3-VL 4B", vae="Wan 2.1 VAE",
    recipe=Recipe(include=("blocks.*.attn.*", "blocks.*.mlp.*"),
                  origin="layer set read from the published krea2_raw_int8_convrot file"),
)
