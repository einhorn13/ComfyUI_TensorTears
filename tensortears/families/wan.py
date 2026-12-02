from __future__ import annotations

from typing import Mapping

from ..core.recipe import Recipe
from ..core.state import TensorSpec
from ..rules import Layout, count_blocks
from ..rules.rename import rename_keys, table_rules
from ._base import Family

# Inverse of TRANSFORMER_KEYS_RENAME_DICT / VACE_TRANSFORMER_KEYS_RENAME_DICT in
# https://github.com/huggingface/diffusers/blob/main/scripts/convert_wan_to_diffusers.py
# (cross-checked with the diffusers -> original table in
# https://github.com/ostris/ai-toolkit/blob/main/toolkit/models/v2/diffusion_models/wan.py).
# No tensor changes shape between the layouts: that script loads the renamed dict strictly.
_TOP = {
    "patch_embedding": "patch_embedding",
    "vace_patch_embedding": "vace_patch_embedding",
    "condition_embedder.time_embedder.linear_1": "time_embedding.0",
    "condition_embedder.time_embedder.linear_2": "time_embedding.2",
    "condition_embedder.text_embedder.linear_1": "text_embedding.0",
    "condition_embedder.text_embedder.linear_2": "text_embedding.2",
    "condition_embedder.time_proj": "time_projection.1",
    "condition_embedder.image_embedder.norm1": "img_emb.proj.0",
    "condition_embedder.image_embedder.ff.net.0.proj": "img_emb.proj.1",
    "condition_embedder.image_embedder.ff.net.2": "img_emb.proj.3",
    "condition_embedder.image_embedder.norm2": "img_emb.proj.4",
    "proj_out": "head.head",
}
_TOP_PARAMS = {
    "scale_shift_table": "head.modulation",
    "condition_embedder.image_embedder.pos_embed": "img_emb.emb_pos",   # FLF2V
}
_BLOCK = {
    "attn1.to_q": "self_attn.q", "attn1.to_k": "self_attn.k", "attn1.to_v": "self_attn.v",
    "attn1.to_out.0": "self_attn.o", "attn1.norm_q": "self_attn.norm_q", "attn1.norm_k": "self_attn.norm_k",
    "attn2.to_q": "cross_attn.q", "attn2.to_k": "cross_attn.k", "attn2.to_v": "cross_attn.v",
    "attn2.to_out.0": "cross_attn.o", "attn2.norm_q": "cross_attn.norm_q", "attn2.norm_k": "cross_attn.norm_k",
    "attn2.add_k_proj": "cross_attn.k_img", "attn2.add_v_proj": "cross_attn.v_img",
    "attn2.norm_added_k": "cross_attn.norm_k_img",
    # The original runs norm1, norm3 (cross-attn, affine), norm2; Diffusers renumbers them in
    # call order, so its affine norm2 is the original norm3. norm1/norm3 there carry no weights.
    "norm2": "norm3",
    "ffn.net.0.proj": "ffn.0", "ffn.net.2": "ffn.2",
}
_VACE_BLOCK = {"proj_in": "before_proj", "proj_out": "after_proj"}

_ANY_BLOCK = r"(?:vace_)?blocks\.\d+\."
RULES = (table_rules(_TOP) + table_rules(_TOP_PARAMS, suffix="")
         + table_rules(_BLOCK, prefix=_ANY_BLOCK)
         + table_rules({"scale_shift_table": "modulation"}, prefix=_ANY_BLOCK, suffix="")
         + table_rules(_VACE_BLOCK, prefix=r"vace_blocks\.\d+\."))

# Diffusers' Wan models list this in _keys_to_ignore_on_load_unexpected: some published I2V
# folders carry it, nothing reads it, and the original model has no such weight.
DROP = ("blocks.*.attn2.norm_added_q.*", "vace_blocks.*.attn2.norm_added_q.*")


def layout(tensors: Mapping[str, TensorSpec]) -> Layout:
    keys = list(tensors)
    parts = [f"{count_blocks(keys, 'blocks.{}.')} blocks"]
    if "condition_embedder.image_embedder.pos_embed" in tensors:
        parts.append("FLF2V image embedder")
    elif "condition_embedder.image_embedder.norm1.weight" in tensors:
        parts.append("I2V image embedder")
    vace = count_blocks(keys, "vace_blocks.{}.")
    if vace:
        parts.append(f"{vace} VACE blocks")
    notes = ["Wan Diffusers -> native rules: " + ", ".join(parts) + "."]
    dropped = sum(1 for k in keys if ".attn2.norm_added_q." in k)
    if dropped:
        notes.append(f"Dropped {dropped} unused attn2.norm_added_q weights (Diffusers ignores them too).")
    return Layout(rename_keys(keys, RULES), unmapped="error", drop=DROP, notes=notes)


PLUGIN = Family(
    id="wan", label="Wan 2.x",
    stock_classes=("WAN21*", "WAN22*", "WAN_*"),
    diffusers_classes=("WanTransformer3DModel", "WanVACETransformer3DModel"),
    native_keys=("head.modulation", "blocks.0.self_attn.q.weight"),
    diffusers_keys=("condition_embedder.time_embedder.linear_1.weight", "blocks.0.attn1.to_q.weight"),
    stock_diffusers="no",
    layout=layout, clip_type="WAN",
    text_encoders="UMT5-XXL", vae="Wan 2.1 VAE (Wan 2.2 VAE for the 5B model)",
    # q/k/v/o of both attentions and the feed-forward of every block; embedders and head stay.
    # `?` leaves out the Wan 2.1 I2V k_img/v_img, which none of the files read has.
    recipe=Recipe(include=("blocks.*.self_attn.?", "blocks.*.cross_attn.?", "blocks.*.ffn.*"),
                  origin="layer set read from published Wan 2.2 INT8 ConvRot files (14B T2V and I2V, 5B TI2V)"),
)
