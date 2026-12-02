from __future__ import annotations

import re
from typing import Mapping

from ..core.plan import PlanError
from ..core.recipe import Recipe
from ..core.state import TensorSpec
from ..rules import Layout, refuse_leftovers
from ..rules.rename import rename_keys, table_rules
from ._base import Family

# Inverse of the rename tables in diffusers `convert_ltx_transformer_checkpoint_to_diffusers`
# and `convert_ltx2_transformer_to_diffusers` (loaders/single_file_utils.py), plus the LTX-2.3
# additions of scripts/convert_ltx2_to_diffusers.py (LTX_2_3_TRANSFORMER_KEYS_RENAME_DICT, also
# used for 2.5). Those converters replace substrings blindly; here every rename is tied to a
# whole module name. No tensor changes shape.
_ANY = r"\..+"                                   # a module and everything below it
_TOP = {
    "time_embed": "adaln_single",
    "audio_time_embed": "audio_adaln_single",
    "av_cross_attn_video_scale_shift": "av_ca_video_scale_shift_adaln_single",
    "av_cross_attn_video_a2v_gate": "av_ca_a2v_gate_adaln_single",
    "av_cross_attn_audio_scale_shift": "av_ca_audio_scale_shift_adaln_single",
    "av_cross_attn_audio_v2a_gate": "av_ca_v2a_gate_adaln_single",
    "prompt_adaln": "prompt_adaln_single",                     # LTX-2.3+
    "audio_prompt_adaln": "audio_prompt_adaln_single",
    "proj_in": "patchify_proj",
    "audio_proj_in": "audio_patchify_proj",
}
_BLOCK_PARAMS = {
    "video_a2v_cross_attn_scale_shift_table": "scale_shift_table_a2v_ca_video",
    "audio_a2v_cross_attn_scale_shift_table": "scale_shift_table_a2v_ca_audio",
}
RULES = (table_rules(_TOP, suffix=_ANY)
         + table_rules(_BLOCK_PARAMS, prefix=r"transformer_blocks\.\d+\.", suffix="")
         # the query/key norms of every attention module, wherever it sits
         + table_rules({"norm_q": "q_norm", "norm_k": "k_norm"}, prefix=r"(?:.+\.)?", suffix=_ANY))


# Module names that exist only in the Diffusers layout. Everything else passes through
# unchanged, so one of these left over after the rules (an unexpected position) is refused.
_DIFFUSERS_ONLY = re.compile(r"(?:^|\.)(?:(?:audio_)?(?:time_embed|proj_in|prompt_adaln)|norm_[qk]|av_cross_attn_\w+"
                             r"|\w+_a2v_cross_attn_scale_shift_table)(?:\.|$)")


def layout(tensors: Mapping[str, TensorSpec]) -> Layout:
    key_map = dict(rename_keys(tensors, RULES))
    refuse_leftovers(tensors, key_map, _DIFFUSERS_ONLY, "LTX")
    if "audio_time_embed.linear.weight" in tensors and not any(k.startswith("video_embeddings_connector.") for k in tensors):
        raise PlanError("this LTX-2 Diffusers transformer has no text connectors (Diffusers keeps them in the separate "
                        "'connectors' folder), and ComfyUI's model needs them. Load Lightricks' ComfyUI single-file "
                        "LTX-2 checkpoint instead.")
    # All remaining names are identical in both layouts (the upstream converters rename nothing
    # else), so they pass through; the renamed ones above are what stock detection keys on.
    return Layout(key_map, unmapped="keep", notes=["LTX Diffusers -> native rules."])


PLUGIN = Family(
    id="ltxv", label="LTX-Video",
    stock_classes=("LTXV*", "LTXAV*"),
    diffusers_classes=("LTXVideoTransformer3DModel", "LTX2VideoTransformer3DModel"),
    native_keys=("patchify_proj.weight", "adaln_single.emb.timestep_embedder.linear_1.bias"),
    diffusers_keys=("proj_in.weight", "time_embed.emb.timestep_embedder.linear_1.bias"),
    stock_diffusers="no",
    layout=layout, clip_type="LTXV",   # T5-XXL -> ltxv_te; Gemma 3/4 (+ connector file) -> ltxav_te
    # Every block Linear; Lightricks' own FP8/NVFP4 LTX-2.3 releases keep the first and last two
    # of the 48 blocks, and the INT8 config repeats that. The LTXV 2B config has no excludes, so
    # for it blocks 0 and 1 are kept needlessly (20 of 280 layers).
    recipe=Recipe(include=("transformer_blocks.*",),
                  keep=tuple(f"transformer_blocks.{i}.*" for i in (0, 1, 46, 47)),
                  origin="Comfy-Org/comfy-quants ltx2_int8_tensorwise.yaml (same 1496 layers as the published "
                         "LTX-2.3 int8-tensorwise file)"),
    text_encoders="T5-XXL (Gemma 3 for LTX-2)", vae="LTX VAE (inside the checkpoint)",
)
