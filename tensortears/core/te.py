"""Text encoders: which ones the stock loaders reopen quantized, and which of their layers to quantize.

Checked against ComfyUI v0.46 (comfy/sd.py `load_text_encoder_state_dicts`, sd1_clip.SDClipModel):
a text-encoder file whose layers carry `comfy_quant` markers is built with MixedPrecisionOps only
where the loader hands `quantization_metadata` to the encoder. That happens for every encoder
detected through `llama_detect` (Qwen 2.5/3/3.5/3-VL, Gemma 2/3/4, Llama 3, Mistral, GPT-OSS),
`t5xxl_detect` (T5-XXL, UMT5-XXL, old T5-XXL) and for Ming-Image. CLIP-L/G/H, T5-XL, T5-Base,
ByT5, T5Gemma and Jina-CLIP get no metadata: an int8 weight would load as a plain tensor. A text
encoder inside a full checkpoint never gets it either, so only standalone encoder files are quantized.
Stock text encoders run quantized layers dequantized (full_precision_mm): the gain is memory, not speed.
"""
from __future__ import annotations

import fnmatch
import re
from dataclasses import replace

from .plan import Plan, PlanError, plan_precision
from .recipe import Recipe

# stock TEModel names (comfy.sd.TEModel) whose loader passes the quantization metadata on
STOCK_QUANT = frozenset({
    "T5_XXL", "T5_XXL_OLD",
    "LLAMA3_8", "GEMMA_2_2B", "GEMMA_3_4B", "GEMMA_3_4B_VISION", "GEMMA_3_12B",
    "GEMMA_4_E2B", "GEMMA_4_E4B", "GEMMA_4_12B", "GEMMA_4_31B",
    "QWEN25_3B", "QWEN25_7B", "QWEN3_06B", "QWEN3_2B", "QWEN3_4B", "QWEN3_8B",
    "QWEN35_08B", "QWEN35_2B", "QWEN35_4B", "QWEN35_9B", "QWEN35_27B",
    "QWEN3VL_2B", "QWEN3VL_4B", "QWEN3VL_8B", "QWEN3VL_32B", "WEVISONE_2B", "WEVISONE_4B",
    "MISTRAL3_24B", "MISTRAL3_24B_PRUNED_FLUX2", "MINISTRAL_3_3B", "GPT_OSS_20B", "MING_IMAGE",
})

# Linear projections inside the transformer blocks. Embeddings (token, position, T5 relative
# attention bias), norms, the LM head, MTP heads, vision towers and connectors stay in full
# precision, as in Comfy-Org's fp8_scaled Qwen3-VL and the community INT8 ConvRot Qwen3.5 files.
# plan_te also keeps the final block of each stack (see last_blocks).
RECIPE = Recipe(
    include=("*layers.*.self_attn.q_proj", "*layers.*.self_attn.k_proj", "*layers.*.self_attn.v_proj",
             "*layers.*.self_attn.o_proj", "*layers.*.mlp.gate_proj", "*layers.*.mlp.up_proj",
             "*layers.*.mlp.down_proj", "*layers.*.linear_attn.in_proj_qkv", "*layers.*.linear_attn.in_proj_z",
             "*layers.*.linear_attn.out_proj",                                  # Qwen3.5 linear attention
             "encoder.block.*.layer.*.SelfAttention.[qkvo]", "encoder.block.*.layer.*.DenseReluDense.w*"),  # T5
    keep=("*visual*", "*vision*", "*embed*", "*norm*", "*lm_head*", "*mtp*", "*audio*", "*projector*",
          "*relative_attention_bias*"),
    min_dim=256,
    origin="text-encoder rule (attention and MLP projections in the blocks; embeddings, norms, "
           "LM head and vision tower stay)",
)

CODECS = ("int8_convrot", "fp8_scaled")     # formats a stock text encoder runs (dequantized)
DEFAULT_CODEC = "int8_convrot"

_NICE = {"CLIP_L": "CLIP-L", "CLIP_G": "CLIP-G", "CLIP_H": "CLIP-H", "T5_XL": "T5-XL", "T5_BASE": "T5-Base",
         "BYT5_SMALL_GLYPH": "ByT5", "T5_GEMMA": "T5Gemma", "JINA_CLIP_2": "Jina-CLIP"}


def codec_for(fmt: str) -> str:
    """The codec a text encoder gets for the node's format: grouped 4/6-bit and the per-layer
    fit are tuned for diffusion models, a text encoder takes INT8 ConvRot instead."""
    return fmt if fmt in CODECS else DEFAULT_CODEC


def refusal(te_model: str | None) -> str | None:
    """Why this encoder stays in full precision, or None when the stock loader reopens it quantized."""
    if te_model is None:
        return ("stock ComfyUI does not recognize this text encoder, so it cannot tell whether "
                "'Load CLIP' would reopen it quantized")
    if te_model not in STOCK_QUANT:
        return f"stock 'Load CLIP' opens {_NICE.get(te_model, te_model)} only in full precision"
    return None


_BLOCK = re.compile(r"^(?P<c>(?:.*\.)?(?:layers|block))\.(?P<i>\d+)\.")


def last_blocks(keys) -> tuple[str, ...]:
    """Globs for the final block of each block stack the recipe would touch.

    The final block writes straight into the conditioning. On a real Qwen3-0.6B its MLP input
    projections under INT8 dropped the encoded prompt to cos 0.956 (the first token, whose
    activation is huge, to 0.16); with that block kept it was 0.999. FP8 did not show it.
    """
    last: dict[str, int] = {}
    for key in keys:
        m = _BLOCK.match(key)
        if m and not any(fnmatch.fnmatchcase(key, p) for p in RECIPE.keep):
            last[m["c"]] = max(last.get(m["c"], -1), int(m["i"]))
    return tuple(f"{c}.{i}.*" for c, i in sorted(last.items()))


def plan_te(plan: Plan, te_model: str | None, codec, keep: tuple[str, ...] = ()) -> Plan:
    """Quantize one standalone text-encoder file. PlanError when the stock loader could not open the result."""
    why = refusal(te_model)
    if why:
        raise PlanError(why)
    final = last_blocks(j.dest for j in plan.jobs)
    recipe = RECIPE.with_keep(keep)
    recipe = replace(recipe, keep=recipe.keep + final,
                     origin=recipe.origin + (f"; final block {', '.join(g[:-2] for g in final)} kept" if final else ""))
    return plan_precision(plan, recipe, codec)
