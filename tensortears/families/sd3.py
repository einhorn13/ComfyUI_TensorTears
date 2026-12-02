from ..rules import count_blocks, stock_map
from ._base import Family


def _config(tensors):
    return {"depth": tensors["pos_embed.proj.weight"].shape[0] // 64,
            "num_blocks": count_blocks(tensors, "transformer_blocks.{}.")}


PLUGIN = Family(
    id="sd3", label="Stable Diffusion 3",
    stock_classes=("SD3*",),
    diffusers_classes=("SD3Transformer2DModel",),
    native_keys=("joint_blocks.0.context_block.attn.qkv.weight", "x_embedder.proj.weight"),
    diffusers_keys=("transformer_blocks.0.attn.add_q_proj.weight", "pos_embed.proj.weight"),
    stock_diffusers="converts",
    # ComfyUI's own map, but run through the checked planner: the stock applier leaves a fused
    # QKV partly uninitialised when one of its parts is absent.
    layout=stock_map("mmdit_to_diffusers", _config,
                     note="SD3 rules are ComfyUI's own map; not yet round-tripped on real weights by TensorTears."),
    clip_type="SD3",   # no recipe: the published SD3.5 FP8 files quantize every Linear, embedders included
    text_encoders="CLIP-L + CLIP-G + T5-XXL", vae="SD3 VAE (16 channels)",
)
