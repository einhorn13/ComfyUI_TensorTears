from ._base import Family

# One stock architecture ("hunyuan_video" in comfy/model_detection.py) carries three model lines; the keys
# below are the ones stock detection itself reads to tell them apart. More probes win in family_by_keys,
# so 1.5 (4) and HunyuanImage 2.1 (3) are tried before the classic model (2).
_CORE = ("img_in.proj.weight", "double_blocks.0.img_attn.qkv.weight")

# No recipe: no published INT8 file or comfy-quants config was found to read one from (2026-12).
PLUGIN = [Family(
    id="hunyuan_video", label="HunyuanVideo",
    stock_classes=("HunyuanVideo*",),
    diffusers_classes=("HunyuanVideoTransformer3DModel",),
    native_keys=_CORE,
    diffusers_keys=("x_embedder.proj.weight", "transformer_blocks.0.attn.add_q_proj.weight", "context_embedder.proj_in.weight"),
    stock_diffusers="no", clip_type="HUNYUAN_VIDEO",
    text_encoders="CLIP-L + LLaVA-LLaMA3", vae="HunyuanVideo VAE",
), Family(   # its own family because the text encoders need another CLIP type
    id="hunyuan_video15", label="HunyuanVideo 1.5",
    stock_classes=("HunyuanVideo15*",),
    diffusers_classes=("HunyuanVideo15Transformer3DModel",),
    native_keys=_CORE + ("txt_in.individual_token_refiner.blocks.0.norm1.weight", "cond_type_embedding.weight"),
    stock_diffusers="no", clip_type="HUNYUAN_VIDEO_15",
    text_encoders="Qwen2.5-VL 7B + ByT5", vae="HunyuanVideo 1.5 VAE",
), Family(   # stock HunyuanImage21 and HunyuanImage21Refiner
    id="hunyuan_image21", label="HunyuanImage 2.1",
    stock_classes=("HunyuanImage21*",),
    diffusers_classes=("HunyuanImageTransformer2DModel",),
    native_keys=_CORE + ("byt5_in.fc1.weight",),      # the refiner has no ByT5 input: recognised by class only
    stock_diffusers="no", clip_type="HUNYUAN_IMAGE",
    text_encoders="Qwen2.5-VL 7B + ByT5", vae="HunyuanImage 2.1 VAE",
)]
