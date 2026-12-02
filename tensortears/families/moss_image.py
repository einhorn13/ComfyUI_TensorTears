from ..core.recipe import Recipe
from ._base import Family

# Detection keys: comfy/model_detection.py ("MOSS-Image"); modules: comfy/ldm/moss_image/model.py.
PLUGIN = Family(
    id="moss_image", label="MOSS-Image",
    stock_classes=("MOSSImage",),
    native_keys=("shared_block_modulation.weight", "layers.0.proj.ffn_up_gate.weight"),
    stock_diffusers="no",
    clip_type="MOSS_IMAGE", text_encoders="Qwen3.5 9B", vae="FLUX.2 VAE",
    # every Linear of the main blocks (qkv, o, ffn_up_gate, ffn_down); the text embedder,
    # time embedding, modulations and the head stay
    recipe=Recipe(include=("layers.*.proj.*",),
                  origin="layer set read from the published moss_image_sft_int8_convrot file"),
)
