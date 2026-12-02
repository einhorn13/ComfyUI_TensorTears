from ..core.recipe import Recipe
from ._base import Family

# Detection keys: comfy/model_detection.py ("Ideogram 4"); modules: comfy/ldm/ideogram4/model.py.
PLUGIN = Family(
    id="ideogram4", label="Ideogram 4",
    stock_classes=("Ideogram4",),
    native_keys=("embed_image_indicator.weight", "input_proj.weight"),
    stock_diffusers="no",
    clip_type="IDEOGRAM4", text_encoders="Qwen3-VL 8B", vae="FLUX.2 VAE",
    # unlike most families the published files also quantize the adaLN modulation and the final
    # layer; input/conditioning projections and the time embedding stay
    recipe=Recipe(include=("layers.*.adaln_modulation", "layers.*.attention.*", "layers.*.feed_forward.*",
                           "final_layer.adaln_modulation", "final_layer.linear"),
                  origin="layer set read from the published ideogram4 int8 ConvRot files"),
)
