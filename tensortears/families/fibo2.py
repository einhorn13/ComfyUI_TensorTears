from ..core.recipe import Recipe
from ._base import Family

# Detection keys: comfy/model_detection.py ("Fibo 2.0 (repacked)"); modules: comfy/ldm/fibo2/model.py.
PLUGIN = Family(
    id="fibo2", label="Fibo 2.0",
    stock_classes=("Fibo2",),
    native_keys=("perceiver.latent_queries", "layers.0.attention.qkv.weight", "final_layer.linear.weight"),
    stock_diffusers="no",
    clip_type="FIBO2", text_encoders="Qwen3-VL 4B", vae="FLUX.2 VAE",
    # attention and feed-forward Linears of the main, refiner and perceiver blocks;
    # adaLN modulation, embedders and the final layer stay
    recipe=Recipe(include=("layers.*.attention.*", "layers.*.feed_forward.*", "layers.*.cross_attention.*",
                           "noise_refiner.*.attention.*", "noise_refiner.*.feed_forward.*",
                           "perceiver.layers.*.self_attention.*", "perceiver.layers.*.cross_attention.*",
                           "perceiver.layers.*.ffn.*"),
                  origin="layer set read from the published fibo2_dev / fibo2_edit_turbo int8_convrot files"),
)
