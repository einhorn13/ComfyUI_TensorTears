from ..core.recipe import Recipe
from ._base import Family

PLUGIN = Family(
    id="chroma", label="Chroma",
    stock_classes=("Chroma*",),
    diffusers_classes=("ChromaTransformer2DModel",),
    native_keys=("distilled_guidance_layer.in_proj.weight", "double_blocks.0.img_attn.qkv.weight"),
    stock_diffusers="partial", clip_type="CHROMA",   # T5-XXL -> pixart_te
    text_encoders="T5-XXL", vae="FLUX VAE (ae.safetensors)",
    # every block Linear; the guidance MLP (distilled_guidance_layer), img_in, txt_in and the head stay
    recipe=Recipe(include=("double_blocks.*", "single_blocks.*"),
                  origin="layer set read from two published Chroma1-HD INT8 ConvRot files (Mykee, wingbrother)"),
)
