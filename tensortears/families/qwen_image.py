from ..rules import identity
from ..core.recipe import Recipe
from ._base import Family

PLUGIN = Family(
    id="qwen_image", label="Qwen-Image",
    stock_classes=("QwenImage",),          # exact: Qwen-Image 2.1 is another architecture (qwen_image21.py)
    diffusers_classes=("QwenImageTransformer2DModel",),
    native_keys=("txt_norm.weight", "transformer_blocks.0.attn.add_q_proj.weight", "img_in.weight"),
    diffusers_keys=("txt_norm.weight", "transformer_blocks.0.attn.add_q_proj.weight", "img_in.weight"),
    stock_diffusers="same",
    layout=identity, clip_type="QWEN_IMAGE",
    text_encoders="Qwen2.5-VL 7B", vae="Qwen-Image VAE",
    recipe=Recipe(
        include=("transformer_blocks.*.attn.to_*", "transformer_blocks.*.attn.add_*_proj",
                 "transformer_blocks.*.img_mlp.*", "transformer_blocks.*.txt_mlp.*",
                 "transformer_blocks.*.img_mod.1", "transformer_blocks.*.txt_mod.1"),
        keep=("transformer_blocks.0.img_mod.1", "*.norm*", "*txt_norm*", "*norm_out*", "*proj_out*"),
        origin="Comfy-Org/comfy-quants qwen_image_2512_int8_tensorwise.yaml"),
)
