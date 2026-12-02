from ..rules import count_blocks, stock_map
from ..core.recipe import Recipe
from ._base import Family


def _config(tensors):
    return {"depth": count_blocks(tensors, "transformer_blocks.{}."),
            "depth_single_blocks": count_blocks(tensors, "single_transformer_blocks.{}."),
            "hidden_size": tensors["x_embedder.bias"].shape[0]}


PLUGIN = Family(
    id="flux1", label="FLUX.1",
    stock_classes=("Flux", "FluxSchnell", "FluxInpaint"),
    diffusers_classes=("FluxTransformer2DModel",),
    native_keys=("double_blocks.0.img_attn.qkv.weight", "img_in.weight", "vector_in.in_layer.weight"),
    diffusers_keys=("x_embedder.weight", "single_transformer_blocks.0.attn.to_q.weight",
                    "time_text_embed.text_embedder.linear_1.weight"),
    stock_diffusers="converts",
    layout=stock_map("flux_to_diffusers", _config), clip_type="FLUX",
    text_encoders="CLIP-L + T5-XXL", vae="FLUX VAE (ae.safetensors)",
    recipe=Recipe(include=("double_blocks.*", "single_blocks.*"),
                  origin="Comfy-Org/comfy-quants FLUX adapter: all block Linears; embedders and final layer stay"),
)
