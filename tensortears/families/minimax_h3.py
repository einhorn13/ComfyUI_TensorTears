from ..core.recipe import Recipe
from ._base import Family

PLUGIN = Family(
    id="minimax_h3", label="MiniMax H3",
    stock_classes=("MiniMaxH3*",),
    native_keys=("video_patch_proj.weight", "condition_proj.weight"),   # as comfy/model_detection.py
    stock_diffusers="no", clip_type="MINIMAX",   # Qwen3-VL 32B -> minimax.te; the 4B image encoder needs MINIMAX
    recipe=Recipe(include=("blocks.*.attn.out_proj", "blocks.*.attn.qkv_proj", "blocks.*.mlp.fc1", "blocks.*.mlp.fc2"),
                  origin="layer set read from the published minimax_h3 *_pruned_int8_convrot files"),
)
