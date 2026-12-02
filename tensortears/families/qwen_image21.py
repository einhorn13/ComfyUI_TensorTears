from __future__ import annotations

from typing import Mapping

from ..core.recipe import Recipe
from ..core.state import TensorSpec
from ..rules import Layout
from ._base import Family

# Qwen-Image 2.1 is a different architecture from Qwen-Image (single stream, SwiGLU, no biases):
# comfy/ldm/qwen_image21/model.py, detection keys from comfy/model_detection.py ("Qwen Image 2.1").
# The Diffusers folder (Qwen/Qwen-Image-2.1 transformer/, 297 tensors) uses the native names but
# keeps the SwiGLU gate and up projections apart; ComfyUI files (Comfy-Org/Qwen-Image-2.1, 265
# tensors) store them as one `gate_up` weight, gate rows first. Order confirmed by ComfyUI's LoRA
# map (comfy/lora.py) and diffusers' `convert_qwen_image21_transformer_checkpoint_to_diffusers`.
_COMMON = ("txt_in.text_norm.weight", "modulation.1.weight", "transformer_blocks.0.attn.norm_q.weight",
           "img_in.weight", "proj_out.weight")


def layout(tensors: Mapping[str, TensorSpec]) -> Layout:
    key_map: dict[str, object] = {}
    fused = 0
    for key, spec in tensors.items():
        if key.endswith((".img_mlp.gate_layer.weight", ".img_mlp.proj.weight")):
            stem = key.rsplit(".", 2)[0]
            gate, up = f"{stem}.gate_layer.weight", f"{stem}.proj.weight"
            if gate in tensors and up in tensors:     # half a pair stays unmapped, which the planner refuses
                rows = tensors[gate].shape[0]
                key_map[key] = (f"{stem}.gate_up.weight", (0, 0 if key == gate else rows, spec.shape[0]))
                fused += key == gate
        else:
            key_map[key] = key
    notes = [f"Qwen-Image 2.1: fused the SwiGLU gate and up projections of {fused} blocks into img_mlp.gate_up, "
             "as ComfyUI's own files store them."] if fused else []
    return Layout(key_map, notes=notes)


PLUGIN = Family(
    id="qwen_image21", label="Qwen-Image 2.1",
    stock_classes=("QwenImage21*",),
    diffusers_classes=("QwenImage21Transformer2DModel",),
    native_keys=_COMMON + ("transformer_blocks.0.img_mlp.gate_up.weight",),
    diffusers_keys=_COMMON + ("transformer_blocks.0.img_mlp.gate_layer.weight",),
    stock_diffusers="no",
    layout=layout, clip_type="QWEN_IMAGE",
    text_encoders="Qwen3-VL 8B", vae="Qwen-Image 2.1 VAE",
    recipe=Recipe(include=("transformer_blocks.*.attn.to_*", "transformer_blocks.*.img_mlp.*"),
                  origin="layer set read from the published qwen_image_2.1(_turbo)_int8_convrot files"),
)
