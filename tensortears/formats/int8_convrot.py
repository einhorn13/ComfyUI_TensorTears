"""Native INT8 with ConvRot rotation (`int8_tensorwise`), as stock ComfyUI >= 0.27 runs it.

Storage per Linear: int8 weight [N, K], fp32 per-row scale [N, 1], marker. The weight is
stored already rotated by a block Hadamard matrix; the kernel rotates activations to match.
The group size must be a power of four that divides K, so it is chosen per layer.
"""
from ._base import FLOAT_SOURCES, Codec, LayerPlan, Refusal, marker_bytes


class Int8ConvRot(Codec):
    def plan(self, dtype, shape, recipe):
        if dtype not in FLOAT_SOURCES:
            return Refusal(f"source dtype {dtype} is not full precision")
        if len(shape) != 2:
            return Refusal("not a Linear weight")
        n, k = shape
        group = next((g for g in recipe.groupsizes if k % g == 0), None)
        if group:
            marker = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group}
            tag = f"ConvRot group {group}"
        else:
            marker = {"format": "int8_tensorwise"}
            tag = "INT8 without rotation"
        outputs = (("weight", "I8", (n, k)), ("weight_scale", "F32", (n, 1)),
                   ("comfy_quant", "U8", (len(marker_bytes(marker)),)))
        return LayerPlan({"group": group}, outputs, marker, tag)

    def encode(self, weight, plan):
        from ..compat import comfy as stock
        group = plan.opts["group"]
        entries, err = stock.quantize("TensorWiseINT8Layout", weight, per_channel=True,
                                      convrot=bool(group), convrot_groupsize=group or 256)
        entries["comfy_quant"] = self._marker_tensor(plan)
        return entries, err


PLUGIN = Int8ConvRot(id="int8_convrot", label="INT8 ConvRot", file_tag="int8convrot", min_comfyui="0.27", quant_format="int8_tensorwise", max_error=0.03,
                     needs="An NVIDIA GPU from RTX 20-series up for the fast kernel; other devices run it dequantized.")
