"""Grouped 4- and 6-bit weights, 8-bit activations (`asym_w4a8_int8`, `w6a8_int8`), as stock ComfyUI runs them.

Storage per Linear (QUANTIZATION.md, verified against comfy_kitchen AsymW4A8Int8Layout):
codes packed into int8 [N, K*bits/8], FP8 E4M3 per-group scale `weight_s_rel` [N, K/16],
FP32 per-row scale `weight_s_channel` [N], and for 4 bits a FP32 16-entry `weight_codebook`
(6 bits are uniform, no codebook). Both widths share the layout class and kernels.
The weight is always stored ConvRot-rotated with group 256: the spec allows any power of four
dividing K, but kitchen's CUDA kernels (quantize and forward) only support 256 (checked on GPU).
That also covers kitchen's K alignment (16 at 4 bits, 32 at 6 bits).
Weights are exported symmetric because the stock loader ignores kitchen's `weight_correction`.
A layer whose K the format cannot hold is stored as INT8 (ConvRot) instead, and the report says so.
"""
from dataclasses import dataclass

from ._base import FLOAT_SOURCES, Codec, LayerPlan, Refusal, marker_bytes
from .int8_convrot import PLUGIN as INT8

GROUP = 16          # scale group; the fast CUDA path needs 16 (comfy_kitchen optimize_for_gemv)
ROT = 256           # the only rotation group kitchen's CUDA kernels run


@dataclass
class GroupedInt8(Codec):
    bits: int = 4
    codebook: bool = True

    def plan(self, dtype, shape, recipe):
        if dtype not in FLOAT_SOURCES:
            return Refusal(f"source dtype {dtype} is not full precision")
        if len(shape) != 2:
            return Refusal("not a Linear weight")
        n, k = shape
        rot = ROT if k % ROT == 0 and ROT in recipe.groupsizes else None
        if not rot:
            fb = INT8.plan(dtype, shape, recipe)
            reason = f"in_features not divisible by {ROT}" if k % ROT else "rotation off"
            return LayerPlan({**fb.opts, "int8": True}, fb.outputs, fb.marker, f"INT8 fallback ({reason}), {fb.tag}")
        marker = {"format": self.quant_format, "group_size": GROUP, "convrot_groupsize": rot}
        outputs = (("weight", "I8", (n, k * self.bits // 8)), ("weight_s_rel", "F8_E4M3", (n, k // GROUP)),
                   ("weight_s_channel", "F32", (n,)))
        if self.codebook:
            outputs += (("weight_codebook", "F32", (1 << self.bits,)),)
        outputs += (("comfy_quant", "U8", (len(marker_bytes(marker)),)),)
        return LayerPlan({"group": rot}, outputs, marker, self.label)

    def encode(self, weight, plan):
        if plan.opts.get("int8"):
            return INT8.encode(weight, plan)
        from ..compat import comfy as stock
        entries, err = stock.quantize("AsymW4A8Int8Layout", weight, group_size=GROUP,
                                      convrot_groupsize=plan.opts["group"], symmetric=True,
                                      codebook=self.codebook, bits=self.bits)
        entries["comfy_quant"] = self._marker_tensor(plan)
        return entries, err


# min_comfyui: the formats are in QUANT_ALGOS of 0.46 (checked); older releases not verified.
_NEEDS = "An NVIDIA GPU from RTX 30-series up for the fast kernel; other devices run it dequantized."
PLUGIN = [
    GroupedInt8(id="w4a8", label="W4A8", file_tag="w4a8", min_comfyui="0.46", needs=_NEEDS,
                quant_format="asym_w4a8_int8", max_error=0.10, safer="w6a8"),
    GroupedInt8(id="w6a8", label="W6A8", file_tag="w6a8", min_comfyui="0.46", needs=_NEEDS,
                quant_format="w6a8_int8", max_error=0.05, safer="int8_convrot", bits=6, codebook=False),
]
