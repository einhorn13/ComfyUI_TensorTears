"""FP8 E4M3 with one scale per layer (`float8_e4m3fn`), the format behind "fp8 scaled" files."""
from ._base import FLOAT_SOURCES, Codec, LayerPlan, Refusal, marker_bytes


class Fp8Scaled(Codec):
    def plan(self, dtype, shape, recipe):
        if dtype not in FLOAT_SOURCES:
            return Refusal(f"source dtype {dtype} is not full precision")
        if len(shape) != 2:
            return Refusal("not a Linear weight")
        marker = {"format": "float8_e4m3fn"}
        outputs = (("weight", "F8_E4M3", tuple(shape)), ("weight_scale", "F32", ()),
                   ("comfy_quant", "U8", (len(marker_bytes(marker)),)))
        return LayerPlan({}, outputs, marker, "FP8 scaled")

    def encode(self, weight, plan):
        from ..compat import comfy as stock
        entries, err = stock.quantize("TensorCoreFP8E4M3Layout", weight, scale="recalculate")
        entries["comfy_quant"] = self._marker_tensor(plan)
        return entries, err


PLUGIN = Fp8Scaled(id="fp8_scaled", label="FP8 scaled", file_tag="fp8scaled", min_comfyui="0.3",
                    quant_format="float8_e4m3fn", max_error=0.05)
