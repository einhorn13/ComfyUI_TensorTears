"""Data model shared by every stage: what a source is, without its weights."""
from __future__ import annotations

from dataclasses import dataclass, field

# safetensors dtype code -> bytes per element
DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8, "C64": 8,
}
# safetensors dtype code -> torch dtype name: the one table for both directions
TORCH_NAMES: dict[str, str] = {
    "F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16",
    "I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool",
    "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2", "F8_E8M0": "float8_e8m0fnu",
}


def torch_dtype(code: str):
    """torch dtype for a safetensors code; uint8 for codes (or FP8 on old torch) torch lacks."""
    import torch
    return getattr(torch, TORCH_NAMES.get(code, "uint8"), torch.uint8)

ERROR, WARNING, INFO = "error", "warning", "info"


@dataclass(frozen=True)
class TensorSpec:
    """One tensor as described by a file header. `start`/`end` are absolute file offsets."""
    key: str
    dtype: str
    shape: tuple[int, ...]
    file: str
    start: int
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.start

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


@dataclass(frozen=True)
class Issue:
    """A diagnosed problem. `action` tells the user what to do about it."""
    severity: str
    code: str
    message: str
    action: str = ""


@dataclass
class QuantSummary:
    """What the quantization markers and dtypes of a component say."""
    label: str = "unknown"                               # short human label, e.g. "INT8 ConvRot (mixed)"
    formats: dict[str, int] = field(default_factory=dict)  # marker format -> layer count
    dtype_bytes: dict[str, int] = field(default_factory=dict)  # dtype -> bytes of weight data
    convrot_groups: dict[int, int] = field(default_factory=dict)  # group size -> layer count
    stock_loadable: bool = True                          # stock ComfyUI can open this precision as-is


@dataclass
class Component:
    """A weight-bearing unit: a single file, or one sub-folder of a Diffusers pipeline."""
    name: str                                            # "model", "transformer", "text_encoder", ...
    files: list[str] = field(default_factory=list)
    tensors: dict[str, TensorSpec] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)
    config: dict = field(default_factory=dict)           # Diffusers config.json, if any
    role: str = "unknown"                                # diffusion_model | checkpoint | text_encoder | vae | lora | controlnet
    layout: str = "unknown"                              # native | diffusers | peft | kohya | ...
    family: str = "unknown"
    family_source: str = ""                              # how the family was decided
    variant: str = ""
    prefix: str = ""                                     # key prefix that wraps the diffusion model, if any
    quant: QuantSummary = field(default_factory=QuantSummary)
    issues: list[Issue] = field(default_factory=list)

    @property
    def size(self) -> int:
        return sum(t.nbytes for t in self.tensors.values())


@dataclass
class Probe:
    """Everything known about a source from headers and configs alone."""
    path: str
    container: str = "unknown"   # safetensors | diffusers | gguf | pickle | lfs_pointer | html | missing | unknown
    size: int = 0
    components: dict[str, Component] = field(default_factory=dict)
    pipeline_class: str = ""     # Diffusers model_index.json _class_name
    missing_components: list[str] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)

    @property
    def main(self) -> Component | None:
        """The component a user most likely means: the denoiser if present, else the only one."""
        for name in ("transformer", "unet", "model"):
            if name in self.components:
                return self.components[name]
        return next(iter(self.components.values()), None)

    def all_issues(self) -> list[Issue]:
        out = list(self.issues)
        for c in self.components.values():
            out.extend(c.issues)
        return out

    @property
    def ok(self) -> bool:
        return not any(i.severity == ERROR for i in self.all_issues())
