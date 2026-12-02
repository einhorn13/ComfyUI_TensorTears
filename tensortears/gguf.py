"""GGUF as a conversion source: read tensors by offset and dequantize them to torch.

Container layout: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md (parsed in core/containers.py).
Block layouts follow the published GGML type descriptions (ggml docs/gguf.md "GGML types", the block struct
definitions in ggml-common.h and the llama.cpp wiki "Tensor Encoding Schemes"); written from those descriptions,
vectorized over all blocks of a tensor at once. All multi-byte fields are little-endian.

  Q8_0  32 el: f16 d, i8 q[32]                         y = d*q
  Q4_0  32 el: f16 d, u8 qs[16]                        y = d*(q-8),   q = low nibbles (el 0-15), high (16-31)
  Q4_1  32 el: f16 d, f16 m, u8 qs[16]                 y = d*q + m
  Q5_0  32 el: f16 d, u32 qh, u8 qs[16]                y = d*(q-16),  q = nibble | bit i of qh << 4
  Q5_1  32 el: f16 d, f16 m, u32 qh, u8 qs[16]         y = d*q + m
  Q4_K 256 el: f16 d, f16 dmin, u8 scales[12] (8 x 6-bit scale/min), u8 qs[128]
               y = d*sc[s]*q - dmin*mn[s] for sub-block s of 32; chunk j of 64 = low nibbles (s=2j), high (s=2j+1)
  Q5_K 256 el: as Q4_K plus u8 qh[32] between scales and qs; bit s of qh[l] is the 5th bit of element l in sub-block s
  Q6_K 256 el: u8 ql[128], u8 qh[64], i8 scales[16], f16 d    y = d*scales[e//16]*(q-32), 6-bit q from ql + 2 bits of qh
"""
from __future__ import annotations

from dataclasses import replace
from typing import Callable

import torch

from .core.containers import GGML_BLOCKS, ContainerError, read_gguf_native
from .core.state import DTYPE_SIZES, ERROR, Component, Issue, QuantSummary, TensorSpec


def _f16(b: torch.Tensor, at: int) -> torch.Tensor:
    return b[:, at:at + 2].contiguous().view(torch.float16).float()           # (n, 1)


def _nibbles(qs: torch.Tensor) -> torch.Tensor:
    """(..., k) bytes -> (..., 2k): all low nibbles, then all high nibbles."""
    return torch.cat([qs & 0xF, qs >> 4], -1)


def _bits(b: torch.Tensor) -> torch.Tensor:
    """(n, k) bytes -> (n, 8k) bits, little-endian bit order (bit i of the u32/byte string)."""
    shifts = torch.arange(8, dtype=torch.uint8)
    return ((b.unsqueeze(-1) >> shifts) & 1).flatten(1)


def _q8_0(b):
    return _f16(b, 0) * b[:, 2:34].contiguous().view(torch.int8).float()


def _q4_0(b):
    return _f16(b, 0) * (_nibbles(b[:, 2:18]).float() - 8)


def _q4_1(b):
    return _f16(b, 0) * _nibbles(b[:, 4:20]).float() + _f16(b, 2)


def _q5_0(b):
    q = _nibbles(b[:, 6:22]) | (_bits(b[:, 2:6]) << 4)
    return _f16(b, 0) * (q.float() - 16)


def _q5_1(b):
    q = _nibbles(b[:, 8:24]) | (_bits(b[:, 4:8]) << 4)
    return _f16(b, 0) * q.float() + _f16(b, 2)


def _k_scales(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """12 bytes -> 8 six-bit scales and 8 six-bit mins (sub-blocks 0-3 in the low 6 bits of bytes 0-7,
    sub-blocks 4-7 split as low nibble/high nibble of bytes 8-11 plus the top 2 bits of bytes 0-7)."""
    sc = torch.cat([s[:, 0:4] & 63, (s[:, 8:12] & 0xF) | ((s[:, 0:4] >> 6) << 4)], 1)
    mn = torch.cat([s[:, 4:8] & 63, (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)], 1)
    return sc.float().unsqueeze(-1), mn.float().unsqueeze(-1)                 # (n, 8, 1)


def _k_low4(qs: torch.Tensor) -> torch.Tensor:
    """128 bytes -> (n, 8, 32): chunk j of 32 bytes gives sub-block 2j (low nibbles) and 2j+1 (high)."""
    return _nibbles(qs.reshape(-1, 4, 32)).reshape(-1, 8, 32)


def _q4_k(b):
    sc, mn = _k_scales(b[:, 4:16])
    y = _f16(b, 0).unsqueeze(-1) * sc * _k_low4(b[:, 16:144]).float() - _f16(b, 2).unsqueeze(-1) * mn
    return y.flatten(1)


def _q5_k(b):
    sc, mn = _k_scales(b[:, 4:16])
    high = (b[:, 16:48].unsqueeze(1) >> torch.arange(8, dtype=torch.uint8).view(1, 8, 1)) & 1
    q = _k_low4(b[:, 48:176]) | (high << 4)
    y = _f16(b, 0).unsqueeze(-1) * sc * q.float() - _f16(b, 2).unsqueeze(-1) * mn
    return y.flatten(1)


def _q6_k(b):
    ql = b[:, 0:128].reshape(-1, 2, 2, 32)                     # half, quarter-pair, 32
    low = torch.cat([ql & 0xF, ql >> 4], 2)                     # (n, 2, 4, 32): quarters 0..3 of each half
    qh = b[:, 128:192].reshape(-1, 2, 1, 32)
    high = (qh >> (2 * torch.arange(4, dtype=torch.uint8)).view(1, 1, 4, 1)) & 3
    q = (low | (high << 4)).float().reshape(-1, 16, 16) - 32
    sc = b[:, 192:208].contiguous().view(torch.int8).float().unsqueeze(-1)
    return (_f16(b, 208).unsqueeze(-1) * sc * q).flatten(1)


_DEQUANT: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "Q8_0": _q8_0, "Q4_0": _q4_0, "Q4_1": _q4_1, "Q5_0": _q5_0, "Q5_1": _q5_1,
    "Q4_K": _q4_k, "Q5_K": _q5_k, "Q6_K": _q6_k}
_RAW = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
SUPPORTED = tuple(_RAW) + tuple(_DEQUANT)


def dequantize(raw: bytes | bytearray | torch.Tensor, ggml_type: str, shape: tuple[int, ...]) -> torch.Tensor:
    """Decode one tensor's bytes. Plain types keep their dtype; quantized types return float32."""
    data = raw if isinstance(raw, torch.Tensor) else torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    if ggml_type in _RAW:
        return data.view(_RAW[ggml_type]).reshape(shape)
    fn = _DEQUANT.get(ggml_type)
    if fn is None:
        raise ContainerError(_unsupported(ggml_type))
    return fn(data.reshape(-1, GGML_BLOCKS[ggml_type][1])).reshape(shape)


def _unsupported(ggml_type: str) -> Issue:
    return Issue(ERROR, "gguf_type_unsupported", f"GGUF quantization {ggml_type} cannot be decoded here.",
                 "Download the Q8_0, F16 or BF16 GGUF build of this model, or the original safetensors.")


def open_gguf(path: str) -> tuple[dict[str, TensorSpec], Callable[[str], torch.Tensor]]:
    """Open a GGUF file lazily. Returns (specs, read): specs maps native ComfyUI keys to TensorSpecs whose
    `dtype` is the GGML type and `shape` the torch shape (writer's original shape when recorded);
    read(key) loads only that tensor's bytes and returns it decoded (float32 for quantized types)."""
    specs, _, issues = read_gguf_native(path)
    errors = [i for i in issues if i.severity == ERROR]
    if errors:
        raise ContainerError(errors[0])
    bad = sorted({s.dtype for s in specs.values() if s.dtype not in SUPPORTED})
    if bad:
        raise ContainerError(_unsupported(", ".join(bad)))

    def read(key: str) -> torch.Tensor:
        s = specs[key]
        if not s.nbytes:
            return torch.empty(s.shape, dtype=_RAW.get(s.dtype, torch.float32))
        buf = bytearray(s.nbytes)
        with open(s.file, "rb") as f:
            f.seek(s.start)
            if f.readinto(buf) != s.nbytes:
                raise ContainerError(Issue(ERROR, "truncated", f"GGUF tensor {s.key} is cut short.",
                                           "Download the file again."))
        return dequantize(torch.frombuffer(buf, dtype=torch.uint8), s.dtype, s.shape)

    return specs, read


def is_lossless(comp: Component) -> bool:
    """Every tensor of a probed GGUF component is stored as plain F32/F16/BF16."""
    return all(s.dtype in _RAW for s in comp.tensors.values())


def float_view(comp: Component) -> tuple[Component, Callable[[str], torch.Tensor]]:
    """A probed GGUF component as an ordinary float source for planning: quantized tensors read as BF16
    (decoded block by block, one tensor at a time), plain F32/F16/BF16 ones as stored. The view's specs have
    no file span (`file` is empty) - only the returned `read` can produce their data."""
    specs, read = open_gguf(comp.files[0])
    tensors: dict[str, TensorSpec] = {}
    for k, s in specs.items():
        code = s.dtype if s.dtype in _RAW else "BF16"
        tensors[k] = TensorSpec(k, code, s.shape, "", 0, s.numel * DTYPE_SIZES[code])
    q = QuantSummary(label=f"BF16 (decoded from {comp.quant.label})", stock_loadable=True)
    for s in tensors.values():
        q.dtype_bytes[s.dtype] = q.dtype_bytes.get(s.dtype, 0) + s.nbytes
    view = replace(comp, tensors=tensors, metadata={}, quant=q, issues=[])

    def read_float(key: str) -> torch.Tensor:
        t = read(key)
        return t if specs[key].dtype in _RAW else t.to(torch.bfloat16)

    return view, read_float
