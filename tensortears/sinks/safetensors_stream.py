"""Write a safetensors file tensor by tensor, without ever holding the model in memory.

The plan fixes every output's dtype and shape before any weight is read, so the complete
header is written first and each tensor goes straight to its final offset. The file appears
under its real name only after it is complete (temp file, then atomic replace).
"""
from __future__ import annotations

import json
import os
import struct
import uuid

from ..core.metadata import clean
from ..core.plan import PlanError
from ..core.state import DTYPE_SIZES, TORCH_NAMES, TensorSpec, torch_dtype

SLICE = 8 << 20          # Windows' cache manager handles one huge WriteFile far slower than 8 MB pieces
READ_MAX = 1 << 30       # one raw read returns at most INT_MAX bytes on Windows; ask for less and loop


def _nbytes(dtype: str, shape) -> int:
    n = DTYPE_SIZES[dtype]
    for d in shape:
        n *= d
    return n


class SafetensorsStreamSink:
    def __init__(self, path: str, outputs: list[tuple[str, str, tuple[int, ...]]], metadata: dict[str, str] | None = None):
        self.path = path
        # private temp name: two processes writing the same target must not share a file
        self.tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
        # Same order the reference writer uses: widest elements first keeps every tensor aligned.
        ordered = sorted(outputs, key=lambda o: (-DTYPE_SIZES[o[1]], o[0]))
        header: dict[str, object] = {}
        # every written file passes here: an embedded workflow or prompt never travels into it
        metadata, self.removed = clean(metadata)
        if metadata:
            header["__metadata__"] = metadata
        self.slots: dict[str, tuple[int, int, str, tuple[int, ...]]] = {}
        pos = 0
        for key, dtype, shape in ordered:
            if key in self.slots:
                raise PlanError(f"Two outputs share the key '{key}'.")
            n = _nbytes(dtype, shape)
            header[key] = {"dtype": dtype, "shape": list(shape), "data_offsets": [pos, pos + n]}
            self.slots[key] = (pos, n, dtype, tuple(shape))
            pos += n
        raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
        raw += b" " * ((8 - len(raw) % 8) % 8)
        self.base = 8 + len(raw)
        self.total = self.base + pos
        self.written: set[str] = set()
        self._copy_buf: memoryview | None = None
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.f = open(self.tmp, "wb")
        try:
            self.f.write(struct.pack("<Q", len(raw)) + raw)
        except BaseException:
            self.abort()
            raise

    # -- tensors built in memory
    def put(self, key: str, tensor) -> None:
        import torch
        pos, n, dtype, shape = self._slot(key)
        if tuple(tensor.shape) != shape:
            raise PlanError(f"'{key}' is {list(tensor.shape)}, the file header promised {list(shape)}.")
        from ..core.execute import dtype_code
        # equal byte width is not enough: F16 bits read back as BF16 are different numbers
        if dtype_code(tensor) != dtype:
            raise PlanError(f"'{key}' is {tensor.dtype}, the file header promised {dtype}.")
        if n:
            data = tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)
            mv = memoryview(data.numpy())
            self.f.seek(self.base + pos)
            for o in range(0, n, SLICE):
                self.f.write(mv[o:o + SLICE])
        self.written.add(key)

    # -- tensors copied unchanged from a source file, never decoded
    def put_raw(self, key: str, spec: TensorSpec) -> None:
        pos, n, dtype, shape = self._slot(key)
        if spec.dtype != dtype or tuple(spec.shape) != shape or spec.nbytes != n:
            raise PlanError(f"'{key}' does not match its source tensor '{spec.key}'.")
        if self._copy_buf is None:
            self._copy_buf = memoryview(bytearray(SLICE))
        buf = self._copy_buf
        self.f.seek(self.base + pos)
        with open(spec.file, "rb", buffering=0) as src:
            src.seek(spec.start)
            left = n
            while left:
                got = src.readinto(buf[:min(SLICE, left)])
                if not got:
                    raise PlanError(f"Source file ended while copying '{spec.key}'.")
                self.f.write(buf[:got])
                left -= got
        self.written.add(key)

    def _slot(self, key: str):
        if key not in self.slots:
            raise PlanError(f"'{key}' was not in the plan.")
        if key in self.written:
            raise PlanError(f"'{key}' was written twice.")
        return self.slots[key]

    def finish(self) -> str:
        missing = set(self.slots) - self.written
        if missing:
            self.abort()
            raise PlanError(f"{len(missing)} planned tensors were never written: {sorted(missing)[:5]}")
        self.f.flush()
        os.fsync(self.f.fileno())
        size = self.f.seek(0, os.SEEK_END)
        self.f.close()
        if size != self.total:
            os.remove(self.tmp)
            raise PlanError(f"Written file is {size} bytes, expected {self.total}.")
        os.replace(self.tmp, self.path)
        return self.path

    def abort(self) -> None:
        try:
            self.f.close()
        finally:
            if os.path.exists(self.tmp):
                os.remove(self.tmp)


def read_tensor(spec: TensorSpec):
    """Read one source tensor with plain file I/O (no mmap, so no lingering file locks)."""
    import torch
    if spec.dtype not in TORCH_NAMES:
        raise PlanError(f"'{spec.key}' has dtype {spec.dtype}, which torch cannot read.")
    dt = torch_dtype(spec.dtype)
    n = spec.nbytes
    if not n:
        return torch.empty(spec.shape, dtype=dt)
    out = torch.empty(n, dtype=torch.uint8)            # no zero-fill: every byte is read below
    mv = memoryview(out.numpy())
    with open(spec.file, "rb", buffering=0) as f:
        f.seek(spec.start)
        got = 0
        while got < n:                                 # raw reads may return short (2 GB cap on Windows)
            k = f.readinto(mv[got:got + min(READ_MAX, n - got)])
            if not k:
                raise PlanError(f"Source file ended while reading '{spec.key}'.")
            got += k
    return out.view(dt).reshape(spec.shape)
