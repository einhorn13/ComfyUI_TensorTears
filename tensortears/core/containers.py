"""Header-only readers. Nothing here loads tensor data or imports torch."""
from __future__ import annotations

import json
import os
import re
import struct
import zipfile

from .state import DTYPE_SIZES, ERROR, INFO, WARNING, Issue, TensorSpec

MAX_HEADER = 100 * 1024 * 1024          # safetensors spec limit
LFS_MAGIC = b"version https://git-lfs.github.com/spec/v1"


class ContainerError(Exception):
    """A file that cannot be read as the container it claims to be. Carries a diagnosis."""

    def __init__(self, issue: Issue):
        super().__init__(issue.message)
        self.issue = issue


def sniff(path: str) -> tuple[str, Issue | None]:
    """Decide what a path is from its first bytes. Returns (container, issue-or-None)."""
    if not os.path.exists(path):
        return "missing", Issue(ERROR, "missing", f"Path does not exist: {path}",
                                "Check the path, or refresh the node list if the file was moved.")
    if os.path.isdir(path):
        if os.path.isfile(os.path.join(path, "model_index.json")):
            return "diffusers", None
        if any(os.path.isfile(os.path.join(path, n)) for n in ("config.json",)) and _weight_files(path):
            return "diffusers_component", None
        return "unknown", Issue(ERROR, "not_a_model_dir", "Folder has no model_index.json and no component config.",
                                "Point at the folder that contains model_index.json.")
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(1024)
    if size == 0:
        return "unknown", Issue(ERROR, "empty_file", "File is empty (0 bytes).", "Download the file again.")
    if head.startswith(LFS_MAGIC):
        real = _lfs_size(head)
        extra = f" The real file is {_gb(real)}." if real else ""
        return "lfs_pointer", Issue(
            ERROR, "lfs_pointer", "This is a Git LFS pointer, not the model itself." + extra,
            "Run `git lfs pull` in the repository, or download the file directly from the model page.")
    stripped = head.lstrip()
    low = stripped[:64].lower()
    if low.startswith((b"<!doctype", b"<html", b"<?xml")) or (size < 4096 and stripped.startswith(b'{"error"')):
        return "html", Issue(ERROR, "html_page", "This is a web page or an error response saved under a model name.",
                             "The download failed (login required, gated model or 404). Download the file again.")
    if head.startswith(b"GGUF"):
        return "gguf", None
    if head.startswith(b"PK\x03\x04"):
        return "pickle", None
    if head[:1] == b"\x80" and head[1:2] in (b"\x02", b"\x03", b"\x04", b"\x05"):
        return "pickle", None
    if len(head) >= 9:
        n = struct.unpack("<Q", head[:8])[0]
        if n <= MAX_HEADER and head[8:9] == b"{":
            return "safetensors", None
    return "unknown", Issue(ERROR, "unknown_container", "File is not safetensors, GGUF or a torch checkpoint.",
                            "Check where the file came from; it may be corrupted or a different kind of file.")


def read_safetensors(path: str) -> tuple[dict[str, TensorSpec], dict[str, str], list[Issue]]:
    """Parse a safetensors header and check everything the header alone can prove."""
    issues: list[Issue] = []
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ContainerError(Issue(ERROR, "truncated_header", "File is shorter than a safetensors header.",
                                       "Download the file again."))
        n = struct.unpack("<Q", raw)[0]
        if n > MAX_HEADER or 8 + n > size:
            raise ContainerError(Issue(
                ERROR, "header_too_large",
                f"Header length field says {n} bytes, which is impossible for a {_gb(size)} file "
                "(this is what loaders report as HeaderTooLarge).",
                "The file is not safetensors or its start is damaged. Download it again."))
        try:
            header = json.loads(f.read(n).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ContainerError(Issue(ERROR, "bad_header_json", f"Header is not valid JSON: {e}",
                                       "Download the file again.")) from e
    if not isinstance(header, dict):
        raise ContainerError(Issue(ERROR, "bad_header_json", "Header is not a JSON object.", "Download the file again."))

    base = 8 + n
    data_size = size - base
    metadata = header.pop("__metadata__", None) or {}
    odd_meta = isinstance(metadata, dict) and any(not isinstance(v, str) for v in metadata.values())
    metadata = {str(k): str(v) for k, v in metadata.items()} if isinstance(metadata, dict) else {}
    if odd_meta:
        issues.append(Issue(WARNING, "metadata_not_strings",
                            "The file's metadata holds values that are not text. The safetensors library refuses "
                            "such a file; ComfyUI opens it only with Dynamic VRAM enabled.",
                            "Re-save the file if a loader rejects it."))

    tensors: dict[str, TensorSpec] = {}
    spans: list[tuple[int, int, str]] = []
    max_end = 0
    bad = 0
    for key, info in header.items():
        try:
            dtype = info["dtype"]
            shape = tuple(int(d) for d in info["shape"])
            start, end = (int(x) for x in info["data_offsets"])
        except (KeyError, TypeError, ValueError):
            bad += 1
            continue
        itemsize = DTYPE_SIZES.get(dtype)
        numel = 1
        for d in shape:
            numel *= d
        if itemsize is None:
            issues.append(Issue(WARNING, "unknown_dtype", f"Tensor {key} has unknown dtype {dtype}."))
        elif numel * itemsize != end - start:
            issues.append(Issue(ERROR, "size_mismatch",
                                f"Tensor {key}: shape {list(shape)} of {dtype} needs {numel * itemsize} bytes, "
                                f"header gives {end - start}.", "The file is damaged. Download it again."))
        if not (0 <= start <= end):
            issues.append(Issue(ERROR, "bad_offsets", f"Tensor {key} has invalid offsets [{start}, {end}).",
                                "The file is damaged. Download it again."))
        max_end = max(max_end, end)
        spans.append((start, end, key))
        tensors[key] = TensorSpec(key, dtype, shape, path, base + start, base + end)
    if bad:
        issues.append(Issue(ERROR, "bad_entries", f"{bad} header entries are malformed.", "Download the file again."))

    if max_end > data_size:
        missing = max_end - data_size
        cut = sum(1 for s, e, _ in spans if e > data_size)
        issues.append(Issue(
            ERROR, "truncated",
            f"File is truncated: {_gb(missing)} missing at the end, {cut} of {len(spans)} tensors incomplete "
            "(loaders report this as MetadataIncompleteBuffer).",
            "The download or copy was interrupted. Download the file again and compare its size with the source."))
    elif max_end < data_size:
        issues.append(Issue(
            WARNING, "trailing_bytes",
            f"{data_size - max_end} extra bytes after the last tensor. Strict readers reject this with "
            "MetadataIncompleteBuffer; ComfyUI's default reader accepts it.",
            "Re-save the file to drop the trailing bytes if another tool refuses it."))

    spans.sort()
    pos, holes, overlaps = 0, 0, 0
    for start, end, _ in spans:
        if start > pos:
            holes += 1
        elif start < pos:
            overlaps += 1
        pos = max(pos, end)
    if overlaps:
        issues.append(Issue(ERROR, "overlap", f"{overlaps} tensors overlap in the data section.",
                            "The header is damaged. Download the file again."))
    if holes:
        issues.append(Issue(WARNING, "holes",
                            f"{holes} gaps between tensors in the data section. The safetensors library refuses "
                            "such a file ('invalid offset'); ComfyUI opens it only with Dynamic VRAM enabled.",
                            "Re-save the file if a loader rejects it."))
    return tensors, metadata, issues


# ---------------------------------------------------------------- GGUF

_GGUF_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
              11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
              18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8",
              25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16"}


def read_gguf_specs(path: str) -> tuple[dict[str, TensorSpec], dict[str, object], list[Issue]]:
    """GGUF tensor infos as TensorSpecs with absolute byte spans. `dtype` is the GGML type name
    ("Q8_0", "F16", ...); `shape` is the torch-order stored shape. Byte sizes come from GGML_BLOCKS."""
    infos, kv, issues, data_start = _parse_gguf(path)
    size = os.path.getsize(path)
    specs: dict[str, TensorSpec] = {}
    cut = 0
    for name, gt, shape, rel in infos:
        numel = 1
        for d in shape:
            numel *= d
        block = GGML_BLOCKS.get(gt)
        nbytes = 0 if block is None or numel % block[0] else numel // block[0] * block[1]
        start = data_start + rel
        specs[name] = TensorSpec(name, gt, shape, path, start, start + nbytes)
        cut += start + nbytes > size
    if cut:
        issues.append(Issue(ERROR, "truncated", f"GGUF file is truncated: {cut} of {len(specs)} tensors incomplete.",
                            "The download or copy was interrupted. Download the file again."))
    return specs, kv, issues


GGUF_ORIG_SHAPE = "comfy.gguf.orig_shape."   # writers that reshape tensors store the torch shape here
GGUF_PREFIXES = ("model.diffusion_model.",)   # stripped so keys match native ComfyUI layout


def read_gguf_native(path: str) -> tuple[dict[str, TensorSpec], dict[str, object], list[Issue]]:
    """GGUF tensors under native ComfyUI keys: writer prefix stripped, torch shape (the writer's original
    shape when recorded), absolute byte span; `dtype` stays the GGML type. Damage becomes ERROR issues."""
    raw, kv, issues = read_gguf_specs(path)
    specs: dict[str, TensorSpec] = {}
    damaged: list[str] = []
    for name, s in raw.items():
        orig = kv.get(GGUF_ORIG_SHAPE + name)
        shape = tuple(int(d) for d in orig) if isinstance(orig, list) else s.shape
        if (s.dtype in GGML_BLOCKS and s.nbytes == 0 and s.numel) \
                or TensorSpec(name, "", shape, "", 0, 0).numel != s.numel:
            damaged.append(name)                   # partial blocks, or an original shape of another size
            continue
        key = next((name[len(p):] for p in GGUF_PREFIXES if name.startswith(p)), name)
        if key in specs:
            issues.append(Issue(ERROR, "duplicate_keys", f"GGUF stores '{key}' twice (with and without its prefix).",
                                "The file was written incorrectly. Download another build."))
        specs[key] = TensorSpec(key, s.dtype, shape, s.file, s.start, s.end)
    if damaged:
        issues.append(Issue(ERROR, "gguf_damaged", f"{len(damaged)} GGUF tensors do not fit their recorded type or "
                            f"shape: {', '.join(damaged[:3])}.", "Download the file again."))
    return specs, kv, issues


# GGML type -> (elements per block, bytes per block). Plain types are "blocks" of one element.
GGML_BLOCKS = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22),
               "Q5_1": (32, 24), "Q8_0": (32, 34), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210)}


def _parse_gguf(path: str):
    """GGUF container (https://github.com/ggml-org/ggml/blob/master/docs/gguf.md): magic, u32 version,
    u64 tensor count, u64 kv count, kv pairs, tensor infos (name, u32 n_dims, u64 dims[], u32 type,
    u64 offset relative to the data section), then the data section aligned to `general.alignment` (default 32).
    Returns ([(name, ggml_type, torch_shape, rel_offset)], kv, issues, absolute data start)."""
    issues: list[Issue] = []
    infos: list[tuple[str, str, tuple[int, ...], int]] = []
    with open(path, "rb") as f:
        def rd(fmt: str):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        size = os.path.getsize(path)

        def rstr() -> str:
            n = rd("<Q")
            if n > size:                       # a damaged length field must not turn into a huge read
                raise ContainerError(Issue(ERROR, "gguf_damaged", "GGUF header is damaged (impossible string length).",
                                           "Download the file again."))
            return f.read(n).decode("utf-8", "replace")

        def rval(t: int, keep: bool = True):
            if t in _GGUF_SCALAR:
                return rd(_GGUF_SCALAR[t])
            if t == 8:
                return rstr()
            if t == 9:
                et, cnt = rd("<I"), rd("<Q")
                if cnt > size:
                    raise ContainerError(Issue(ERROR, "gguf_damaged", "GGUF header is damaged (impossible array length).",
                                               "Download the file again."))
                items = [rval(et) for _ in range(cnt)]
                return items if cnt <= 64 else f"<array of {cnt}>"
            raise ContainerError(Issue(ERROR, "gguf_bad_type", f"Unknown GGUF value type {t}.", "Download the file again."))

        f.read(4)
        version, n_tensors, n_kv = rd("<I"), rd("<Q"), rd("<Q")
        if version not in (2, 3):
            issues.append(Issue(WARNING, "gguf_version", f"Unusual GGUF version {version}."))
        kv: dict[str, object] = {}
        try:
            for _ in range(n_kv):
                k = rstr()
                kv[k] = rval(rd("<I"))
            for _ in range(n_tensors):
                name = rstr()
                dims = tuple(rd("<Q") for _ in range(rd("<I")))
                gt = rd("<I")
                # GGUF stores dimensions reversed relative to torch
                infos.append((name, GGML_TYPES.get(gt, f"type{gt}"), tuple(reversed(dims)), rd("<Q")))
        except struct.error:
            issues.append(Issue(ERROR, "truncated", "GGUF header ends before all tensors are described.",
                                "Download the file again."))
        align = kv.get("general.alignment", 32)
        align = align if isinstance(align, int) and align > 0 else 32
        data_start = -(-f.tell() // align) * align
    return infos, kv, issues, data_start


# ---------------------------------------------------------------- torch pickle

def read_pickle_listing(path: str) -> tuple[list[str], list[Issue]]:
    """List a torch zip checkpoint without unpickling it."""
    issues = [Issue(INFO, "pickle", "Torch pickle checkpoint. Its keys cannot be listed without loading it.",
                    "Convert it to safetensors; pickle files can execute code when loaded.")]
    names: list[str] = []
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
        if not any(n.endswith("data.pkl") for n in names):
            issues.append(Issue(WARNING, "pickle_no_data", "Zip archive has no data.pkl; not a torch checkpoint."))
    return names, issues


# ---------------------------------------------------------------- Diffusers folders

WEIGHT_NAMES = ("diffusion_pytorch_model", "model", "pytorch_model")


def _weight_files(folder: str) -> list[str]:
    try:
        return sorted(n for n in os.listdir(folder)
                      if n.endswith((".safetensors", ".bin", ".pt")) and n.startswith(WEIGHT_NAMES))
    except OSError:
        return []


_INDEX = re.compile(r"\.safetensors\.index(?:\.([^.]+))?\.json$")
_SHARD = re.compile(r"-\d+-of-\d+$")


def _variant_of(name: str) -> str:
    """Variant tag of a Diffusers weight or index file name.

    diffusion_pytorch_model.safetensors                      -> ""
    diffusion_pytorch_model.fp16.safetensors                 -> "fp16"
    diffusion_pytorch_model-00001-of-00003.safetensors       -> ""
    diffusion_pytorch_model.fp16-00001-of-00003.safetensors  -> "fp16"
    diffusion_pytorch_model.safetensors.index.fp16.json      -> "fp16"
    """
    m = _INDEX.search(name)
    if m:
        return m.group(1) or ""
    stem = name.split(".safetensors")[0]
    parts = stem.split(".", 1)
    return _SHARD.sub("", parts[1]) if len(parts) > 1 else ""


def _is_shard(name: str) -> bool:
    return bool(re.search(r"-\d+-of-\d+", name))


def resolve_component_files(folder: str, variant: str | None = None) -> tuple[list[str], list[Issue], str]:
    """Pick the weight files of one Diffusers component folder. Returns (paths, issues, variant used).

    Among variants prefers the requested one, then the unsuffixed full-precision file, then
    whatever exists; within one variant a shard index wins over a single safetensors file.
    """
    issues: list[Issue] = []
    names = _weight_files(folder)
    all_names = set(os.listdir(folder)) if os.path.isdir(folder) else set()
    indexes = sorted(n for n in all_names if _INDEX.search(n) and n.startswith(WEIGHT_NAMES))

    def choose(cands: list[str]) -> str | None:
        if not cands:
            return None
        for want in ([variant] if variant else []) + [""]:
            hit = [c for c in cands if _variant_of(c) == want]
            if hit:
                return hit[0]
        return cands[0]

    def rank(name: str | None) -> int:              # 0 = requested variant, then unsuffixed, then any other
        wants = ([variant] if variant else []) + [""]
        return wants.index(_variant_of(name)) if name and _variant_of(name) in wants else len(wants)

    singles = [n for n in names if n.endswith(".safetensors") and not _is_shard(n)]
    idx, one = choose(indexes), choose(singles)
    if idx and rank(idx) <= rank(one):              # a variant-only index must not hide the full-precision file
        used = _variant_of(idx)
        try:
            with open(os.path.join(folder, idx), "r", encoding="utf-8") as f:
                wm = json.load(f).get("weight_map", {})
        except (OSError, json.JSONDecodeError) as e:
            return [], [Issue(ERROR, "bad_shard_index", f"{idx} is unreadable: {e}", "Download the index file again.")], used
        shards = sorted(set(wm.values()))
        missing = [s for s in shards if s not in all_names]
        if missing:
            issues.append(Issue(ERROR, "missing_shards",
                                f"{len(missing)} of {len(shards)} shards are missing: {', '.join(missing[:4])}"
                                + (" ..." if len(missing) > 4 else ""),
                                "Download the missing shard files into the same folder."))
        return [os.path.join(folder, s) for s in shards if s in all_names], issues, used

    if one:
        return [os.path.join(folder, one)], issues, _variant_of(one)

    shards = sorted(n for n in names if n.endswith(".safetensors") and _is_shard(n))
    if shards:
        want = choose(shards)
        used = _variant_of(want)
        shards = [n for n in shards if _variant_of(n) == used]
        issues.append(Issue(WARNING, "no_shard_index", "Shards found without an index json; using all of them in name order."))
        total = re.search(r"-of-(\d+)", shards[0])
        if total and int(total.group(1)) != len(shards):
            issues.append(Issue(ERROR, "missing_shards", f"Found {len(shards)} shards, file names say {int(total.group(1))}.",
                                "Download the missing shard files into the same folder."))
        return [os.path.join(folder, s) for s in shards], issues, used

    legacy = [n for n in names if n.endswith((".bin", ".pt"))]
    if legacy:
        return [os.path.join(folder, legacy[0])], issues, ""
    return [], [Issue(ERROR, "no_weights", f"No weight files in {os.path.basename(folder)}/.",
                      "Download the component's weights.")], ""


def shard_index_keys(folder: str, files: list[str]) -> set[str] | None:
    """Keys promised by the shard index that matches `files`, or None if there is no index."""
    names = {os.path.basename(p) for p in files}
    for n in os.listdir(folder):
        if _INDEX.search(n):
            try:
                with open(os.path.join(folder, n), "r", encoding="utf-8") as f:
                    wm = json.load(f).get("weight_map", {})
            except (OSError, json.JSONDecodeError):
                continue
            if set(wm.values()) & names:
                return set(wm.keys())
    return None


def read_json(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}


def _lfs_size(head: bytes) -> int:
    for line in head.decode("utf-8", "replace").splitlines():
        if line.startswith("size "):
            try:
                return int(line[5:])
            except ValueError:
                return 0
    return 0


def _gb(n: int) -> str:
    if n >= 1 << 30:
        return f"{n / (1 << 30):.2f} GB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f} MB"
    return f"{n} bytes"
