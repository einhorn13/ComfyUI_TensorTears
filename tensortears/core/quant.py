"""Read and validate quantization markers; summarise the precision of a component.

Contract source: ComfyUI QUANTIZATION.md. A quantized module `<m>` carries `<m>.weight`,
scale tensors, and `<m>.comfy_quant`: a 1-D uint8 tensor holding UTF-8 JSON with a `format` key.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

from .state import ERROR, WARNING, Component, Issue, QuantSummary, TensorSpec

MARKER = ".comfy_quant"
QMETA = "_quantization_metadata"                 # header-only markers: {"layers": {module: conf}}
PLAIN = ("F32", "F16", "BF16")
# every tensor that makes a weight quantized besides its marker (any of them = not a stale marker)
SCALES = (".weight_scale", ".weight_scale_2", ".input_scale", ".scale_weight", ".scale_input", ".pre_quant_scale",
          ".weight_s_rel", ".weight_s_channel", ".weight_codebook")

# format -> (allowed weight dtypes, required sibling tensors)
FORMATS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "float8_e4m3fn": (("F8_E4M3",), ()),
    "float8_e5m2": (("F8_E5M2",), ()),
    "mxfp8": (("F8_E4M3",), ("weight_scale",)),
    "nvfp4": (("U8",), ("weight_scale", "weight_scale_2")),
    "int8_tensorwise": (("I8",), ("weight_scale",)),
    "convrot_w4a4": (("I8",), ("weight_scale",)),
    "asym_w4a8_int8": (("I8",), ("weight_s_rel", "weight_s_channel")),
    "w6a8_int8": (("I8",), ("weight_s_rel", "weight_s_channel")),
    "w5a8_int8": (("I8",), ("weight_s_rel", "weight_s_channel")),
    "w3a8_int8": (("I8",), ("weight_s_rel", "weight_s_channel", "weight_codebook")),
}
# grouped formats of comfy_kitchen AsymW4A8Int8Layout: code width; the packed weight is [N, K*bits/8]
# and K = weight_s_rel columns * group_size (ComfyUI ops.py _GROUPED_INT8_FORMATS)
PACKED_BITS = {"w3a8_int8": 3, "asym_w4a8_int8": 4, "w5a8_int8": 5, "w6a8_int8": 6}
NICE = {
    "float8_e4m3fn": "FP8 scaled", "float8_e5m2": "FP8 scaled (e5m2)", "mxfp8": "MXFP8", "nvfp4": "NVFP4",
    "int8_tensorwise": "INT8", "convrot_w4a4": "W4A4 ConvRot", "asym_w4a8_int8": "W4A8", "w6a8_int8": "W6A8",
    "w5a8_int8": "W5A8", "w3a8_int8": "W3A8", "int8_fast_legacy": "INT8-Fast (legacy)",
}
DTYPE_NICE = {"BF16": "BF16", "F16": "FP16", "F32": "FP32", "F64": "FP64", "F8_E4M3": "FP8", "F8_E5M2": "FP8 (e5m2)"}
MAX_REPORTED = 5


def _read_markers(specs: list[TensorSpec]) -> dict[str, bytes]:
    """Read many tiny tensors with one handle per file, in offset order."""
    out: dict[str, bytes] = {}
    by_file: dict[str, list[TensorSpec]] = {}
    for s in specs:
        by_file.setdefault(s.file, []).append(s)
    for path, items in by_file.items():
        with open(path, "rb") as f:
            for s in sorted(items, key=lambda t: t.start):
                if s.nbytes > 65536:
                    out[s.key] = b""
                    continue
                f.seek(s.start)
                out[s.key] = f.read(s.nbytes)
    return out


def _is_power_of_four(n: int) -> bool:
    return n >= 4 and n & (n - 1) == 0 and (n.bit_length() - 1) % 2 == 0


def _check_packed(module: str, fmt: str, opt: dict, w: TensorSpec, s_rel: TensorSpec | None, flag) -> None:
    """Packed rows hold K*bits/8 bytes; K comes from the group scales. Rotation is always on."""
    group, rot = opt.get("group_size", 16), opt.get("convrot_groupsize", 256)
    if s_rel is None or len(s_rel.shape) != 2 or not isinstance(group, int) or group < 1:
        return
    k = s_rel.shape[1] * group
    if w.shape[1] * 8 != k * PACKED_BITS[fmt]:
        flag("packed_width_mismatch", f"{module} (weight width {w.shape[1]}, K={k} at {PACKED_BITS[fmt]} bits)")
    elif not isinstance(rot, int) or not _is_power_of_four(rot) or k % rot:
        flag("convrot_bad_group", f"{module} (group {rot}, in_features {k})")


def metadata_layers(metadata: dict) -> dict[str, object] | None:
    """`_quantization_metadata` layers: module -> marker conf, the header-only form stock ComfyUI turns into
    markers on load (comfy.utils.convert_old_quants). None when absent; {} when unreadable."""
    if QMETA not in metadata:
        return None
    try:
        layers = json.loads(metadata[QMETA]).get("layers")
    except (TypeError, ValueError, AttributeError):
        return {}
    return layers if isinstance(layers, dict) else {}


def merge_metadata(a: str, b: str) -> tuple[str, list[str]]:
    """Join two shards' `_quantization_metadata`; returns (merged JSON, layers the two declare differently)."""
    try:
        doc, other = json.loads(a), json.loads(b)
        la, lb = doc.get("layers") or {}, other.get("layers") or {}
    except (TypeError, ValueError, AttributeError):
        return a, []                               # analyse() reports unreadable metadata
    clash = sorted(k for k in la.keys() & lb.keys() if la[k] != lb[k])
    doc["layers"] = {**la, **lb}
    return json.dumps(doc), clash


def _entries(comp: Component) -> list[tuple[str, object]]:
    """(module, raw marker bytes or decoded conf): marker tensors first, then header-only layers they lack."""
    out: list[tuple[str, object]] = [(k[: -len(MARKER)], raw) for k, raw in
                                     _read_markers([s for k, s in comp.tensors.items() if k.endswith(MARKER)]).items()]
    seen = {m for m, _ in out}
    out += [(m, c) for m, c in (metadata_layers(comp.metadata) or {}).items() if m not in seen]
    return out


def _decode(raw) -> dict | str:
    """A marker as a flat conf (`params` merged in), or the problem code."""
    if isinstance(raw, (bytes, bytearray)):
        if not raw or not any(raw):
            return "marker_zeroed"
        try:
            raw = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return "marker_undecodable"
    if not isinstance(raw, dict):
        return "marker_undecodable"
    params = raw.get("params") if isinstance(raw.get("params"), dict) else {}
    return {**params, **{k: v for k, v in raw.items() if k != "params"}}


def _stale(t, module: str, fmt) -> bool:
    """A marker left over from a quantized source on a plain float weight with no scales (W4-1)."""
    w = t.get(module + ".weight")
    return (fmt in FORMATS and w is not None and w.dtype in PLAIN and w.dtype not in FORMATS[fmt][0]
            and not any(module + s in t for s in SCALES))


def analyse(comp: Component) -> None:
    """Fill `comp.quant` and append marker problems to `comp.issues`."""
    t = comp.tensors
    q = QuantSummary()
    for spec in t.values():
        if not spec.key.endswith(MARKER):
            q.dtype_bytes[spec.dtype] = q.dtype_bytes.get(spec.dtype, 0) + spec.nbytes

    entries = _entries(comp)
    stale: list[tuple[str, str]] = []
    problems: Counter[str] = Counter()
    examples: dict[str, list[str]] = {}

    def flag(code: str, module: str) -> None:
        problems[code] += 1
        examples.setdefault(code, [])
        if len(examples[code]) < MAX_REPORTED:
            examples[code].append(module)

    rotated = 0
    main_formats: dict[str, int] = {}             # markers of the diffusion model inside a checkpoint
    main_rotated = 0
    odd_scales: list[str] = []
    for module, raw in entries:
        opt = _decode(raw)
        if isinstance(opt, str):
            flag(opt, module)
            continue
        fmt = opt.get("format")
        if fmt is None:
            if "per_row" in opt or "convrot" in opt:
                fmt = "int8_fast_legacy"
                q.stock_loadable = False
            else:
                flag("marker_no_format", module)
                continue
        if _stale(t, module, fmt):
            stale.append((module, fmt))
            continue
        q.formats[fmt] = q.formats.get(fmt, 0) + 1
        if comp.prefix and module.startswith(comp.prefix):
            main_formats[fmt] = main_formats.get(fmt, 0) + 1
            main_rotated += int(bool(opt.get("convrot")))
        if fmt == "int8_fast_legacy":
            continue
        if fmt not in FORMATS:
            flag("marker_unknown_format", f"{module} ({fmt})")
            continue
        dtypes, required = FORMATS[fmt]
        w = t.get(module + ".weight")
        if w is None:
            flag("marker_orphan", module)
            continue
        if w.dtype not in dtypes:
            flag("weight_dtype_mismatch", f"{module} ({w.dtype}, {fmt} needs {'/'.join(dtypes)})")
        for sib in required:
            if module + "." + sib not in t:
                flag("scale_missing", f"{module}.{sib}")
        if fmt == "int8_tensorwise" and len(w.shape) == 2:
            scale = t.get(module + ".weight_scale")
            if scale is not None and scale.numel not in (1, w.shape[0]):
                odd_scales.append(f"{module} (weight {list(w.shape)}, scale {list(scale.shape)})")
        if fmt in PACKED_BITS and len(w.shape) == 2:
            _check_packed(module, fmt, opt, w, t.get(module + ".weight_s_rel"), flag)
        if opt.get("convrot"):
            rotated += 1
            g = opt.get("convrot_groupsize", 256)
            if isinstance(g, int):
                q.convrot_groups[g] = q.convrot_groups.get(g, 0) + 1
            if not isinstance(g, int) or not _is_power_of_four(g):
                flag("convrot_bad_group", f"{module} (group {g})")
            elif len(w.shape) == 2 and w.shape[1] % g:
                flag("convrot_bad_group", f"{module} (in_features {w.shape[1]} not divisible by {g})")

    if stale and (q.formats or problems):          # mixed with real or broken layers: no safe repair
        for module, fmt in stale:
            dtypes, required = FORMATS[fmt]
            flag("weight_dtype_mismatch", f"{module} ({t[module + '.weight'].dtype}, {fmt} needs {'/'.join(dtypes)})")
            for sib in required:
                flag("scale_missing", f"{module}.{sib}")
    elif stale:
        kinds = sorted({t[m + ".weight"].dtype for m, _ in stale})
        comp.issues.append(Issue(
            WARNING, "stale_markers",
            f"{len(stale)} quantization markers are left over from a quantized source: their layers hold plain "
            f"{'/'.join(DTYPE_NICE[d] for d in kinds)} weights and no scales. Stock loaders fail on this file "
            "(\"'NoneType' object has no attribute 'clone'\").",
            "TensorTears Loader ignores the stale markers and loads it. To get a clean file, save the loaded "
            "model once with TensorTears Save."))

    messages = {
        "marker_zeroed": ("quantization markers are empty or all zeros", "The file was written incorrectly. Get it again from the author or re-convert from the source model."),
        "marker_undecodable": ("quantization markers are not valid UTF-8 JSON", "The file was written incorrectly. Re-convert from the source model."),
        "marker_no_format": ("quantization markers have no `format` field", "Re-convert with a current tool."),
        "marker_unknown_format": ("layers use a quantization format this ComfyUI spec does not list", "Update ComfyUI, or use the loader the file was made for."),
        "marker_orphan": ("quantization markers have no matching weight", "Re-convert from the source model."),
        "weight_dtype_mismatch": ("layers have a weight dtype that contradicts their marker", "Re-convert from the source model."),
        "scale_missing": ("required scale tensors are missing", "Re-convert from the source model."),
        "convrot_bad_group": ("ConvRot layers have an invalid group size", "Re-convert with a group size that is a power of four and divides in_features."),
        "packed_width_mismatch": ("packed 3-6 bit layers have a weight width that contradicts their scales and format", "Re-convert from the source model."),
    }
    total = len(entries)
    for code, n in problems.items():
        text, action = messages[code]
        comp.issues.append(Issue(ERROR, code, f"{n} of {total} {text}: {', '.join(examples[code])}"
                                 + (" ..." if n > len(examples[code]) else ""), action))

    if odd_scales:
        comp.issues.append(Issue(
            WARNING, "unusual_scale_shape",
            f"{len(odd_scales)} INT8 layers have a scale that is neither one value nor one per row: "
            + ", ".join(odd_scales[:3]) + ". The format spec allows only those two; this file may need the loader "
            "it was made for.", "If generation fails or looks wrong, get a file in the standard format."))

    # third-party and legacy schemes that have no comfy_quant markers
    keys = t.keys()
    foreign = None
    if any(k.endswith(".quant_state.bitsandbytes__nf4") or k.endswith(".quant_state.bitsandbytes__fp4") for k in keys):
        foreign = "NF4 (bitsandbytes)"
    elif any(k.endswith(".qweight") or k.endswith(".smooth_factor") for k in keys):
        foreign = "SVDQuant (Nunchaku)"
    if foreign:
        q.stock_loadable = False
        comp.issues.append(Issue(WARNING, "foreign_quant", f"{foreign} file: stock ComfyUI loaders cannot open it.",
                                 "Use the custom loader this format was made for."))
    legacy_fp8 = bool(_legacy_layers(t) or _sentinels(t))
    if QMETA in comp.metadata and not q.formats and not stale:
        legacy_fp8 = True                          # unreadable header-only metadata

    if q.formats.get("int8_fast_legacy"):
        comp.issues.append(Issue(
            WARNING, "int8_fast_legacy",
            f"{q.formats['int8_fast_legacy']} layers use the retired INT8-Fast marker (no `format` field). "
            "Stock ComfyUI rejects it with 'Unknown quantization format'.",
            "The weights are compatible with native INT8; only the markers need rewriting."))

    if comp.prefix and any(k.startswith(comp.prefix) for k in t):
        named = QuantSummary(formats=main_formats, dtype_bytes={
            d: sum(s.nbytes for k, s in t.items() if k.startswith(comp.prefix) and s.dtype == d and not k.endswith(MARKER))
            for d in q.dtype_bytes})
        q.label = _label(named, main_rotated, foreign, legacy_fp8, comp)
    else:
        q.label = _label(q, rotated, foreign, legacy_fp8, comp)
    comp.quant = q


def _label(q: QuantSummary, rotated: int, foreign: str | None, legacy_fp8: bool, comp: Component) -> str:
    float_bytes = {d: b for d, b in q.dtype_bytes.items() if d in DTYPE_NICE}
    dominant = max(float_bytes, key=float_bytes.get) if float_bytes else None
    if foreign:
        return foreign
    if q.formats:
        names = []                                 # most layers first; a Fit my GPU file names every format
        for fmt, n in sorted(q.formats.items(), key=lambda kv: -kv[1]):
            names.append(("INT8 ConvRot" if rotated * 2 >= n else "INT8 (no rotation)")
                         if fmt == "int8_tensorwise" else NICE.get(fmt, fmt))
        name = " + ".join(names)
        weight_bytes = sum(q.dtype_bytes.values()) or 1
        # FP8 bytes belong to the format itself for FP8 weights and packed-format group scales
        own_f8 = any(f.startswith("float8") or f in PACKED_BITS for f in q.formats)
        rest = {d: b for d, b in float_bytes.items() if not (own_f8 and d.startswith("F8"))}
        rest_dom = max(rest, key=rest.get) if rest else None
        if rest_dom and rest[rest_dom] / weight_bytes > 0.02:
            return f"{name} + {DTYPE_NICE[rest_dom]} (mixed)"
        return name
    if legacy_fp8:
        return "FP8 scaled (legacy markers)"
    if dominant:
        return DTYPE_NICE[dominant] + (" (plain cast)" if dominant.startswith("F8") else "")
    return "unknown"


def marker_confs(comp: Component) -> dict[str, dict]:
    """module -> decoded marker with `params` flattened, from marker tensors and header-only
    `_quantization_metadata`. Undecodable markers are skipped (analyse() reports them)."""
    return {m: c for m, c in ((m, _decode(raw)) for m, raw in _entries(comp)) if isinstance(c, dict)}


# ---------------------------------------------------------------- views for planning

def _legacy_layers(t) -> list[str]:
    """Modules of the retired 'scaled fp8' layout: `<m>.scale_weight` instead of a marker."""
    return [k[: -len(".scale_weight")] for k in t if k.endswith(".scale_weight")]


def _sentinels(t) -> list[str]:
    return [k for k in t if k == "scaled_fp8" or k.endswith(".scaled_fp8")]


def plain_view(comp: Component, dequantize: bool = False) -> tuple[Component, dict[str, str], list[str]] | None:
    """The component as planning should see it when its quantization bookkeeping needs normalizing first.
    Returns (view, alias {view key: key in the files}, notes), or None when it is fine as it is.

    - Stale markers (W4-1): marker tensors and header metadata dropped; the float weights pass unchanged.
    - Dequantizing the legacy 'scaled fp8' layout (W5-2): expressed as today's format the way stock
      `convert_old_quants` does it (`scale_weight` -> `weight_scale`, `scale_input` -> `input_scale`, the
      `scaled_fp8` sentinel dropped, one header-only marker per layer), so the normal dequantizer applies.
    The view's specs keep their file spans, so spec-based readers need no alias."""
    t = comp.tensors
    if any(i.code == "stale_markers" for i in comp.issues):     # issued only when every marker is stale
        mods = [m for m, c in marker_confs(comp).items() if _stale(t, m, c.get("format"))]
        kinds = "/".join(sorted({DTYPE_NICE[t[m + ".weight"].dtype] for m in mods}))
        tensors = {k: s for k, s in t.items() if not k.endswith(MARKER)}
        metadata = {k: v for k, v in comp.metadata.items() if k != QMETA}
        notes = [f"Ignored {len(mods)} stale quantization markers: the weights are plain {kinds} and load unchanged."]
        return _reanalysed(comp, tensors, metadata), {}, notes
    legacy = _legacy_layers(t)
    if not (dequantize and legacy) or marker_confs(comp):
        return None
    odd = [m for m in legacy if m + ".weight" in t and t[m + ".weight"].dtype not in ("F8_E4M3", "F8_E5M2")]
    if odd:                                        # would load unscaled with a stray `.weight_scale`
        from .plan import PlanError
        raise PlanError(f"{len(odd)} layers ({', '.join(odd[:3])}) carry an old 'scale_weight' on a non-FP8 weight; "
                        "the file is inconsistent. Use the model's original full-precision release.")
    tensors: dict[str, TensorSpec] = {}
    alias: dict[str, str] = {}
    for k, s in t.items():
        new = k
        if k.endswith(".scale_weight"):
            new = k[: -len(".scale_weight")] + ".weight_scale"
        elif k.endswith(".scale_input"):
            new = k[: -len(".scale_input")] + ".input_scale"
        elif k in _sentinels(t):
            continue
        tensors[new] = replace(s, key=new)
        if new != k:
            alias[new] = k
    fp8 = {"F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2"}
    layers = {m: {"format": fp8[t[m + ".weight"].dtype]} for m in legacy
              if m + ".weight" in t and t[m + ".weight"].dtype in fp8}
    metadata = {**comp.metadata, QMETA: json.dumps({"format_version": "1.0", "layers": layers})}
    notes = [f"Read {len(layers)} layers in the old 'scaled fp8' layout the way ComfyUI converts it on load."]
    return _reanalysed(comp, tensors, metadata), alias, notes


def _reanalysed(comp: Component, tensors: dict, metadata: dict) -> Component:
    view = replace(comp, tensors=tensors, metadata=metadata, quant=QuantSummary(), issues=[])
    analyse(view)
    return view


def metadata_for(metadata: dict, plan) -> dict:
    """Header metadata for a planned result (T4-3): `_quantization_metadata` layer names follow the plan's
    renames (e.g. a stripped prefix); the entry goes away once its layers are float (dequantized) or gone."""
    layers = metadata_layers(metadata)
    out = {k: v for k, v in metadata.items() if k != QMETA}
    if layers is None or plan.dequantized:
        return out
    moved = {j.sources[0].src[: -len(".weight")]: j.dest[: -len(".weight")] for j in plan.jobs
             if j.is_rename and j.dest.endswith(".weight") and j.sources[0].src.endswith(".weight")}
    kept = {moved[m]: c for m, c in layers.items() if m in moved}
    lost = [m for m in layers if m not in moved]
    if lost:                                       # their weights would load as raw integers without a scale
        from .plan import PlanError
        raise PlanError(f"{len(lost)} quantized layers ({', '.join(lost[:3])}) cannot follow the key conversion. "
                        "Use the full-precision model.")
    if kept:
        doc = json.loads(metadata[QMETA])
        doc["layers"] = kept
        out[QMETA] = json.dumps(doc)
    return out
