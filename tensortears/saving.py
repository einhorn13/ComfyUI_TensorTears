"""MODEL / CLIP / VAE from the graph: Save node, and the Loader node with a connected MODEL."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable

from .compat import comfy as stock
from .core import cache as cachemod
from .core import registry, te
from .core.containers import _gb, read_json
from .core.execute import DictSink
from .core.lora_check import survival_lines
from .core.plan import Plan, PlanError, plan_precision
from .core.quant import NICE
from .core.report import ROLE_NICE
from .core.roles import HOME
from .core.state import TensorSpec
from .pipeline import (DEQUANT, FIT, KEEP, NL, LoadError, cached_write, check_loaded, existing_result, free_name,
                       graph_key, need_space, recipe_for, run, safe_name, strip_layout, tt_metadata, write_file)


@dataclass
class Saved:
    paths: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def path(self) -> str:
        return self.paths[0] if self.paths else ""

    def report(self) -> str:
        return NL.join(["Saved:"] + ["  " + p for p in self.paths] + [""] + [f"  {n}" for n in self.notes])


def _have(formats) -> str:
    return " + ".join(NICE.get(f, f) for f in formats) or "quantized"


def _twice(have: str, label: str) -> str:
    return (f"This MODEL is already {have}. Converting it to {label} would round twice. Set format to 'auto' "
            "to bake its LoRA in the current format, or start from the BF16 model.")


def _mostly_conv(plan: Plan) -> list[str]:
    """T3-2: SD1.5 / SDXL are mostly convolutions; quantizing their Linear layers barely shrinks them."""
    p = plan.precision
    if not p:
        return []
    saved = p.bytes_before - p.bytes_after
    total = plan.out_bytes + saved
    if total <= 0 or saved >= 0.2 * total:
        return []
    return [f"WARNING: Only {p.quantized} Linear layers were quantized (size -{saved / total:.0%}): this architecture "
            "is mostly convolutions, so the file barely shrinks."]


def _plan_export(export, fmt: str, keep: tuple[str, ...], notes: list[str], strip_prefix: bool) -> Plan:
    """Plan one export. The diffusion model and standalone text encoders the stock loader reopens
    quantized get the format; VAEs and the text encoder inside a checkpoint keep their precision."""
    tensors = {k: TensorSpec(k, dtype, shape, "", 0, 0) for k, (dtype, shape) in export.specs.items()}
    try:
        plan = strip_layout(tensors, export.prefix, strip_prefix)
        if fmt == KEEP:
            return plan
        if export.kind == "text_encoder" and fmt != DEQUANT:
            return _plan_text_encoder(plan, tensors, fmt, keep, notes)
        if export.kind not in ("diffusion_model", "checkpoint"):
            return plan
        if export.quantized:
            formats = getattr(export, "quant_formats", None) or {}
            codec = registry.codecs().get(fmt)
            if fmt == FIT or (codec is not None and codec.quant_format in formats):
                return plan          # rename only: the export's reader bakes patched layers in their own format
            raise LoadError(_twice(_have(formats), codec.label if codec else fmt))
        if not export.prefix_ok:
            raise LoadError("Cannot tell this model's diffusion-model weights apart from the rest of the checkpoint, "
                            "so quantizing could hit the text encoder or VAE. Save the MODEL alone, or use format 'auto'.")
        codec = registry.codecs().get(fmt)
        if codec is None:
            raise LoadError(f"Format '{fmt}' cannot be applied to a MODEL from the graph.")
        kept = "" if strip_prefix else export.prefix
        fam = registry.family_for_stock_class(export.config_class)
        return plan_precision(plan, recipe_for(fam, keep, plan, notes, kept), codec, kept)
    except PlanError as e:
        raise LoadError(f"Cannot convert this model: {e}") from e


def _plan_text_encoder(plan: Plan, tensors: dict, fmt: str, keep: tuple[str, ...], notes: list[str]) -> Plan:
    """A standalone text encoder: quantized when stock 'Load CLIP' reopens it that way, else kept."""
    te_model = stock.detect_text_encoder(tensors)
    why = te.refusal(te_model)
    if why:
        notes.append(f"Text encoder kept in its current precision: {why}.")
        return plan
    codec_id = te.codec_for(fmt)
    if codec_id != fmt:
        notes.append(f"Text encoder written as {registry.codecs()[codec_id].label}: "
                     "that is the format stock text encoders run best.")
    return te.plan_te(plan, te_model, registry.codecs()[codec_id], keep)


def save_parts(model=None, clip=None, vae=None, fmt: str = KEEP, filename: str = "",
               keep: tuple[str, ...] = (), progress: Callable | None = None) -> Saved:
    """Write graph objects to files the stock loaders open.

    MODEL alone -> one diffusion-model file. MODEL with CLIP and/or VAE -> one full checkpoint.
    CLIP or VAE without a MODEL -> one file per text encoder, one for the VAE. A CLIP saved alone is
    quantized too (LLM and T5 encoders); VAEs keep their precision.
    LoRAs and merges are applied to the full-precision weight first and quantized after, layer
    by layer, so a LoRA is never added on top of already rounded integers. On an already quantized
    MODEL (format auto or its own format) the LoRA is baked the stock way and its survival measured.
    """
    if model is None and clip is None and vae is None:
        raise LoadError("Nothing to save: connect a MODEL, a CLIP or a VAE.")
    out = Saved()
    exports = stock.export_parts(model, clip, vae)
    for export in exports:
        notes: list[str] = []
        plan = _plan_export(export, fmt, keep, notes, strip_prefix=export.kind == "diffusion_model")
        codec = registry.codecs().get(plan.precision.codec) if plan.precision else None
        tag = codec.file_tag if codec else ("fit" if plan.precision and plan.precision.codec == FIT else "")
        default = (export.config_class.lower() or export.kind) if export.kind in ("diffusion_model", "checkpoint") else export.kind
        base = safe_name(filename or default)
        stem = "_".join([base] + [x for x in (export.label, tag) if x and not base.endswith(x)])
        folder = stock.save_dir(export.kind)
        path = free_name(folder, stem)
        need_space(folder, plan.out_bytes, reserved=path)
        metadata = {k: v for k, v in export.metadata.items() if isinstance(v, str)}
        metadata.update(tt_metadata(plan, kind=export.kind,
                                    format=codec.id if codec else (plan.precision.codec if plan.precision else "as loaded"),
                                    model_class=export.config_class, patched_weights=str(export.patched)))
        started = time.time()
        stats = write_file(plan, export.read, path, metadata, progress)
        out.paths.append(path)
        head = ROLE_NICE[export.kind] + (f" ({export.label})" if export.label else "")
        out.notes.append(f"{head}: {_gb(os.path.getsize(path))} in {time.time() - started:.0f}s -> open with '{HOME[export.kind][1]}'.")
        if export.patched:
            out.notes.append(f"{export.patched} weights had LoRA / merge patches; they are baked in.")
        if getattr(stats, "removed", None):
            out.notes.append("Removed workflow/prompt metadata from the file header.")
        baked, bake = getattr(export, "baked", 0), getattr(export, "bake", [])
        if baked:
            have = _have(getattr(export, "quant_formats", {}))
            out.notes.append(f"{baked} of them are {have} layers: re-rounded with the LoRA the way stock ComfyUI does.")
            out.notes += survival_lines(bake, have, baked)
        if plan.precision:
            out.notes += plan.precision.lines() + stats.lines() + _mostly_conv(plan)
        if fmt not in (KEEP, DEQUANT) and export.kind == "vae":
            out.notes.append("VAE saved in its current precision: stock 'Load VAE' opens it only that way.")
        if fmt not in (KEEP, DEQUANT) and export.kind == "checkpoint" and clip is not None:
            out.notes.append("The text encoder inside a checkpoint keeps its precision (stock loads it only that way); "
                             "save the CLIP alone to quantize it.")
        out.notes += notes
    out.notes.append("Press R in ComfyUI to refresh the model lists.")
    return out


def _passthrough(model, name: str, note: str, line: str):
    return model, [note], "", [f"{name} passed through unchanged.", line]


def convert_model(model, fmt: str = KEEP, keep: tuple[str, ...] = (), progress: Callable | None = None):
    """Convert a MODEL that is already in the graph. Returns (model, notes, cache path or "", summary lines).

    Float MODEL + a format: LoRAs baked in full precision, then quantized. Quantized MODEL with LoRA
    patches (format auto, or its own format): the LoRA is baked into the quantized layers the stock way
    (untouched layers copied byte for byte) and its survival measured. A MODEL that came from a file with
    hashable patches is written to the conversion cache, keyed by that file and the LoRA bytes, so the next
    run reuses it; anything else is converted in memory."""
    cls = type(model.model.model_config).__name__
    fam = registry.family_for_stock_class(cls)
    name = fam.label if fam else cls
    if fmt == DEQUANT:
        raise LoadError("Dequantizing works on files. Pick the quantized file as 'source' instead of connecting a MODEL.")
    codec = registry.codecs().get(fmt)
    formats = stock.quant_formats(model)
    have = _have(formats)
    pfp = stock.patch_fingerprint(model)
    if formats:
        if pfp == "":
            return _passthrough(model, name, f"{name} is already {have}; there is no LoRA to bake.",
                                f"Found:  {have} MODEL without LoRA patches; nothing to do")
        if fmt != KEEP and not (codec is not None and codec.quant_format in formats):
            raise LoadError(_twice(have, codec.label if codec else fmt))
        kind = "bake"
    elif fmt == KEEP:
        return _passthrough(model, name, "A MODEL from the graph needs no repair; choose a format to convert it.",
                            "Next:   set 'format' to convert this MODEL")
    elif codec is None:
        raise LoadError(f"Format '{fmt}' cannot be applied to a MODEL from the graph.")
    else:
        kind = fmt

    init, ident = stock.patcher_init(model), stock.model_identity(model)
    key = ""
    if ident is not None and pfp is not None:
        try:
            key = graph_key(ident, pfp, kind, keep)
        except OSError:                            # the source file is gone: nothing to key on
            key = ""
    reload = (kind, fmt, keep, init, stock.patch_snapshot(model))
    if key:
        path = cachemod.Cache(stock.cache_dir()).path(key)
        if existing_result(path, key):
            return _from_cache(model, name, path, key, reload)

    export = stock.export_parts(model)[0]
    notes: list[str] = [f"Source: MODEL from the graph ({cls}); {export.patched} weights carry LoRA / merge patches, baked in."]
    plan = _plan_export(export, fmt, keep, notes, strip_prefix=True)
    metadata = {k: v for k, v in export.metadata.items() if isinstance(v, str)}
    started, path, stats = time.time(), "", None
    if key:
        metadata.update(tt_metadata(plan, key=key, kind="diffusion_model", format=kind, model_class=cls,
                                    source=os.path.basename(ident[0]), patched_weights=str(export.patched)))
        manifest = {"source": ident[0], "loader": ident[1], "format": kind}
        try:
            path, _, stats, written = cached_write(key, plan.out_bytes, lambda p: write_file(plan, export.read, p, metadata, progress),
                                                   manifest)
            notes += written
        except OSError as full:
            notes.append(f"WARNING: {full} The result stays in memory, so it is converted again after a restart.")
            path = ""
    if path:
        survival = survival_lines(export.bake, have, export.baked) if kind == "bake" else []
        _remember(path, survival)
        new, complaints = stock.load_diffusion_file(path)
        check_loaded(new, complaints, notes, quiet=True)
        stock.set_reload(new, _reload_converted, (path, key) + reload)
    else:
        sink = DictSink()
        stats = run(plan, export.read, sink, progress)
        kept = dict(sink.state_dict)               # the loader empties the dict it is given
        new, complaints = stock.load_diffusion_state_dict(sink.state_dict, None)
        notes.append(f"Converted in memory in {time.time() - started:.0f}s; nothing written to disk"
                     + (" (this MODEL has no file identity or unhashable patches)." if not key else "."))
        check_loaded(new, complaints, notes)
        stock.set_reload(new, _rebuild_from_state, (kept,))
        survival = survival_lines(export.bake, have, export.baked) if kind == "bake" else []
    new, carried = stock.rebind(model, new)
    notes += carried
    if kind == "bake":
        notes += survival
        lines = [f"{name}: LoRA baked into {have} ({export.baked} layers re-rounded, the rest copied unchanged).",
                 f"File:   {path}" if path else "Converted in memory"] + survival
    else:
        notes += plan.precision.lines() + (stats.lines() if stats else []) + _mostly_conv(plan)
        lines = [f"{name} converted to {codec.label}.",
                 "Found:  MODEL from the graph" + (f", {export.patched} weights patched by LoRA" if export.patched else ""),
                 f"Fixed:  {plan.precision.quantized} layers quantized" + (", LoRA baked in first" if export.patched else "")]
    return new, notes, path, lines + [n for n in notes if n.startswith("WARNING") and n not in lines]


def _remember(path: str, survival: list[str]) -> None:
    """Keep the survival verdict next to the cache entry: a cache hit shows it without measuring."""
    manifest = path[: -len(".safetensors")] + ".json"
    info = read_json(manifest)
    if info:
        info["survival"] = survival
        with open(manifest, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=1)


def _from_cache(model, name: str, path: str, key: str, reload: tuple):
    kind = reload[0]
    cachemod.Cache(os.path.dirname(path)).lookup(key, os.path.getsize(path))
    notes = [f"Reused the earlier conversion from the cache: {path}"]
    new, complaints = stock.load_diffusion_file(path)
    check_loaded(new, complaints, notes, quiet=True)
    stock.set_reload(new, _reload_converted, (path, key) + reload)
    new, carried = stock.rebind(model, new)
    survival = list(read_json(path[: -len(".safetensors")] + ".json").get("survival") or [])
    notes += carried + survival
    head = f"{name}: LoRA baked in earlier" if kind == "bake" else f"{name} converted to {registry.codecs()[kind].label} earlier"
    lines = [head + " (reused from the cache).", f"File:   {path}"] + survival
    return new, notes, path, lines + [n for n in carried if n.startswith("WARNING")]


def _reload_converted(path: str, key: str, kind: str, fmt: str, keep: tuple[str, ...], init, snapshot: dict,
                      disable_dynamic: bool = False):
    """Reload factory of a cached graph conversion: the cache file while it lasts, else the source MODEL
    rebuilt (stock factory + the LoRA patches) and converted again."""
    if not existing_result(path, key) and init is not None:
        convert_model(stock.rebuild(init, snapshot), fmt, keep)
    if not existing_result(path, key):
        raise LoadError(f"The cached conversion {path} is gone and cannot be made again; load the model again.")
    return stock.load_diffusion_file(path, disable_dynamic)[0]


def _rebuild_from_state(state: dict, disable_dynamic: bool = False):
    """Reload factory for a model converted in memory: the tensors are the model's own weights."""
    return stock.load_diffusion_state_dict(dict(state), None, disable_dynamic)[0]


