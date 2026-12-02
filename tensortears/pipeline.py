"""Shared core of probe -> plan -> execute: planning, running a plan, writing and checking a file.

Entry points live next to it: `loading.py` (Loader node, a file or folder as source),
`saving.py` (Save node and Loader with a MODEL from the graph). `convert_file` here is the CLI.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Callable

from . import __version__
from .compat import comfy as stock
from .core import cache as cachemod
from .core import quant as quantmod
from .core import recipe as recipemod
from .core import registry
from .core.containers import _gb, read_json
from .core.execute import DictSink, ExecStats, execute
from .core.plan import (QUANT_SUFFIXES, Job, Plan, PlanError, allocate, check_complete, layer_tag, plan_dequantize,
                        plan_layout, plan_precision)
from .core.probe import probe
from .core.recipe import Recipe
from .core.report import render
from .core.state import Component, TensorSpec
from .sinks.safetensors_stream import SafetensorsStreamSink, read_tensor

KEEP = "keep"
DEQUANT = "bf16"                # target: turn a quantized model back into BF16
FIT = "fit"                     # per-layer W4A8 / W6A8 / INT8 / BF16 within the GPU's memory
FIT_LADDER = ("w4a8", "w6a8", "int8_convrot")     # fewest bytes first
NL = chr(10)


class LoadError(Exception):
    """Loading was refused or failed. The message is written for the person at the node."""


# ---------------------------------------------------------------- planning

def strip_layout(tensors: dict, prefix: str, strip: bool = True) -> Plan:
    """A rename-only plan; with `strip`, keys lose `prefix` (bare module names, as recipes and stock expect)."""
    n = len(prefix) if strip else 0
    return plan_layout(tensors, {k: (k[n:] if n and k.startswith(prefix) else k) for k in tensors})


def recipe_for(fam, keep: tuple[str, ...], plan: Plan, notes: list[str], prefix: str = "") -> Recipe:
    """The family's recipe plus `keep`, or the generic rule (with a warning) for families without one."""
    if fam is not None and fam.recipe is not None:
        return fam.recipe.with_keep(keep)
    shapes = {j.dest[len(prefix):]: TensorSpec(j.dest, j.dtype, j.shape, "", 0, 0)
              for j in plan.jobs if j.dest.startswith(prefix)}
    notes.append("WARNING: no tested recipe for this family; using the generic rule. "
                 "Compare a generation against the source model before relying on the result.")
    return recipemod.generic(shapes).with_keep(keep)


def plan_component(comp: Component, fmt: str = KEEP, keep: tuple[str, ...] = (),
                   budget: int | None = None) -> tuple[Plan, list[str]]:
    """Plan layout and precision for one denoiser component, from headers only
    (format "fit" also measures every layer once; see plan_fit)."""
    fam = registry.family(comp.family)
    notes: list[str] = []
    if fmt == DEQUANT and not comp.quant.formats:
        raise LoadError(f"This model is not quantized ({comp.quant.label}); there is nothing to dequantize. "
                        "Set format to 'auto'.")
    if fmt not in (KEEP, DEQUANT) and (comp.quant.formats or any(k.endswith(QUANT_SUFFIXES) for k in comp.tensors)):
        raise LoadError(f"This model is already quantized ({comp.quant.label}). Quantizing it again would add "
                        "error on top of error. Start from the full-precision (BF16/FP16) model, or set format to 'auto'.")
    if fmt not in (KEEP, DEQUANT) and comp.quant.label.startswith("FP8"):
        raise LoadError("This model was already cast to FP8, which lost precision. Start from the BF16/FP16 "
                        "model, or set format to 'auto'.")
    try:
        strip = False
        if comp.layout == "diffusers":
            if fam is None or fam.layout is None:
                name = fam.label if fam else comp.family
                raise LoadError(f"TensorTears has no Diffusers -> ComfyUI key rules for '{name}' yet. "
                                "Look for a ComfyUI-format release of this model, or add a family plugin.")
            layout = fam.layout(comp.tensors)
            plan = plan_layout(comp.tensors, layout.key_map, unmapped=layout.unmapped, drop=layout.drop)
            check_complete(plan, layout.key_map)
            notes += layout.notes
        else:
            # A single native file that keeps its precision goes to the stock loader untouched;
            # everything else gets bare module names, which recipes and the stock loader expect.
            strip = bool(comp.prefix) and not (fmt == KEEP and len(comp.files) == 1)
            plan = strip_layout(comp.tensors, comp.prefix, strip)
        if fmt == DEQUANT:
            plan = plan_dequantize(plan, quantmod.marker_confs(comp), comp.prefix if strip else "")
            notes.append(f"Dequantized {plan.dequantized} layers to BF16. The rounding of the quantized model is "
                         "baked in: this is not the original full-precision model.")
        elif fmt == FIT:
            memo = cachemod.cache_key(comp, "fit errors", stock.versions())
            plan = plan_fit(plan, recipe_for(fam, keep, plan, notes), lambda k: read_tensor(comp.tensors[k]),
                            notes, budget, memo)
        elif fmt != KEEP:
            codec = registry.codecs().get(fmt)
            if codec is None:
                raise LoadError(f"Unknown target format '{fmt}'.")
            plan = plan_precision(plan, recipe_for(fam, keep, plan, notes), codec)
    except PlanError as e:
        label = fam.label if fam else comp.family
        raise LoadError(f"Cannot convert {label}: {e}") from e
    return plan, notes


# ---------------------------------------------------------------- fit my GPU (T5-3, W2-2)

RESERVE = 1536 << 20            # VRAM left for activations: the larger of this and 15 %


def fit_budget(vram: int) -> int | None:
    """Bytes of weights to aim for. Total, not free VRAM: free memory swings with whatever else
    ComfyUI holds (it unloads that for sampling), and the budget is part of the cache key."""
    return vram - max(RESERVE, int(vram * 0.15)) if vram else None


_ERRORS: dict[str, dict] = {}   # memo -> {"layer|codec": relative error}, mirrored on disk


def _error_table(memo: str, save: bool = False) -> dict:
    """Measured errors of one source, so a restart does not measure the model again."""
    if not memo:
        return {}
    try:
        path = os.path.join(stock.cache_dir(), f"fit_{memo}.json")
        if save:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(_ERRORS[memo], f)
            _trim_tables(os.path.dirname(path))
        elif memo not in _ERRORS:
            _ERRORS[memo] = read_json(path)
    except Exception:           # no ComfyUI user folder (CLI): remember for this process only
        pass
    return _ERRORS.setdefault(memo, {})


FIT_SPARE = 0.7                 # all-INT8 at most this share of the budget: skip measuring W4A8 / W6A8
FIT_TABLES = 32                # error tables kept (a few KB each); the oldest go first


def _trim_tables(folder: str, keep: int = FIT_TABLES) -> None:
    tables = sorted((os.path.getmtime(os.path.join(folder, n)), os.path.join(folder, n))
                    for n in os.listdir(folder) if n.startswith("fit_") and n.endswith(".json"))
    for _, path in tables[: max(0, len(tables) - keep)]:
        try:
            os.remove(path)
        except OSError:
            pass


def _float(job: Job, read: Callable):
    """The full-precision weight a job encodes, assembled like execute does."""
    sink = DictSink()
    execute(Plan([Job(job.dest, job.sources, job.dtype, job.shape)]), read, sink)
    return sink.state_dict[job.dest]


def plan_fit(plan: Plan, recipe: Recipe, read: Callable, notes: list[str], budget: int | None = None,
             memo: str = "") -> Plan:
    """Format "fit": per layer the smallest of W4A8 / W6A8 / INT8 whose measured error is within that
    codec's limit, upgraded where the byte budget allows; a layer none of them holds stays in source
    precision. Calibration-free: each wanted layer is encoded once per codec (errors kept per source).
    `budget` = bytes for the whole model; None = this GPU's VRAM (fit_budget); no GPU = best per layer."""
    ladder = [registry.codecs()[i] for i in FIT_LADDER]
    why = "given"
    if budget is None:
        dev = stock.device_info()
        budget, why = fit_budget(dev["vram"]), f"{dev['name']} {_gb(dev['vram'])} minus room for activations"
    if budget is not None:
        # INT8 everywhere fits with room to spare: no need to measure W4A8 / W6A8 on every layer; layers
        # over INT8's own limit are healed after encoding (back to BF16, twice the bytes: hence the 30 % spare).
        int8 = plan_precision(plan, recipe, ladder[-1])
        if int8.out_bytes <= budget * FIT_SPARE:
            int8.precision.codec, int8.precision.label = FIT, "Fit my GPU"
            notes.append(f"Fit my GPU: INT8 everywhere ({_gb(int8.out_bytes)}) fits the budget {_gb(budget)} ({why}).")
            return int8
    errors = _error_table(memo)
    known, options, fixed = len(errors), {}, 0
    for job in plan_precision(plan, recipe, ladder[-1]).jobs:
        if job.layer is None:
            fixed += job.out_bytes
            continue
        weight, opts = None, []
        for c in ladder:
            lp = c.plan(job.dtype, job.shape, recipe)
            if not hasattr(lp, "outputs"):
                continue
            key = f"{job.dest}|{c.id}"
            if key not in errors:
                weight = _float(job, read) if weight is None else weight
                errors[key] = c.encode(weight, lp)[1]
            if errors[key] <= c.max_error:
                # cost = relative error x weights: unweighted, the allocator buys cheap INT8 for small
                # layers and leaves the big MLPs at W4A8 (Anima at the W6A8 size: rel L2 0.146 vs 0.081)
                opts.append((c, Job(job.dest, job.sources, job.dtype, job.shape, c.id, lp).out_bytes,
                             errors[key] * job.shape[0] * job.shape[1]))
        options[job.dest] = opts or [(None, job.nbytes, 0.0)]
    if len(errors) > known:
        _error_table(memo, save=True)
    out = plan_precision(plan, recipe, ladder[-1], assign=allocate(options, None if budget is None else budget - fixed))
    out.precision.codec, out.precision.label = FIT, "Fit my GPU"
    if budget is None:
        notes.append("Fit my GPU: no CUDA GPU, so every layer gets its most precise format within the error limit.")
    elif out.out_bytes > budget:
        notes.append(f"WARNING: Fit my GPU: even the smallest mix ({_gb(out.out_bytes)}) exceeds the budget "
                     f"{_gb(budget)} ({why}); ComfyUI will offload part of the model while sampling.")
    else:
        notes.append(f"Fit my GPU: {_gb(out.out_bytes)} within the budget {_gb(budget)} ({why}).")
    return out


# ---------------------------------------------------------------- self-healing (T5-1)

class Stats(ExecStats):
    """ExecStats plus what self-healing changed. Each layer is judged by its own codec's limit."""

    def __init__(self, base: ExecStats):
        super().__init__()
        self.errors = base.errors
        self.healed: list[str] = []

    def lines(self, limit=None) -> list[str]:
        out = super().lines(float("inf"))
        if self.healed:
            out.append(f"Self-healed {len(self.healed)} layers over their format's error limit (the others stay as "
                       "encoded): " + "; ".join(self.healed[:4]) + (" ..." if len(self.healed) > 4 else "") + ".")
        return out


def heal(plan: Plan, read: Callable, stats: Stats) -> dict:
    """Encode each layer over its codec's `max_error` again with the next safer codec
    (W4A8 -> W6A8 -> INT8 -> source precision) until one holds it. No other layer is touched.
    Updates `plan` and `stats` in place; returns {output key: new tensor, or None = gone}."""
    codecs, p = registry.codecs(), plan.precision
    changes: dict = {}
    for i, job in enumerate(plan.jobs):
        c, err = codecs.get(job.codec), stats.errors.get(job.dest)
        if c is None or err is None or err <= c.max_error:
            continue
        weight, main, trail = _float(job, read), codecs.get(p.codec), [f"{c.label} {err:.3f}"]
        p.count(layer_tag(c, job.layer, main), -1)
        new, entries = Job(job.dest, job.sources, job.dtype, job.shape), {job.dest: weight}
        del stats.errors[job.dest]
        while c.safer:
            c = codecs[c.safer]
            lp = c.plan(job.dtype, job.shape, p.recipe)
            if not hasattr(lp, "outputs"):
                continue
            got, err = c.encode(weight, lp)
            trail.append(f"{c.label} {err:.3f}")
            if err <= c.max_error:
                new = Job(job.dest, job.sources, job.dtype, job.shape, c.id, lp)
                entries = {job.dest[: -len("weight")] + s: t for s, t in got.items()}
                if set(entries) != {k for k, _, _ in new.outputs}:     # the same guard as execute()
                    raise PlanError(f"'{job.dest}': {c.label} encoder produced {sorted(entries)}, "
                                    f"planned {sorted(k for k, _, _ in new.outputs)}.")
                stats.errors[job.dest] = err
                p.count(layer_tag(c, lp, main))
                p.bytes_after += new.out_bytes - job.out_bytes
                break
        else:
            trail.append("BF16" if job.dtype == "BF16" else "source precision")
            p.kept += 1
            p.bytes_before -= job.nbytes
            p.bytes_after -= job.out_bytes
        changes.update({k: None for k, _, _ in job.outputs})
        changes.update(entries)
        plan.jobs[i] = new
        stats.healed.append(job.dest[: -len(".weight")] + " " + " -> ".join(trail))
    return changes


# ---------------------------------------------------------------- running a plan

def run(plan: Plan, read: Callable, sink, progress, raw=None) -> Stats:
    """Execute a plan. A result kept in memory is healed right in the dict; files: write_file."""
    stats = Stats(execute(plan, read, sink, progress=progress, interrupt=stock.check_interrupt,
                          codecs=registry.codecs(), raw=raw, decoder=lambda conf, w, s: stock.dequantize(
                              conf, w, s, **{n: read(k) for n, k in conf.get("_extra", {}).items()})))
    if isinstance(sink, DictSink):
        for key, tensor in heal(plan, read, stats).items():
            if tensor is None:
                sink.state_dict.pop(key, None)
            else:
                sink.state_dict[key] = tensor
    return stats


def to_memory(plan: Plan, files: list[str], progress: Callable | None, raw=None):
    """Run a plan over lazily opened source files into a dict. Returns (state dict, metadata, stats).
    `raw` = key -> TensorSpec of those files turns on the read-ahead (P1)."""
    source, metadata = stock.open_lazy(files)
    sink = DictSink()
    stats = run(plan, source.__getitem__, sink, progress, raw=raw)
    return sink.state_dict, metadata, stats


def convert_component(comp: Component, fmt: str = KEEP, progress: Callable | None = None,
                      keep: tuple[str, ...] = ()):
    """Convert in memory (real-model scripts). Returns (state dict, metadata, plan, notes, stats)."""
    plan, notes = plan_component(comp, fmt, keep)
    sd, metadata, stats = to_memory(plan, comp.files, progress, raw=comp.tensors.__getitem__)
    return sd, metadata, plan, notes, stats


def check_loaded(model, complaints: list[str], notes: list[str], quiet: bool = False) -> None:
    if model is None:
        raise LoadError("ComfyUI did not recognise the converted model. The key rules for this "
                        "variant are incomplete; nothing was loaded.")
    missing = [c for c in complaints if c.startswith("unet missing")]
    if missing:
        raise LoadError("The converted model is missing weights the architecture needs, so it would "
                        f"produce garbage: {missing[0][:400]}")
    lost = [c for c in complaints if c.startswith("unet unexpected")
            and any(s in c for s in (".weight_scale", ".comfy_quant", ".input_scale"))]
    if lost:
        raise LoadError("Quantized layers lost their markers or scales on the way, so their weights would "
                        f"load as raw integers: {lost[0][:400]}")
    for c in complaints:
        notes.append("Loader note: " + c[:300])
    if not complaints and not quiet:
        notes.append("Stock loader accepted every key: nothing missing, nothing unexpected.")


# ---------------------------------------------------------------- files

def safe_name(name: str, limit: int = 120) -> str:
    name = re.sub(r"\.safetensors$", "", os.path.basename(name.strip().rstrip("/\\")))
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:limit] or "model"


def free_name(folder: str, stem: str) -> str:
    """Reserve a file name nobody else has. The empty placeholder is created exclusively, so two
    saves running at once cannot both pick the same name and overwrite each other."""
    os.makedirs(folder, exist_ok=True)
    n = 1
    while True:
        path = os.path.join(folder, stem + ("" if n == 1 else f"_{n:02d}") + ".safetensors")
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return path
        except FileExistsError:
            n += 1


def release_name(path: str) -> None:
    """Drop a placeholder from `free_name` that never received data."""
    try:
        if os.path.exists(path) and os.path.getsize(path) == 0:
            os.remove(path)
    except OSError:
        pass


def need_space(folder: str, nbytes: int, reserved: str = "") -> None:
    try:
        cachemod.Cache(folder).check_space(folder, nbytes)
    except OSError as e:
        if reserved:
            release_name(reserved)
        raise LoadError(str(e)) from e


def tt_metadata(plan: Plan, **extra: str) -> dict[str, str]:
    """The `tensortears.*` header entries every written file carries."""
    out = {"tensortears.version": __version__}
    out.update({"tensortears." + k: v for k, v in extra.items()})
    out["tensortears.recipe"] = plan.precision.recipe_origin if plan.precision else ""
    out["tensortears.quantized_layers"] = str(plan.precision.quantized if plan.precision else 0)
    return out


def write_file(plan: Plan, read: Callable, path: str, metadata: dict, progress: Callable | None, raw=None):
    """Stream the planned result into `path`, then probe it; a file that fails its check is removed.
    Layers over their error limit are healed in a second pass that copies every other tensor
    byte for byte from the first (the header is fixed once written)."""
    first = sink = SafetensorsStreamSink(path, [o for j in plan.jobs for o in j.outputs], metadata)
    try:
        stats = run(plan, read, sink, progress, raw=raw)
        changes = heal(plan, read, stats)
        if changes:
            need_space(os.path.dirname(path) or ".", plan.out_bytes)
            first.f.flush()
            sink = SafetensorsStreamSink(path, [o for j in plan.jobs for o in j.outputs],
                                         {**metadata, **tt_metadata(plan), "tensortears.healed": str(len(stats.healed))})
            outputs = [o for j in plan.jobs for o in j.outputs]
            for i, (key, dtype, shape) in enumerate(outputs):
                if i % 64 == 0:
                    stock.check_interrupt()
                    if progress:
                        progress(0, 0, f"Writing healed layers ({i}/{len(outputs)})")
                if changes.get(key) is not None:
                    sink.put(key, changes[key])
                else:
                    pos, n = first.slots[key][:2]
                    sink.put_raw(key, TensorSpec(key, dtype, shape, first.tmp, first.base + pos, first.base + pos + n))
            first.abort()                          # drops the first pass
        sink.finish()
        stats.removed = list(getattr(sink, "removed", None) or [])   # metadata the sink dropped (K1)
    except BaseException:
        sink.abort()
        first.abort()
        release_name(path)
        raise
    check = probe(path)
    if not check.ok:
        os.remove(path)
        raise LoadError("The file just written failed its own integrity check and was removed:" + NL * 2 + render(check))
    return stats


def convert_to_file(comp: Component, plan: Plan, path: str, key: str, source_path: str,
                    progress: Callable | None = None):
    """Stream the planned result into `path`. Source tensors are read with plain file I/O."""
    metadata = {k: v for k, v in comp.metadata.items() if not k.startswith("tensortears.")}
    if plan.dequantized:
        metadata.pop("_quantization_metadata", None)     # would re-declare layers that are float now
    metadata.update(tt_metadata(
        plan, key=key, source=os.path.basename(source_path.rstrip("/\\")),
        source_fingerprint=cachemod.source_fingerprint(comp),
        format=plan.precision.codec if plan.precision else
        ("bf16 dequantized from " + comp.quant.label if plan.dequantized else "layout only")))
    return write_file(plan, lambda k: read_tensor(comp.tensors[k]), path, metadata, progress,
                      raw=comp.tensors.__getitem__)


def cache_key(comp: Component, plan: Plan) -> str:
    return cachemod.cache_key(comp, plan.signature(), {"tensortears": __version__, **stock.versions()})


# ---------------------------------------------------------------- advice for the node face (W2-4, W5-3)

def advice(source, device: dict | None = None) -> list[str]:
    """GPU-aware lines: formats this device runs dequantized, and the result size per format.
    `source` is a Probe or a Component; `device` as compat.device_info() returns it. Headers only."""
    comp = getattr(source, "main", source)
    dev = stock.device_info() if device is None else device
    codecs, vram = registry.codecs(), dev.get("vram") or 0
    out = [f"Device: {dev.get('name', 'unknown')}" + (f", {_gb(vram)} VRAM." if vram else ", no CUDA GPU.")]
    emulated = set(dev.get("emulated") or ())
    slow = [c.label for c in codecs.values() if c.quant_format in emulated]
    if slow:
        out.append(f"{', '.join(slow)} run dequantized on this device: the file gets smaller, sampling not faster.")
    if comp is None:
        return out
    own = [quantmod.NICE.get(f, f) for f in comp.quant.formats if f in emulated]
    if own:
        out.append(f"This model's {', '.join(own)} layers run dequantized on this device.")
    sizes = {}
    for c in codecs.values():
        try:
            sizes[c.label] = plan_component(comp, c.id)[0].out_bytes
        except LoadError:                          # already quantized, no layout rules, ...
            pass
    if sizes:
        now = sum(t.nbytes for t in comp.tensors.values())
        out.append(f"Size now {_gb(now)}; as " + ", ".join(f"{k} {_gb(v)}" for k, v in sizes.items()) + ".")
        budget = fit_budget(vram)
        if budget:
            fits = [k for k, v in sizes.items() if v <= budget] or ["none; Fit my GPU mixes down to W4A8"]
            out.append(f"Weights budget on this GPU {_gb(budget)}; fits: {', '.join(fits)}.")
    return out


# ---------------------------------------------------------------- file to file, no model load (CLI)

def convert_file(source: str, out_path: str, fmt: str = KEEP, keep: tuple[str, ...] = (),
                 variant: str | None = None, progress: Callable | None = None, family: str = "") -> list[str]:
    """Convert a source to one safetensors file without loading the model. Returns report lines."""
    p = probe(source, variant=variant)
    if not p.ok:
        raise LoadError("This source cannot be converted as it is.\n\n" + render(p))
    comp = p.main
    if comp is None or comp.role != "diffusion_model":
        raise LoadError("Only diffusion models and Diffusers pipelines can be converted.\n\n" + render(p))
    if os.path.exists(out_path):
        raise LoadError(f"{out_path} already exists; choose another name.")
    if family:
        if registry.family(family) is None:
            raise LoadError(f"Unknown family '{family}' (--family).")
        comp.family, comp.family_source = family, "forced by --family"
    from .loading import open_source, write_source        # loading imports this module
    src = open_source(comp, fmt)                           # GGUF decode, stale markers, legacy scaled fp8
    plan, notes = plan_component(src.comp, src.fmt, keep)
    notes = src.notes + notes
    if plan.precision:
        notes = plan.precision.lines() + notes
    need_space(os.path.dirname(out_path) or ".", plan.out_bytes)
    started = time.time()
    stats = write_source(src, plan, out_path, cache_key(src.comp, plan), source, progress)
    notes.append(f"Layout: {plan.summary()}.")
    notes.append(f"Wrote {_gb(os.path.getsize(out_path))} to {out_path} in {time.time() - started:.0f}s.")
    if plan.precision:
        notes += stats.lines()
    return notes


# ---------------------------------------------------------------- results made from graph MODELs (L1)

def graph_key(identity: tuple[str, str], patches: str, fmt: str, keep: tuple[str, ...]) -> str:
    """Cache key of a conversion of a graph MODEL: its source file (stamp), how it was loaded, its weight
    patches (stock.patch_fingerprint), the target and the code that makes the bytes."""
    path, loader = identity
    info = {"stamp": stock.source_stamp(path), "loader": loader, "patches": patches, "fmt": fmt,
            "keep": sorted(keep), "versions": stock.versions(), "code": cachemod.code_fingerprint(),
            "tensortears": __version__}
    return hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:20]


def existing_result(path: str, key: str) -> bool:
    """A finished earlier conversion with the same key, still healthy."""
    if not os.path.isfile(path):
        return False
    manifest = read_json(path[: -len(".safetensors")] + ".json")
    if manifest.get("bytes") not in (None, os.path.getsize(path)):
        return False                               # changed after it was written
    check = probe(path)
    return check.ok and check.main is not None and check.main.metadata.get("tensortears.key") == key


def cached_write(key: str, nbytes: int, write: Callable[[str], object], manifest: dict):
    """Reuse or make one cache entry. `write(path)` must store `tensortears.key` = key in the header.
    Returns (path, reused, stats or None, notes); OSError when the cache disk is full."""
    store = cachemod.Cache(stock.cache_dir())
    path = store.path(key)
    if existing_result(path, key):
        store.lookup(key, os.path.getsize(path))
        return path, True, None, [f"Reused the earlier conversion from the cache: {path}"]
    notes = []
    evicted = store.make_room(nbytes)
    if evicted:
        notes.append(f"Cache limit {_gb(store.limit)}: removed {len(evicted)} least recently used entries.")
    store.check_space(store.root, nbytes)
    started = time.time()
    stats = write(path)
    store.write_manifest(key, {**manifest, "bytes": os.path.getsize(path), "tensortears": __version__,
                               "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    notes.append(f"Written to the conversion cache in {time.time() - started:.0f}s: {path}")
    return path, False, stats, notes
