"""Loader node, file or folder as source: probe, convert if needed, hand to the stock loaders."""
from __future__ import annotations

import inspect
import os
import time
from dataclasses import dataclass, field, replace
from typing import Callable

from . import __version__, pipeline
from .compat import comfy as stock
from .core import cache as cachemod
from .core import quant as quantmod
from .core import registry
from .core.containers import ContainerError, _gb
from .core.containers import read_json as containers_read_json
from .core.execute import DictSink
from .core.plan import Plan, PlanError
from .core.probe import probe
from .core.report import ROLE_NICE, render
from .core.state import Component, Probe
from .pipeline import (DEQUANT, FIT, KEEP, LoadError, cache_key, check_loaded, convert_to_file,
                       plan_component, run, tt_metadata, write_file)


@dataclass
class Loaded:
    model: object = None
    clip: object = None
    vae: object = None
    notes: list[str] = field(default_factory=list)        # what was done, for the report
    clip_reason: str = ""                                  # why clip is absent
    vae_reason: str = ""
    probe: Probe | None = None
    saved_path: str = ""
    fmt: str = KEEP

    def summary(self) -> str:
        """A few short lines for the node face: what it is, what was fixed, what to do next."""
        main = self.probe.main
        fam = registry.family(main.family)
        name = fam.label if fam else (main.family if main.family != "unknown" else "Model")
        shape = {"diffusers": "Diffusers folder", "gguf": "GGUF file",
                 "safetensors": "full checkpoint" if main.role == "checkpoint" else "single file"}
        where = shape.get(self.probe.container, self.probe.container)
        if len(main.files) > 1:
            where += f" in {len(main.files)} shards"
        lines = [f"{name} loaded.", f"Found:  {where}, {main.quant.label}, {_gb(self.probe.size)}"]

        fixed = []
        if len(main.files) > 1:
            fixed.append(f"joined {len(main.files)} shards")
        if main.layout == "diffusers":
            fixed.append("converted Diffusers layout to ComfyUI's")
        gguf = self.probe.container == "gguf"
        if gguf:                                   # provenance: the result is only as good as the GGUF
            fixed.append(f"decoded {main.quant.label} to BF16")
        if any(i.code == "stale_markers" for i in main.issues):
            fixed.append("ignored stale quantization markers")
        codec = registry.codecs().get(self.fmt)
        if codec:
            fixed.append(f"quantized to {codec.label}" + (f" (from the {main.quant.label})" if gguf else ""))
        elif self.fmt == FIT:                      # no single codec: the precision label of the plan
            fixed.append("quantized per layer by Fit my GPU (W4A8 / W6A8 / INT8)"
                         + (f" (from the {main.quant.label})" if gguf else ""))
        elif self.fmt == DEQUANT and not gguf:
            fixed.append("dequantized to BF16")
        if main.role == "checkpoint" and (codec or self.fmt == FIT):
            fixed[-1] = fixed[-1].replace("quantized", "quantized the diffusion model", 1)
            fixed.append("text encoder and VAE kept as loaded")
        lines.append("Fixed:  " + ", ".join(fixed) if fixed else "Fixed:  nothing needed fixing")
        if self.saved_path:                                # always the conversion cache
            lines.append(f"Cache:  {self.saved_path}, reused on the next run")
            lines.append("        -> for a normal model file connect MODEL to 'TensorTears Save'")
        missing = [n for n, v in (("CLIP", self.clip), ("VAE", self.vae)) if v is None]
        if missing:
            nodes = " and ".join({"CLIP": "'Load CLIP'", "VAE": "'Load VAE'"}[m] for m in missing)
            lines.append(f"Next:   add {nodes} - this source has no {' / '.join(missing)}")
        else:
            lines.append("Ready:  MODEL, CLIP and VAE")
        lines += [n for n in self.notes if n.startswith("WARNING")]
        return chr(10).join(lines)

    def report(self) -> str:
        return (self.summary() + "\n\n" + render(self.probe)
                + "\n\nLoader:\n" + "\n".join(f"  {n}" for n in self.notes))


def _phase(progress: Callable | None, text: str) -> None:
    """Say what happens between and after the counted steps: `progress(0, 0, text)` moves no bar."""
    if progress:
        progress(0, 0, text)


def _existing(path: str, key: str) -> bool:
    """A finished earlier conversion with the same key, still healthy (shared with saving once L1 lands)."""
    shared = getattr(pipeline, "existing_result", None)
    if shared is not None:
        return shared(path, key)
    if not os.path.isfile(path):
        return False
    manifest = containers_read_json(path[: -len(".safetensors")] + ".json")
    if manifest.get("bytes") not in (None, os.path.getsize(path)):
        return False                               # changed after it was written
    check = probe(path)
    return check.ok and check.main is not None and check.main.metadata.get("tensortears.key") == key


# ---------------------------------------------------------------- the source side

@dataclass
class Source:
    """A component as planning sees it, and how to read its tensors."""
    comp: Component                                 # what planning sees
    read: Callable | None = None                   # key -> tensor; None = the safetensors files themselves
    alias: dict[str, str] = field(default_factory=dict)    # view key -> key in the files
    notes: list[str] = field(default_factory=list)
    fmt: str = KEEP                                 # the target format to plan with
    changed: bool = False                          # differs from the files: never hand them to stock as they are


def open_source(comp: Component, fmt: str) -> Source:
    """GGUF is decoded to a float source; stale markers are dropped; legacy 'scaled fp8' is read in
    today's names when dequantizing. Everything else is planned from the files as they are."""
    if any(k.startswith("gguf:") for k in comp.quant.formats):
        from . import gguf                         # torch, only when a GGUF is actually loaded
        try:
            view, read = gguf.float_view(comp)
        except ContainerError as e:
            raise LoadError(f"{e.issue.message} {e.issue.action}") from e
        label = comp.quant.label
        notes = [f"Decoded from {label}: the result can be no better than the GGUF's own rounding."]
        if fmt not in (KEEP, DEQUANT) and not gguf.is_lossless(comp):
            notes.append(f"WARNING: re-quantized from {label}, which is already rounded; the two errors add up. "
                         "Compare a generation against the GGUF before relying on it.")
        # 'BF16' and 'auto' mean the same here: decoding is the conversion
        return Source(view, read, notes=notes, fmt=KEEP if fmt == DEQUANT else fmt, changed=True)
    try:
        found = quantmod.plain_view(comp, dequantize=fmt == DEQUANT)
    except PlanError as e:
        raise LoadError(str(e)) from e
    if found:
        view, alias, notes = found
        return Source(view, alias=alias, notes=notes, fmt=fmt, changed=True)
    return Source(comp, fmt=fmt)


def _metadata(src: Source, plan: Plan) -> dict:
    try:
        return quantmod.metadata_for(src.comp.metadata, plan)
    except PlanError as e:
        raise LoadError(str(e)) from e


def source_to_memory(src: Source, plan: Plan, progress: Callable | None):
    """Run a plan into a dict. Safetensors stay file-backed views; header metadata follows the plan (T4-3).
    Returns (state dict, metadata, stats)."""
    read, raw = src.read, None
    if read is None:                               # file-backed: specs turn on the read-ahead (P1)
        sd, _ = stock.open_lazy(src.comp.files)
        alias = src.alias
        read = (lambda k: sd[alias.get(k, k)]) if alias else sd.__getitem__
        raw = src.comp.tensors.__getitem__
    metadata = _metadata(src, plan)
    sink = DictSink()
    stats = run(plan, read, sink, progress, raw=raw)
    return sink.state_dict, metadata, stats


def write_source(src: Source, plan: Plan, path: str, key: str, source_path: str, progress: Callable | None):
    """Stream the planned result into `path`; header metadata follows the plan (T4-3)."""
    comp = replace(src.comp, metadata=_metadata(src, plan))
    if src.read is None:                           # spec-based reads: views keep their file spans
        return convert_to_file(comp, plan, path, key, source_path, progress)
    metadata = tt_metadata(plan, key=key, source=os.path.basename(source_path.rstrip("/\\")),
                           source_fingerprint=cachemod.source_fingerprint(comp),
                           format=plan.precision.codec if plan.precision else comp.quant.label)
    return write_file(plan, src.read, path, metadata, progress)


def _load_denoiser(comp: Component, source_path: str, fmt: str, persist: str, progress: Callable | None,
                   disable_dynamic: bool = False, keep: tuple[str, ...] = (), variant: str | None = None):
    """Returns (model, notes, saved path). Chooses the cheapest route that is known to be correct."""
    fam = registry.family(comp.family)
    src = open_source(comp, fmt)

    # Classic UNets: ComfyUI converts their Diffusers layout by a config-matching path of its own
    # that has no fused tensors to get wrong. Assemble and hand over.
    if fmt == KEEP and not src.changed and comp.layout == "diffusers" and fam is not None and fam.layout is None \
            and fam.stock_diffusers == "converts":
        if comp.quant.formats:
            raise LoadError("This Diffusers-layout model is already quantized; its scales cannot follow the key "
                            "conversion. Use the full-precision model.")
        sd, metadata = stock.open_lazy(comp.files)
        model, complaints = stock.load_diffusion_state_dict(sd, metadata, disable_dynamic)
        notes = [f"Assembled {len(comp.files)} files; key layout converted by ComfyUI's own rules."]
        check_loaded(model, complaints, notes)
        return model, notes, ""

    plan, notes = plan_component(src.comp, src.fmt, keep)
    notes = src.notes + notes
    if plan.is_noop and len(comp.files) == 1 and not src.changed:
        model, complaints = stock.load_diffusion_file(comp.files[0], disable_dynamic)
        notes = ["Loaded by the stock loader; no conversion needed."] + notes
        check_loaded(model, complaints, notes, quiet=True)
        return model, notes, ""

    work = []
    if comp.layout == "diffusers":
        work.append(f"Diffusers -> native: {plan.summary()}.")
    elif len(comp.files) > 1:
        work.append(f"Assembled {len(comp.files)} shards; keys already in native layout.")
    if plan.precision:
        work += plan.precision.lines()
        p = plan.precision
        work.append(f"Quantized layers shrink from {_gb(p.bytes_before)} to {_gb(p.bytes_after)}; "
                    f"whole model {_gb(plan.out_bytes)}.")
        if str(stock.compute_device()) != "cuda":
            work.append("WARNING: no CUDA device; conversion runs on CPU and the result will be executed dequantized.")
    notes = work + notes

    # Where the result lives is decided here, not by the user: see cachemod.result_home.
    mode, why = persist, "requested"
    if persist == "auto":
        mode, why = cachemod.result_home(plan.precision is not None or bool(plan.dequantized) or src.read is not None, 0, 0)
    store = cachemod.Cache(stock.cache_dir())
    key = path = ""
    reuse = False
    if mode == "cache":
        key = cache_key(src.comp, plan)
        path = store.path(key)
        reuse = _existing(path, key)
        if not reuse:
            try:
                evicted = store.make_room(plan.out_bytes)
                if evicted:
                    notes.append(f"Cache limit {_gb(store.limit)}: removed {len(evicted)} least recently used entries.")
                store.check_space(store.root, plan.out_bytes)
            except OSError as full:
                try:
                    mode, why = cachemod.result_home(True, plan.out_bytes, stock.free_ram(), str(full))
                except OSError as both:
                    raise LoadError(str(both)) from both
                notes.append(f"WARNING: {full} The result stays in memory, so it is converted again after "
                             "a restart. Free disk space to keep it.")

    started = time.time()
    if mode == "memory":
        sd, metadata, stats = source_to_memory(src, plan, progress)
        model, complaints = stock.load_diffusion_state_dict(sd, metadata, disable_dynamic)
        notes.append(f"Kept in memory ({why}); nothing written to disk. Took {time.time() - started:.0f}s.")
        if plan.precision:
            notes += stats.lines()
        check_loaded(model, complaints, notes)
        return model, notes, ""

    if reuse:
        store.lookup(key, os.path.getsize(path))
        notes.append(f"Reused the earlier conversion from the cache: {path}")
    else:
        stats = write_source(src, plan, path, key, source_path, progress)
        store.write_manifest(key, {"source": source_path, "format": fmt, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                   "bytes": os.path.getsize(path), "tensortears": __version__})
        notes.append(f"Written to the conversion cache ({why}) in {time.time() - started:.0f}s: {path}")
        if plan.precision:
            notes += stats.lines()
    model = None
    _phase(progress, "Opening the converted model in ComfyUI")
    try:
        try:
            model, complaints = stock.load_diffusion_file(path, disable_dynamic)
        except Exception as e:                     # stock raises when it cannot tell what the model is
            raise LoadError(f"ComfyUI could not load the converted file ({e}). It was removed; the key rules "
                            "or the recipe for this variant are incomplete.") from e
        check_loaded(model, complaints, notes, quiet=True)
    except LoadError:
        del model
        try:
            os.remove(path)                        # a file the loader rejects must not be reused
        except OSError:
            pass
        raise
    notes.append("Loaded from the written file by the stock loader.")
    # Rebuild through this pipeline, not from the bare path: a cache entry may be evicted
    # while clones of the model are still alive.
    stock.set_reload(model, _reload_denoiser, (source_path, variant, fmt, keep, mode))
    return model, notes, path


def _reload_denoiser(path: str, variant, fmt: str, keep: tuple[str, ...] = (), persist: str = "memory",
                     disable_dynamic: bool = False):
    p = probe(path, variant=variant)
    comp = denoiser_part(p.main) if p.main.role == "checkpoint" else p.main
    return _load_denoiser(comp, path, fmt, persist, None, disable_dynamic, keep, variant)[0]


# Top-level checkpoint keys stock configures the diffusion model from (ComfyUI 0.46 supported_models.SDXL.model_type):
# without them a v-prediction / ZTSNR / EDM checkpoint would load as eps and generate garbage. The stock
# diffusion-model loader reads them at the top level of a bare-name file as well, so they are carried there as they are
# (tiny, no ".weight": never quantized).
SAMPLING_MARKERS = ("v_pred", "ztsnr", "edm_mean", "edm_std", "edm_vpred.sigma_max", "edm_vpred.sigma_min")
# Weights outside the diffusion model that stock builds it from (Stable Zero123, Stable Audio 3 get_model).
OUTSIDE_WEIGHTS = ("cc_projection.", "conditioner.conditioners.seconds_total.",
                   "conditioner.conditioners.prompt.padding_embedding")


def denoiser_part(comp: Component) -> Component:
    """The diffusion model inside a full checkpoint, as its own component: only its tensors (still prefixed;
    planning strips the prefix) plus the sampling markers, its own precision summary. Reads stay spans of the
    checkpoint file."""
    outside = next((k for k in comp.tensors if k.startswith(OUTSIDE_WEIGHTS)), None)
    if outside:
        raise LoadError(f"This checkpoint's diffusion model needs weights stored outside it ({outside}), which only "
                        "the stock checkpoint loader passes on. Load it with format 'auto'.")
    tensors = {k: v for k, v in comp.tensors.items() if k.startswith(comp.prefix) or k in SAMPLING_MARKERS}
    part = replace(comp, tensors=tensors, role="diffusion_model", issues=[])
    quantmod.analyse(part)                         # a float denoiser beside an FP8 text encoder is still float
    return part


def _checkpoint_clip_vae(path: str):
    """CLIP and VAE of a checkpoint. Stock skips the UNet when asked (L1: load_checkpoint(output_model=));
    an older compat layer loads it too and it is dropped at once."""
    if "output_model" in inspect.signature(stock.load_checkpoint).parameters:
        return stock.load_checkpoint(path, output_model=False)[1:]
    return stock.load_checkpoint(path)[1:]


def _headline(p: Probe) -> str:
    """The first thing the user reads in the error dialog: what is wrong and what to do."""
    first = next((i for i in p.all_issues() if i.severity == "error"), None)
    if first is None:
        return "This source cannot be loaded as it is."
    return first.message + (" " + first.action if first.action else "")


def load(path: str, fmt: str = KEEP, persist: str = "auto", variant: str | None = None,
         progress: Callable | None = None, keep: tuple[str, ...] = ()) -> Loaded:
    p = probe(path, variant=variant)
    out = Loaded(probe=p, fmt=fmt)
    if not p.ok:
        raise LoadError(_headline(p) + chr(10) * 2 + render(p))
    main = p.main
    if main is None:
        raise LoadError("Nothing loadable was found.\n\n" + render(p))
    if p.container != "gguf" and not main.quant.stock_loadable:     # GGUF is decoded by open_source
        raise LoadError(f"{main.quant.label} is not a format stock ComfyUI can run; use the loader made for it.\n\n" + render(p))

    if p.container == "safetensors" and main.role == "checkpoint":
        if fmt == KEEP:
            out.model, out.clip, out.vae = stock.load_checkpoint(path)
            out.notes.append("Full checkpoint loaded by the stock loader.")
            return out
        if fmt == DEQUANT:
            raise LoadError("Dequantizing a full checkpoint is not supported. Load it with format 'auto'.")
        # The denoiser inside is converted like a diffusion-model file (streamed from the checkpoint,
        # cached, 'fit' included); the text encoder and VAE come from the stock loader as they are.
        part = denoiser_part(main)
        out.model, notes, out.saved_path = _load_denoiser(part, path, fmt, persist, progress, keep=keep, variant=variant)
        out.notes += notes
        markers = [k for k in SAMPLING_MARKERS if k in part.tensors]
        if markers:
            out.notes.append(f"Kept the checkpoint's sampling markers ({', '.join(markers)}) with the diffusion model, "
                             "so ComfyUI sets up its prediction type as the stock checkpoint loader would.")
        if fmt != FIT and out.saved_path and os.path.getsize(out.saved_path) > 0.8 * part.size:   # T3-2: SD1.5/SDXL UNets
            out.notes.append(f"WARNING: the diffusion model shrank only from {_gb(part.size)} to "
                             f"{_gb(os.path.getsize(out.saved_path))}: most of its weights are convolutions, "
                             "which stay in their precision.")
        if not out.saved_path and getattr(out.model, "cached_patcher_init", None) is None:
            stock.set_reload(out.model, _reload_denoiser, (path, variant, fmt, keep, "memory"))
        _phase(progress, "Loading the checkpoint's text encoder and VAE")
        out.clip, out.vae = _checkpoint_clip_vae(path)
        out.notes.append("Text encoder and VAE loaded from the checkpoint by the stock loader, in their own precision.")
        return out
    if main.role != "diffusion_model":
        raise LoadError(f"This is a {ROLE_NICE.get(main.role, main.role)}, not a diffusion model. "
                        "TensorTears Loader loads diffusion models and pipelines.\n\n" + render(p))

    out.model, notes, out.saved_path = _load_denoiser(main, path, fmt, persist, progress, keep=keep, variant=variant)
    out.notes += notes
    # e.g. Wan 2.2: the second expert needs its own Loader; shown on the node face
    out.notes += [f"WARNING: {i.message} {i.action}" for i in p.issues if i.code == "several_denoisers"]
    if not out.saved_path and getattr(out.model, "cached_patcher_init", None) is None:
        stock.set_reload(out.model, _reload_denoiser, (path, variant, fmt, keep, "memory"))

    if p.container != "diffusers" or len(p.components) == 1:
        out.clip_reason = out.vae_reason = ("The source holds only the diffusion model. Load the text encoder "
                                            "and VAE with the stock 'Load CLIP' and 'Load VAE' nodes.")
        return out

    fam = registry.family(main.family)
    vae = next((c for n, c in p.components.items() if c.role == "vae"), None)
    if vae is None:
        out.vae_reason = "The pipeline folder has no VAE component."
    else:
        _phase(progress, f"Loading VAE ({vae.name}/, {_gb(vae.size)})")
        try:
            out.vae = stock.load_vae(vae.files)
            out.notes.append(f"VAE loaded from {vae.name}/.")
        except Exception as e:  # a VAE the stock code cannot read must not cost the user the model
            out.vae_reason = f"ComfyUI could not load {vae.name}/ ({e}). Use a ComfyUI-format VAE with 'Load VAE'."
            out.notes.append("VAE not loaded: " + out.vae_reason)

    extra = [n for n, c in p.components.items() if c.role == "image_encoder"]
    if extra:
        out.notes.append(f"{', '.join(x + '/' for x in extra)} is an image encoder: load it with 'Load CLIP Vision' if the "
                         "workflow needs it.")
    tes = [c for n, c in sorted(p.components.items()) if c.role == "text_encoder" and c.tensors]
    if not tes:
        out.clip_reason = "The pipeline folder has no text encoder weights."
    elif fam is None or not fam.clip_type:
        out.clip_reason = "TensorTears does not know which CLIP type this family uses. Load the text encoder with 'Load CLIP'."
    else:
        _phase(progress, "Loading text encoder (" + ", ".join(f"{c.name}/ {_gb(c.size)}" for c in tes) + ")")
        try:
            out.clip = stock.load_text_encoders([c.files for c in tes], fam.clip_type)
            out.notes.append("Text encoders loaded from " + ", ".join(c.name + "/" for c in tes) + ".")
        except Exception as e:
            out.clip_reason = f"ComfyUI could not load the pipeline's text encoders ({e}). Use 'Load CLIP'."
            out.notes.append("Text encoders not loaded: " + out.clip_reason)
    return out
