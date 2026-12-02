"""Probe: turn a path into a description of what is there, from headers and configs only."""
from __future__ import annotations

import os

from ..compat import comfy as stock
from . import containers, quant, registry, roles
from .containers import ContainerError
from .state import ERROR, INFO, WARNING, Component, Issue, Probe, QuantSummary


def probe(path: str, variant: str | None = None) -> Probe:
    path = os.path.abspath(path)
    kind, issue = containers.sniff(path)
    p = Probe(path=path, container=kind)
    if issue:
        p.issues.append(issue)
    if kind == "safetensors":
        p.size = os.path.getsize(path)
        p.components["model"] = _file_component("model", [path])
    elif kind == "diffusers":
        _probe_pipeline(p, variant)
    elif kind == "diffusers_component":
        p.container = "diffusers"
        comp = _folder_component(os.path.basename(path), path, variant, hint_class="", hint_lib="")
        p.components[comp.name] = comp
        p.size = comp.size
    elif kind == "gguf":
        p.size = os.path.getsize(path)
        _probe_gguf(p)
    elif kind == "pickle":
        p.size = os.path.getsize(path)
        _, issues = containers.read_pickle_listing(path)
        p.issues.extend(issues)
    elif os.path.isfile(path):
        p.size = os.path.getsize(path)
    return p


# ---------------------------------------------------------------- single files

def _file_component(name: str, files: list[str]) -> Component:
    comp = Component(name=name, files=list(files))
    for f in files:
        try:
            tensors, metadata, issues = containers.read_safetensors(f)
        except ContainerError as e:
            comp.issues.append(e.issue)
            continue
        except OSError as e:
            comp.issues.append(Issue(ERROR, "unreadable", f"Cannot read {os.path.basename(f)}: {e}",
                                     "Check file permissions and that the disk is available."))
            continue
        dup = tensors.keys() & comp.tensors.keys()
        if dup:
            comp.issues.append(Issue(ERROR, "duplicate_keys", f"{len(dup)} keys appear in more than one shard.",
                                     "The shards do not belong together. Download the set again."))
        comp.tensors.update(tensors)
        if quant.QMETA in metadata and quant.QMETA in comp.metadata:     # header-only markers live per shard
            merged, clash = quant.merge_metadata(comp.metadata[quant.QMETA], metadata[quant.QMETA])
            metadata = {**metadata, quant.QMETA: merged}
            if clash:
                comp.issues.append(Issue(ERROR, "quant_metadata_conflict",
                                         f"{len(clash)} layers are declared differently by two shards: "
                                         + ", ".join(clash[:3]) + ".",
                                         "The shards do not belong together. Download the set again."))
        comp.metadata.update(metadata)
        tag = f"{os.path.basename(f)}: " if len(files) > 1 else ""
        comp.issues.extend(Issue(i.severity, i.code, tag + i.message, i.action) for i in issues)
    if comp.tensors:
        _classify(comp)
    return comp


def _classify(comp: Component, hint_role: str = "", hint_class: str = "") -> None:
    keys = set(comp.tensors)
    role, layout, prefix = roles.detect_role(keys)
    comp.role, comp.layout, comp.prefix = hint_role or role, layout, prefix
    quant.analyse(comp)

    if comp.role == "lora":
        return

    # Also asked for apparent text encoders: some denoisers are built from LLM-style layers
    # and only ComfyUI's multi-key signatures tell them apart.
    if comp.role in ("unknown", "diffusion_model", "checkpoint") or (comp.role == "text_encoder" and not hint_role):
        det = stock.detect_diffusion(comp.tensors, prefix, comp.metadata)
        if det and comp.role == "text_encoder":
            comp.role = "diffusion_model"
        if det:
            fam = registry.family_for_stock_class(det.config_class)
            comp.family = fam.id if fam else (det.image_model or det.config_class).lower()
            comp.variant = det.config_class
            comp.family_source = "stock ComfyUI detection"
            comp.layout = "native"
            if comp.role == "unknown":
                comp.role = "diffusion_model"
            return

    if comp.role in ("unknown", "text_encoder"):
        te = stock.detect_text_encoder(comp.tensors)
        if te:
            comp.role, comp.family, comp.family_source = "text_encoder", te.lower(), "stock ComfyUI detection"
            comp.layout = "native"
            return

    if comp.role in ("unknown", "diffusion_model", "checkpoint"):
        bare = {k[len(prefix):] for k in keys if k.startswith(prefix)} if prefix else keys
        fam = registry.family_for_diffusers_class(hint_class, bare) if hint_class else None
        how = f"Diffusers class {hint_class}" if fam else ""
        layout_guess = "diffusers" if fam else "unknown"
        if fam is None:
            fam, layout_guess = registry.family_by_keys(bare)
            how = "key fingerprint" if fam else ""
        if fam:
            comp.family, comp.family_source, comp.layout = fam.id, how, layout_guess
            if comp.role == "unknown":
                comp.role = "diffusion_model"
            if layout_guess == "diffusers" and fam.stock_diffusers == "same":
                comp.layout = "native"
        elif hint_class:
            comp.family, comp.family_source = hint_class, "Diffusers class (no family plugin)"
            comp.layout = "diffusers"

    if comp.role == "vae":
        _describe_vae(comp)


def _describe_vae(comp: Component) -> None:
    for key in ("decoder.conv_in.weight", "decoder.conv1.weight", "decoder.conv_in.conv.weight",
                "first_stage_model.decoder.conv_in.weight"):
        spec = comp.tensors.get(key)
        if spec is not None and len(spec.shape) >= 2:
            kind = "video" if len(spec.shape) == 5 else "image"
            comp.variant = f"{spec.shape[1]} latent channels, {kind}"
            return


# ---------------------------------------------------------------- Diffusers folders

def _role_from_class(name: str, lib: str, cls: str) -> str:
    low = cls.lower()
    if name.startswith(("transformer", "unet")) or "transformer2d" in low or "transformer3d" in low or low.startswith("unet"):
        return "diffusion_model"
    if name.startswith("vae") or low.startswith("autoencoder") or "vae" in low:
        return "vae"
    # By folder name, not by library: `image_encoder` is a transformers model too, and handing
    # it to the text-encoder loader would silently build a wrong CLIP.
    if name.startswith("text_encoder"):
        return "text_encoder"
    if name.startswith(("image_encoder", "feature_extractor")) or "vision" in low:
        return "image_encoder"
    if "controlnet" in low:
        return "controlnet"
    return ""


def _folder_component(name: str, folder: str, variant: str | None, hint_class: str, hint_lib: str) -> Component:
    files, issues, used = containers.resolve_component_files(folder, variant)
    st = [f for f in files if f.endswith(".safetensors")]
    comp = _file_component(name, st) if st else Component(name=name, files=files)
    comp.config = containers.read_json(os.path.join(folder, "config.json"))
    cls = hint_class or str(comp.config.get("_class_name", ""))
    comp.issues[:0] = issues
    if files and not st:
        comp.issues.append(Issue(WARNING, "pickle", f"{name}/ has only .bin/.pt weights; their keys cannot be listed safely.",
                                 "Prefer the safetensors variant of this repository."))
    for f in st:
        kind, issue = containers.sniff(f)
        if issue and kind != "safetensors" and not any(i.code == issue.code for i in comp.issues):
            comp.issues.append(Issue(issue.severity, issue.code, f"{os.path.basename(f)}: {issue.message}", issue.action))
    promised = containers.shard_index_keys(folder, st) if len(st) > 1 or any("-of-" in os.path.basename(f) for f in st) else None
    if promised is not None and comp.tensors:
        lost = promised - set(comp.tensors)
        extra = set(comp.tensors) - promised
        if lost:
            comp.issues.append(Issue(ERROR, "shard_keys_missing",
                                     f"{len(lost)} weights listed in the shard index are not in the shard files.",
                                     "A shard is incomplete or from another revision. Download the set again."))
        if extra:
            comp.issues.append(Issue(WARNING, "shard_keys_extra", f"{len(extra)} weights are not listed in the shard index."))
    if comp.tensors:
        role = _role_from_class(name, hint_lib, cls)
        _classify(comp, hint_role=role, hint_class=cls if role == "diffusion_model" else "")
    else:
        comp.role = _role_from_class(name, hint_lib, cls) or "unknown"
    if used:
        comp.variant = (comp.variant + ", " if comp.variant else "") + f"variant {used}"
    return comp


def _probe_pipeline(p: Probe, variant: str | None) -> None:
    index = containers.read_json(os.path.join(p.path, "model_index.json"))
    if not index:
        p.issues.append(Issue(ERROR, "bad_model_index", "model_index.json is unreadable.", "Download it again."))
        return
    p.pipeline_class = str(index.get("_class_name", ""))
    for name, entry in index.items():
        if name.startswith("_") or not isinstance(entry, list) or len(entry) != 2:
            continue
        lib, cls = entry
        if lib is None or cls is None:
            continue                              # component deliberately absent
        folder = os.path.join(p.path, name)
        lowcls = str(cls).lower()
        weightless = any(t in lowcls for t in ("tokenizer", "scheduler", "processor", "extractor"))
        if weightless:
            if not os.path.isdir(folder):
                p.issues.append(Issue(WARNING, "missing_part", f"{name}/ ({cls}) is listed in model_index.json but absent."))
            continue
        if not os.path.isdir(folder):
            p.missing_components.append(name)
            p.issues.append(Issue(ERROR, "missing_component", f"Component {name}/ ({cls}) is missing.",
                                  f"Download the {name}/ folder of this repository."))
            continue
        p.components[name] = _folder_component(name, folder, variant, str(cls), str(lib))
    p.size = sum(c.size for c in p.components.values())
    denoisers = [n for n, c in p.components.items() if c.role == "diffusion_model"]
    if len(denoisers) > 1:                        # e.g. Wan 2.2 A14B: high- and low-noise experts
        main = p.main.name if p.main and p.main.role == "diffusion_model" else denoisers[0]
        others = [n for n in denoisers if n != main]
        boundary = index.get("boundary_ratio")
        split = (f" model_index.json sets boundary_ratio {boundary}: {main}/ runs the high-noise steps, "
                 f"{others[0]}/ the low-noise steps." if boundary is not None and len(others) == 1 else "")
        p.issues.append(Issue(WARNING, "several_denoisers",
                              f"This pipeline has {len(denoisers)} denoisers ({', '.join(d + '/' for d in denoisers)});"
                              f" only {main}/ is loaded.{split}",
                              "For the other expert add a second Loader whose source is "
                              + " or ".join(os.path.join(p.path, n) for n in others) + "."))
    if not p.components:
        p.issues.append(Issue(ERROR, "no_components", "The pipeline has no weight components on disk.",
                              "Download the repository including its sub-folders."))


# ---------------------------------------------------------------- GGUF

def _probe_gguf(p: Probe) -> None:
    """Tensors under native keys with their GGML types; family and role the same way as for safetensors
    (stock detection on shapes, then key fingerprints), `general.architecture` as the fallback."""
    try:
        tensors, kv, issues = containers.read_gguf_native(p.path)
    except (ContainerError, OSError, UnicodeDecodeError, MemoryError, OverflowError) as e:
        p.issues.append(getattr(e, "issue", Issue(ERROR, "gguf_unreadable", f"Cannot read GGUF header: {e}", "Download the file again.")))
        return
    comp = Component(name="model", files=[p.path], tensors=tensors)
    arch = str(kv.get("general.architecture", ""))
    llm = arch in ("llama", "qwen2", "qwen2vl", "qwen3", "t5", "t5encoder", "gemma", "gemma3", "mistral", "clip")
    if tensors:
        _classify(comp, hint_role="text_encoder" if llm else "")
    comp.issues[:0] = issues
    if comp.family == "unknown" and arch:
        comp.family, comp.family_source = arch, "GGUF general.architecture"
    if comp.role in ("unknown", "checkpoint"):
        comp.role = "diffusion_model"
    comp.layout = comp.layout if comp.layout != "unknown" else "native"
    counts: dict[str, int] = {}
    for s in tensors.values():
        counts[s.dtype] = counts.get(s.dtype, 0) + 1
    main = max(counts, key=counts.get) if counts else "?"
    comp.quant = QuantSummary(label=f"GGUF {main}", formats={f"gguf:{k}": v for k, v in counts.items()},
                              stock_loadable=False)
    bad = sorted(k for k in counts if k not in containers.GGML_BLOCKS)     # the types gguf.py decodes
    if bad:
        comp.issues.append(Issue(WARNING, "gguf_type_unsupported",
                                 f"{sum(counts[k] for k in bad)} tensors use GGUF types TensorTears cannot decode "
                                 f"({', '.join(bad)}).", "Use the ComfyUI-GGUF loader nodes, or download the Q8_0, "
                                 "F16 or BF16 GGUF build (or the original safetensors) to convert it here."))
    elif comp.role == "diffusion_model":
        comp.issues.append(Issue(INFO, "gguf", "GGUF file: stock loaders cannot open it. TensorTears Loader decodes it "
                                 "to BF16 (and can quantize the result); quality stays bounded by the GGUF rounding.",
                                 "Pick it as the TensorTears Loader source."))
    else:
        comp.issues.append(Issue(INFO, "gguf", "GGUF text encoder: stock loaders cannot open it.",
                                 "Use 'CLIPLoader (GGUF)' from ComfyUI-GGUF."))
    comp.variant = (comp.variant + ", " if comp.variant else "") + f"{len(tensors)} tensors"
    p.components["model"] = comp
