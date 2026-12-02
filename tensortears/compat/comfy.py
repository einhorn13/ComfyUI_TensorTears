"""The only module that touches ComfyUI internals.

Everything else asks questions through these functions, so a ComfyUI update can break
this file and nothing more. Every function degrades to "don't know" outside ComfyUI.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Mapping

from ..core.execute import dtype_code
from ..core.quant import PACKED_BITS
from ..core.roles import HOME
from ..core.state import TensorSpec, torch_dtype

SOURCE_FOLDERS = tuple(folder for folder, _loader in HOME.values())


@dataclass(frozen=True)
class StockDetection:
    config_class: str        # e.g. "Flux2", "WAN22_T2V"
    image_model: str         # unet_config["image_model"], "" for classic UNets
    unet_config: dict


@lru_cache(maxsize=1)
def available() -> bool:
    try:
        import comfy.model_detection  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def versions() -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        import comfyui_version
        out["comfyui"] = comfyui_version.__version__
    except Exception:
        pass
    try:
        from importlib.metadata import version
        out["comfy_kitchen"] = version("comfy-kitchen")
    except Exception:
        pass
    return out


def _meta_state_dict(tensors: Mapping[str, TensorSpec]) -> dict:
    """Shape-only stand-ins so stock detection runs without reading a single weight."""
    import torch
    return {k: torch.empty(s.shape, dtype=torch_dtype(s.dtype), device="meta") for k, s in tensors.items()}


class _Quiet:
    """Stock detection logs 'no match' errors while probing; a probe is not an error."""

    def __enter__(self):
        self.level = logging.root.level
        logging.root.setLevel(logging.CRITICAL)

    def __exit__(self, *exc):
        logging.root.setLevel(self.level)


def detect_diffusion(tensors: Mapping[str, TensorSpec], prefix: str = "",
                     metadata: Mapping[str, str] | None = None) -> StockDetection | None:
    """Ask stock ComfyUI which diffusion model this is, in native layout."""
    if not available():
        return None
    import comfy.model_detection as md
    try:
        sd = _meta_state_dict(tensors)
        with _Quiet():
            unet_config = md.detect_unet_config(sd, prefix, metadata=dict(metadata or {}))
            if unet_config is None:
                return None
            config = md.model_config_from_unet_config(unet_config, sd, prefix)
    except Exception as e:  # detection that needs real values, or API drift
        logging.debug("TensorTears: stock detection failed: %s", e)
        return None
    if config is None:
        return None
    return StockDetection(type(config).__name__, str(unet_config.get("image_model", "")), dict(unet_config))


def detect_text_encoder(tensors: Mapping[str, TensorSpec]) -> str | None:
    if not available():
        return None
    try:
        import comfy.sd
        with _Quiet():
            te = comfy.sd.detect_te_model(_meta_state_dict(tensors))
        return te.name if te is not None else None
    except Exception as e:
        logging.debug("TensorTears: stock text-encoder detection failed: %s", e)
        return None


def located_in(path: str) -> list[str]:
    """Names of the registered model folders that contain `path`."""
    try:
        import folder_paths
    except Exception:
        return []
    real = os.path.normcase(os.path.realpath(path))
    hits = []
    for name in list(folder_paths.folder_names_and_paths.keys()):
        for root in folder_paths.get_folder_paths(name):
            base = os.path.normcase(os.path.realpath(root))
            if real.startswith(base + os.sep) and name not in hits:
                hits.append(name)
    return hits


def list_sources() -> list[str]:
    """One list for the node widget: model files of every role plus Diffusers folders."""
    import folder_paths
    out: list[str] = []
    for root in folder_paths.get_folder_paths("diffusers"):
        if not os.path.isdir(root):
            continue
        for cur, dirs, files in os.walk(root, followlinks=True):
            if "model_index.json" in files:
                out.append("diffusers/" + os.path.relpath(cur, root).replace("\\", "/"))
                dirs[:] = []
    for folder in SOURCE_FOLDERS:
        try:
            out.extend(f"{folder}/{name}".replace("\\", "/") for name in folder_paths.get_filename_list(folder))
        except Exception:
            continue
    return out


def resolve_source(source: str) -> str:
    """Turn a widget value back into an absolute path."""
    import folder_paths
    folder, _, name = source.partition("/")
    if folder == "diffusers":
        for root in folder_paths.get_folder_paths("diffusers"):
            cand = os.path.join(root, name)
            if os.path.isdir(cand):
                return cand
        raise FileNotFoundError(f"Diffusers folder not found: {name}")
    path = folder_paths.get_full_path(folder, name)
    if path is None:
        raise FileNotFoundError(f"{name} is no longer in models/{folder}. Refresh the node list.")
    return path


# ---------------------------------------------------------------- conversion and loading

def stock_key_map(name: str, config: dict) -> dict:
    """One of ComfyUI's `*_to_diffusers` maps: diffusers key -> native key or (key, slice, fn)."""
    import comfy.utils
    fn = getattr(comfy.utils, name, None)
    if fn is None:
        raise RuntimeError(f"This ComfyUI version has no key map '{name}'. Update ComfyUI or TensorTears.")
    return fn(config, output_prefix="")


def open_lazy(files: list[str]) -> tuple[dict, dict]:
    """Open weight files the stock way: tensors stay views of the files until used."""
    import comfy.utils
    sd, metadata = {}, {}
    for f in files:
        part, meta = comfy.utils.load_torch_file(f, return_metadata=True)
        sd.update(part)
        metadata.update(meta or {})
    return sd, metadata


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.lines: list[str] = []

    def emit(self, record):
        try:
            msg = record.getMessage()
        except Exception:
            return
        if msg.startswith(("unet missing", "unet unexpected", "left over keys")):
            self.lines.append(msg)


def load_diffusion_state_dict(sd: dict, metadata: dict | None = None, disable_dynamic: bool = False):
    """Hand a native-layout state dict to the stock loader. Returns (model or None, loader complaints)."""
    import comfy.sd
    cap = _Capture()
    logging.root.addHandler(cap)
    try:
        model = comfy.sd.load_diffusion_model_state_dict(sd, model_options={}, metadata=metadata or None,
                                                         disable_dynamic=disable_dynamic)
    finally:
        logging.root.removeHandler(cap)
    return model, [line for line in cap.lines if not line.rstrip().endswith(("[]", "dict_keys([])"))]


def load_diffusion_file(path: str, disable_dynamic: bool = False):
    """Stock file load. Returns (model, loader complaints) like `load_diffusion_state_dict`."""
    import comfy.sd
    cap = _Capture()
    logging.root.addHandler(cap)
    try:
        model = comfy.sd.load_diffusion_model(path, disable_dynamic=disable_dynamic)
    finally:
        logging.root.removeHandler(cap)
    return model, [line for line in cap.lines if not line.rstrip().endswith(("[]", "dict_keys([])"))]


def load_checkpoint(path: str, output_model: bool = True):
    """(MODEL, CLIP, VAE) of a full checkpoint; MODEL is None with `output_model=False` (CLIP and VAE only)."""
    import comfy.sd
    import folder_paths
    out = comfy.sd.load_checkpoint_guess_config(path, output_vae=True, output_clip=True, output_model=output_model,
                                                embedding_directory=folder_paths.get_folder_paths("embeddings"))
    return out[0], out[1], out[2]


def load_vae(files: list[str]):
    import comfy.sd
    sd, metadata = open_lazy(files)
    vae = comfy.sd.VAE(sd=sd, metadata=metadata or None)
    vae.throw_exception_if_invalid()
    return vae


def load_text_encoders(file_groups: list[list[str]], clip_type: str):
    import comfy.sd
    import folder_paths
    ctype = getattr(comfy.sd.CLIPType, clip_type, None)
    if ctype is None:
        raise RuntimeError(f"Unknown CLIP type '{clip_type}'.")
    # Same preparation as comfy.sd.load_clip: legacy quant markers converted, embedded tokenizers collected.
    import comfy.utils
    dicts, tokenizer_data = [], {}
    for files in file_groups:
        sd, metadata = open_lazy(files)
        sd, metadata = comfy.utils.convert_old_quants(sd, model_prefix="", metadata=metadata)
        for k, v in (metadata or {}).items():
            if k.endswith("_tokenizer_json"):
                tokenizer_data[k] = v
        dicts.append(sd)
    return comfy.sd.load_text_encoder_state_dicts(state_dicts=dicts, clip_type=ctype, tokenizer_data=tokenizer_data,
                                                  embedding_directory=folder_paths.get_folder_paths("embeddings"))


def set_reload(model, factory, args: tuple) -> None:
    """Tell the patcher how to rebuild itself; needed for non-dynamic clones and multi-GPU."""
    model.cached_patcher_init = (factory, args)


def check_interrupt() -> None:
    import comfy.model_management
    comfy.model_management.throw_exception_if_processing_interrupted()


def blocker(message: str):
    """An output that stops downstream nodes with a readable reason instead of a crash."""
    from comfy_execution.graph_utils import ExecutionBlocker
    return ExecutionBlocker(message)


# ---------------------------------------------------------------- quantization, memory, places

def compute_device():
    import torch
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def quantize(layout: str, weight, **kwargs) -> tuple[dict, float]:
    """Quantize one float weight with ComfyUI's own quantizer.

    Returns ({"weight": ..., "weight_scale": ...} on CPU, relative reconstruction error).
    The error is measured against the source while both are still on the device.
    """
    import torch
    from comfy.quant_ops import QuantizedTensor
    dev = compute_device()
    w = weight.to(dev)
    if w.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        w = w.to(torch.float32)
    ref = w.to(torch.float32)
    if not bool(torch.isfinite(ref).all()):
        raise ValueError("the source weight contains NaN or Inf")
    denom = float(torch.linalg.vector_norm(ref))
    if denom == 0 and kwargs.get("scale") == "recalculate":
        kwargs = {**kwargs, "scale": 1.0}          # an all-zero layer would get scale 0 and decode to NaN
    qt = QuantizedTensor.from_float(w, layout, **kwargs)
    back = qt.dequantize().to(torch.float32)
    entries = {k[len("x."):]: v.detach().to("cpu").contiguous() for k, v in qt.state_dict("x.weight").items()}
    scales_ok = all(bool(torch.isfinite(v.float()).all()) for k, v in entries.items() if k != "weight" and v.is_floating_point())
    if not scales_ok or not bool(torch.isfinite(back).all()):
        raise ValueError("quantization produced NaN or Inf")
    err = float(torch.linalg.vector_norm(back - ref)) / denom if denom > 0 else 0.0
    del qt, ref, back, w
    return entries, err


def device_info() -> dict:
    """The sampling device: name, total VRAM in bytes (0 = none) and the stock quant formats
    it runs dequantized (ops.get_disabled_quant_formats, missing in older cores). W2-4, W5-3."""
    info = {"name": "CPU", "vram": 0, "emulated": set()}
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(torch.cuda.current_device())
            info.update(name=p.name, vram=int(p.total_memory))
    except Exception:
        pass
    try:
        import comfy.model_management as mm
        import comfy.ops as ops
        disabled = getattr(ops, "get_disabled_quant_formats", None)
        if disabled is not None:
            info["emulated"] = set(disabled(mm.get_torch_device()))
    except Exception:            # no ComfyUI here (CLI): nothing known about emulation
        pass
    return info


def free_ram() -> int:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return 0


def cache_dir() -> str:
    import folder_paths
    return os.path.join(folder_paths.get_user_directory(), "tensortears", "cache")


def save_dir(kind: str = "diffusion_model") -> str:
    """Where permanent files go: a sub-folder of the models folder whose stock loader lists this kind."""
    import folder_paths
    return os.path.join(folder_paths.get_folder_paths(HOME[kind][0])[0], "tensortears")


# ---------------------------------------------------------------- exporting a MODEL from the graph

@dataclass
class Export:
    """One file's worth of tensors taken from live graph objects, served one tensor at a time."""
    kind: str                                     # diffusion_model | checkpoint | text_encoder | vae
    label: str                                    # goes into the file name when several files are written
    specs: dict                                   # key -> (safetensors dtype, shape)
    read: object                                  # key -> CPU tensor
    metadata: dict
    config_class: str = ""                        # stock model-config class of the diffusion model
    prefix: str = ""                              # prefix of the diffusion model's keys
    patched: int = 0                              # weights carrying LoRA / merge patches
    quantized: bool = False
    prefix_ok: bool = True                        # the diffusion model's keys can be told apart
    quant_formats: dict = field(default_factory=dict)  # comfy_quant "format" -> layer count
    bake: list = field(default_factory=list)      # lora_check.LayerBake per measured baked layer, filled by read()
    baked: int = 0                                # quantized layers re-rounded with their patches (so far)


def _specs(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        code = dtype_code(v)
        if not code:
            raise RuntimeError(f"Tensor {k} has dtype {v.dtype}, which safetensors cannot store.")
        out[k] = (code, tuple(v.shape))
    return out


def _reader(sd: dict):
    # `.to("cpu")` on the stock lazy parameters computes that one weight with its patches applied
    return lambda key: sd[key].to("cpu")


def _unload(*patchers) -> None:
    import comfy.model_management
    for patcher in patchers:
        if patcher is not None:
            # every device: a clone resident on another GPU shares the weight tensors
            comfy.model_management.unload_model_and_clones(patcher, all_devices=True)


def _clip_state_dict(clip) -> dict:
    """Text encoder weights plus tokenizer state. A CLIP without LoRA patches is read as it is;
    a patched one goes through the stock sequence, which loads it and patches in place."""
    if not getattr(clip.patcher, "patches", None):
        return clip.get_sd()
    clip.load_model()
    return clip.state_dict_for_saving()


def _save_extras(model) -> tuple[dict, dict]:
    """Metadata and marker tensors the stock 'Save Checkpoint' node adds so a reloaded file
    keeps its prediction type (v-pred, EDM, zero-terminal-SNR) and ModelSpec architecture."""
    import torch
    import comfy.model_base as mb
    import comfy.model_sampling as ms
    metadata: dict = {}
    extra: dict = {}
    try:
        base = model.model
        if isinstance(base, mb.SDXL):
            metadata["modelspec.architecture"] = ("stable-diffusion-xl-v1-edit" if isinstance(base, mb.SDXL_instructpix2pix)
                                                  else "stable-diffusion-xl-v1-base")
        elif isinstance(base, mb.SDXLRefiner):
            metadata["modelspec.architecture"] = "stable-diffusion-xl-v1-refiner"
        elif isinstance(base, mb.SVD_img2vid):
            metadata["modelspec.architecture"] = "stable-video-diffusion-img2vid-v1"
        elif isinstance(base, mb.SD3):
            metadata["modelspec.architecture"] = "stable-diffusion-v3-medium"
        if metadata:
            metadata["modelspec.sai_model_spec"] = "1.0.0"
            metadata["modelspec.implementation"] = "sgm"
        sampling = model.get_model_object("model_sampling")
        if isinstance(sampling, ms.ModelSamplingContinuousEDM) and isinstance(sampling, ms.V_PREDICTION):
            extra["edm_vpred.sigma_max"] = torch.tensor(sampling.sigma_max).float()
            extra["edm_vpred.sigma_min"] = torch.tensor(sampling.sigma_min).float()
        if base.model_type == mb.ModelType.EPS:
            metadata["modelspec.predict_key"] = "epsilon"
        elif base.model_type == mb.ModelType.V_PREDICTION:
            metadata["modelspec.predict_key"] = "v"
            extra["v_pred"] = torch.tensor([])
            if getattr(sampling, "zsnr", False):
                extra["ztsnr"] = torch.tensor([])
    except Exception as e:
        logging.warning("TensorTears: could not read the model's sampling type: %s", e)
    return metadata, extra


# ---------------------------------------------------------------- baking a LoRA into a quantized MODEL (L1, R2a)

MEASURE_CPU = 64        # without CUDA only every ceil(n/64)-th baked layer is measured (each one costs a dequantize)


def _marker(t) -> dict:
    """A comfy_quant marker tensor as a dict ({} when unreadable)."""
    try:
        return json.loads(bytes(int(x) for x in t.reshape(-1).tolist()).decode("utf-8"))
    except Exception:
        return {}


def _same_layout(marker: dict, params) -> bool:
    """Did re-rounding keep the layer's layout? ConvRot is a fixed block Hadamard per group size, so the
    same group size means the same rotation. Guards against builds that drop ConvRot on requantize."""
    fmt = marker.get("format", "")
    if fmt == "int8_tensorwise":
        rot = bool(marker.get("convrot", False))
        if rot != bool(getattr(params, "convrot", False)):
            return False
        return not rot or int(marker.get("convrot_groupsize", 256)) == int(getattr(params, "convrot_groupsize", -1))
    if "group_size" in marker:
        return (int(marker["group_size"]) == int(getattr(params, "group_size", -1))
                and int(marker.get("convrot_groupsize", 256)) == int(getattr(params, "convrot_groupsize", -1)))
    return True


def _fit_piece(t, like):
    """A baked piece in the stored tensor's exact dtype and shape (fp8 scale () vs [1], uint8-viewed fp8)."""
    if t.dtype != like.dtype and t.element_size() == like.element_size():
        t = t.view(like.dtype)
    if tuple(t.shape) != tuple(like.shape) and t.numel() == like.numel():
        t = t.reshape(like.shape)
    if t.dtype != like.dtype or tuple(t.shape) != tuple(like.shape):
        raise RuntimeError(f"re-rounded piece {t.dtype} {list(t.shape)} does not match the stored "
                           f"{like.dtype} {list(like.shape)}")
    return t.contiguous()


def _bake_pieces(model, full_key: str, raw: dict, marker: dict, device) -> tuple[dict, object]:
    """Stock bake of one quantized module: ({stored key: CPU tensor}, the re-rounded QuantizedTensor).
    `raw` = the module's stored weight pieces (`m.weight`, `m.weight_scale`, ...), keys without "diffusion_model."."""
    qt = model.patch_weight_to_device(full_key, device_to=device, return_weight=True)
    if not hasattr(qt, "state_dict") or not hasattr(qt, "_params"):
        raise RuntimeError(f"{full_key}: the patched weight came back as {type(qt).__name__}, not quantized.")
    if not _same_layout(marker, qt._params):
        raise RuntimeError(f"{full_key}: this ComfyUI build changed the layer's layout (ConvRot / group size) when "
                           "re-rounding it. Update ComfyUI, or bake the LoRA into the BF16 model before quantizing.")
    got = qt.state_dict(full_key[len("diffusion_model."):])
    if set(got) != set(raw):
        raise RuntimeError(f"{full_key}: re-rounding produced {sorted(got)}, the model stores {sorted(raw)}.")
    return {k: _fit_piece(v.detach().to("cpu"), raw[k]) for k, v in got.items()}, qt


def _adapter_rank(value) -> int:
    weights = getattr(value, "weights", None)
    if getattr(value, "name", "") == "lora" and weights and getattr(weights[1], "ndim", 0) >= 1:
        return int(weights[1].shape[0])
    return 0


def measure_patch(model, key: str, patches: list, device, baked=None):
    """lora_check.LayerBake for one quantized weight with `patches` (stock patch tuples) applied and re-rounded
    the stock way; None when the weight is not quantized. Read-only: temporaries only. `baked` = the
    re-rounded QuantizedTensor when the caller already has it (the bake itself)."""
    import torch
    import comfy.lora
    import comfy.model_patcher
    import comfy.utils
    from comfy.quant_ops import QuantizedTensor
    from ..core.lora_check import LayerBake
    w, _, _ = comfy.model_patcher.get_key_weight(model.model, key)
    if not isinstance(w, QuantizedTensor):
        return None
    module = comfy.utils.get_attr(model.model, key.rsplit(".", 1)[0])
    with torch.no_grad():
        qt = w.to(device)
        base = qt.dequantize().float()
        target = comfy.lora.calculate_weight(patches, base.clone(), key, intermediate_dtype=torch.float32).float()
        if baked is None:
            baked = qt.requantize_from_float(target.clone(), scale="recalculate",
                                             stochastic_rounding=comfy.utils.string_to_seed(key), inplace_ops=False)
        back = baked.to(device).dequantize().float()
        norm = lambda t: float(torch.linalg.vector_norm(t))  # noqa: E731
        delta, noise, weight = norm(target - base), norm(back - target), norm(target)
        shape = tuple(base.shape)
    n, k = shape[0], math.prod(shape[1:]) if len(shape) > 1 else 1
    rank = sum(_adapter_rank(p[1]) for p in patches) or min(n, k)
    return LayerBake(key, str(getattr(module, "quant_format", "") or ""), k, min(rank, n, k), delta, noise, weight)


def quant_formats(model) -> dict:
    """{stock quant format: layer count} of a MODEL's diffusion model, from its live modules (no export)."""
    out: dict = {}
    try:
        for m in model.model.diffusion_model.modules():
            fmt = getattr(m, "quant_format", None)
            if fmt and "Quantized" in type(getattr(m, "weight", None)).__name__:
                out[fmt] = out.get(fmt, 0) + 1
    except Exception:
        pass
    return out


def model_identity(model) -> tuple[str, str] | None:
    """(source path, loader tag) when the MODEL came from a file with default options, else None.
    Two MODELs with one identity and one patch fingerprint hold the same weights."""
    init = getattr(model, "cached_patcher_init", None)
    if not init or len(init) < 2:
        return None
    fn, args = init[0], tuple(init[1])
    name, module = getattr(fn, "__name__", ""), getattr(fn, "__module__", "") or ""
    try:
        import comfy.sd
        if fn is comfy.sd.load_diffusion_model:
            return (args[0], "diffusion_model") if not (args[1:2] and args[1]) else None
        if fn is comfy.sd.load_checkpoint_guess_config:
            model_options = args[6] if len(args) > 6 else {}
            return (args[0], "checkpoint") if args[5:6] != (False,) and not model_options else None
    except Exception:
        pass
    if module.endswith(".loading") and name == "_reload_denoiser":
        path, variant, fmt = args[0], args[1], args[2]
        keep = args[3] if len(args) > 3 else ()
        return path, f"tensortears|{fmt}|{','.join(keep)}|{variant}"
    if module.endswith(".saving") and name == "_reload_converted":
        return args[0], "diffusion_model"
    return None


def _feed(h, x) -> bool:
    """Hash one patch value; False when it holds something that has no stable identity (code, modules)."""
    import torch
    if x is None or isinstance(x, (bool, int, float, str)):
        h.update(repr(x).encode())
        return True
    if isinstance(x, torch.Tensor):
        t = x.detach().to("cpu").contiguous().reshape(-1)
        h.update(f"T{t.dtype}{list(x.shape)}".encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
        return True
    if isinstance(x, (list, tuple)):
        h.update(b"[")
        ok = all(_feed(h, v) for v in x)
        h.update(b"]")
        return ok
    name, weights = getattr(x, "name", None), getattr(x, "weights", None)
    if isinstance(name, str) and isinstance(weights, (list, tuple)):      # WeightAdapterBase
        h.update(f"A{name}".encode())
        return _feed(h, weights)
    return False


def patch_fingerprint(model) -> str | None:
    """Hash of every weight patch (LoRA bytes, strengths, offsets): "" = no patches, None = patches that
    cannot be hashed (a `function`, hook patches), so a result made from them is never cached."""
    if getattr(model, "hook_patches", None):
        return None
    patches = getattr(model, "patches", None) or {}
    if not patches:
        return ""
    h = hashlib.blake2b(digest_size=16)
    for key in sorted(patches):
        h.update(f"K{key}".encode())
        for p in patches[key]:
            strength_patch, value, strength_model, offset, function = (tuple(p) + (None,) * 5)[:5]
            if function is not None:
                return None
            h.update(repr((strength_patch, strength_model, offset)).encode())
            if not _feed(h, value):
                return None
    return h.hexdigest()


def patcher_init(model):
    """How stock rebuilds this MODEL's base weights (cached_patcher_init), or None."""
    return getattr(model, "cached_patcher_init", None)


def patch_snapshot(model) -> dict:
    """The MODEL's weight patches (LoRA tensors, never base weights), to re-apply after a rebuild."""
    return {k: list(v) for k, v in (getattr(model, "patches", None) or {}).items()}


def rebuild(init, snapshot: dict, disable_dynamic: bool = False):
    """A MODEL from `patcher_init` with `patch_snapshot` patches on top."""
    import uuid
    model = init[0](*init[1], disable_dynamic=disable_dynamic)
    if len(init) > 2:
        model = model[init[2]]
    if snapshot:
        model = model.clone()
        model.patches = {k: list(v) for k, v in snapshot.items()}
        model.patches_uuid = uuid.uuid4()
    return model


def _export_model(model, clip, vae) -> Export:
    """Diffusion model (plus optional CLIP and VAE) as one export.

    Each patched weight is computed here from its pristine tensor, exactly once, whatever kind of
    parameter it is. ComfyUI's own lazy export only covers `weight` and `bias` of its cast-aware
    layers, so a patch on any other parameter would be written unpatched.
    """
    import comfy.model_management
    import comfy.utils
    _unload(model, clip.patcher if clip is not None else None)
    metadata, extra = _save_extras(model)
    clip_sd = None
    if clip is not None:
        clip_sd = _clip_state_dict(clip)
        metadata.update(clip.tokenizer_metadata)
    vae_sd = vae.get_sd() if vae is not None else None
    kind = "checkpoint" if (clip is not None or vae is not None) else "diffusion_model"
    config_class = type(model.model.model_config).__name__
    dm = model.model.diffusion_model
    patched_keys = {k[len("diffusion_model."):] for k in model.patches if k.startswith("diffusion_model.")}
    foreign = [k for k in model.patches if not k.startswith("diffusion_model.")]
    pristine = not model.backup and not any(getattr(m, "comfy_patched_weights", False) for m in dm.modules())
    simple = pristine and not foreign
    key_of: dict = {}
    raw: dict = {}
    if simple:
        raw = dm.state_dict()
        origin = {id(v): k for k, v in raw.items()}
        sd = model.model.state_dict_for_saving(dict(raw), clip_sd, vae_sd)      # stock key names and sentinels
        key_of = {out: origin[id(v)] for out, v in sd.items() if id(v) in origin}
        simple = patched_keys <= set(key_of.values())

    markers = {k[: -len(".comfy_quant")]: _marker(raw[k]) for k in raw if k.endswith(".comfy_quant")}
    export = Export(kind, "", {}, None, metadata, config_class)
    if simple:
        device = compute_device()
        # A patched quantized layer is baked the way stock 'Save Checkpoint' does it: dequantize, patch,
        # re-round with stock stochastic rounding (seed = key name), same layout. Only its weight pieces
        # change; marker, bias and every untouched layer go out byte for byte.
        baked_mods = sorted({k[: -len(".weight")] for k in patched_keys if k.endswith(".weight")} & set(markers))
        piece_of = {k: m for m in baked_mods for k in raw if k.startswith(m + ".weight")}
        every = max(1, math.ceil(len(baked_mods) / MEASURE_CPU))
        index = {m: i for i, m in enumerate(baked_mods)}
        pending: dict = {}

        def bake(m: str) -> dict:
            full = f"diffusion_model.{m}.weight"
            pieces, qt = _bake_pieces(model, full, {k: raw[k] for k, owner in piece_of.items() if owner == m},
                                      markers[m], device)
            export.baked += 1
            if device.type == "cuda" or index[m] % every == 0:
                try:
                    b = measure_patch(model, full, model.patches[full], device, baked=qt)
                    if b is not None:
                        export.bake.append(b)
                except Exception as e:   # a measurement must never cost the user the export
                    logging.warning("TensorTears: LoRA survival not measured on %s: %s", m, e)
            return pieces

        def reader(key):
            k = key_of.get(key)
            m = piece_of.get(k) if k is not None else None
            if m is not None:
                if m not in pending:
                    pending[m] = bake(m)
                pieces = pending[m]
                out = pieces.pop(k)
                if not pieces:
                    del pending[m]
                return out
            if k is not None and k in patched_keys:
                return model.patch_weight_to_device("diffusion_model." + k, device_to=device, return_weight=True).detach().to("cpu")
            return sd[key].detach().to("cpu")
    else:
        # Patches outside the diffusion model, or weights still patched in place: only the stock
        # sequence knows how to export those (it bakes quantized layers the same way, unmeasured).
        comfy.model_management.load_models_gpu([model])
        sd = model.state_dict_for_saving(clip_sd, vae_sd)
        guess = "model.diffusion_model." if any(k.startswith("model.diffusion_model.") for k in sd) else ""
        key_of = {k: k[len(guess):] for k in sd if guess and k.startswith(guess)}
        reader = _reader(sd)
        markers = {k[: -len(".comfy_quant")]: _marker(sd[o]) for o, k in key_of.items() if k.endswith(".comfy_quant")}

    for k, v in extra.items():
        sd.setdefault(k, v)
    prefixes = {out[: len(out) - len(k)] for out, k in key_of.items() if out.endswith(k)}
    prefix_ok = len(prefixes) == 1 and all(out.endswith(k) for out, k in key_of.items())
    export.specs, export.read = _specs(sd), reader
    export.prefix, export.prefix_ok = (prefixes.pop() if prefix_ok else ""), prefix_ok
    export.patched = len(patched_keys & set(key_of.values()))
    export.quantized = bool(markers)
    for marker in markers.values():
        fmt = marker.get("format", "?")
        export.quant_formats[fmt] = export.quant_formats.get(fmt, 0) + 1
    return export


def export_parts(model=None, clip=None, vae=None) -> list[Export]:
    """What ComfyUI itself would save for these objects, as lazily served exports.

    With a MODEL everything goes into one file (a full checkpoint when CLIP or VAE come along),
    like the stock checkpoint save. Without a MODEL, each text encoder and the VAE get a file
    of their own, like the stock CLIPSave / VAESave nodes.
    """
    if model is not None:
        return [_export_model(model, clip, vae)]
    out: list[Export] = []
    if clip is not None:
        _unload(clip.patcher)
        clip_sd = _clip_state_dict(clip)
        # Every encoder lives under "<name>.transformer."; a file 'Load CLIP' opens holds bare keys.
        names = sorted({k.split(".", 1)[0] for k in clip_sd if k.split(".")[1:2] == ["transformer"]})
        groups = []
        for name in names:
            prefix = name + "."
            part = {k: clip_sd.pop(k) for k in [k for k in clip_sd if k.startswith(prefix)]}
            renamed = {}
            for k, v in part.items():
                k = k[len(prefix):]
                renamed[k[len("transformer."):] if k.startswith("transformer.") else k] = v
            groups.append((name if len(names) > 1 else "", renamed))
        if not groups:
            groups.append(("", {}))
        # What is left has no encoder prefix: tokenizer state such as `spiece_model`, which the
        # stock loaders read from the encoder's own file.
        for _label, renamed in groups:
            for k, v in clip_sd.items():
                renamed.setdefault(k, v)
        for label, renamed in groups:
            out.append(Export("text_encoder", label, _specs(renamed), _reader(renamed), dict(clip.tokenizer_metadata)))
    if vae is not None:
        sd = vae.get_sd()
        out.append(Export("vae", "", _specs(sd), _reader(sd), {}))
    return out


def rebind(old_model, converted) -> tuple[object, list[str]]:
    """A clone of the graph's patcher - sampling settings, wrappers, callbacks, hooks, attachments -
    bound to the converted weights. Weight patches are dropped: they are baked into the new weights."""
    import uuid
    notes: list[str] = []
    try:
        new = old_model.clone(model_override=converted.get_clone_model_override())
        new.patches = {}
        new.patches_uuid = uuid.uuid4()
        # the clone must not be taken for a sibling of the original: it has other weights
        new.clone_base_uuid = converted.clone_base_uuid
        new.parent = getattr(converted, "parent", None)
        for attr in ("fast_disk", "cached_patcher_init"):
            if hasattr(converted, attr):
                setattr(new, attr, getattr(converted, attr))
        stale = [k for k in new.object_patches if k.startswith("diffusion_model.")]
        for k in stale:                      # module replacements would put old-weight modules back
            del new.object_patches[k]
        if stale:
            notes.append(f"WARNING: {len(stale)} module replacement patches on the source MODEL were not carried over.")
        return new, notes
    except Exception as e:
        logging.warning("TensorTears: could not carry model settings over: %s", e)
        return converted, ["WARNING: settings of the source MODEL (sampling patches, wrappers, hooks) could not be "
                           "carried over; apply them again after this node."]


def source_stamp(path: str) -> str:
    """Cheap change detector for a node's cache: every weight and config file's size and mtime.
    A folder's own stat does not change when a file inside a sub-folder is replaced."""
    if os.path.isfile(path):
        st = os.stat(path)
        return f"{path}|{st.st_size}|{st.st_mtime_ns}"
    parts = []
    for cur, _dirs, files in os.walk(path):
        for name in sorted(files):
            if name.endswith((".safetensors", ".json", ".bin", ".pt")):
                st = os.stat(os.path.join(cur, name))
                parts.append(f"{os.path.relpath(os.path.join(cur, name), path)}|{st.st_size}|{st.st_mtime_ns}")
    return path + "|" + "|".join(sorted(parts))


def dequantize(conf: dict, weight, scale, s_channel=None, codebook=None):
    """Turn one stored quantized weight back into BF16 with ComfyUI's own dequantizer,
    which also undoes the ConvRot rotation. Grouped W3-W6A8 layers pass `scale` = weight_s_rel
    plus their per-row scale and codebook, the way ops.py hands them to the layout."""
    import torch
    from comfy.quant_ops import QUANT_ALGOS, QuantizedTensor, get_layout_class
    algo = QUANT_ALGOS[conf["format"]]
    layout = algo["comfy_tensor_layout"]
    dev = compute_device()
    shape = tuple(weight.shape)
    if scale is not None and scale.dtype == torch.uint8:
        scale = scale.view(torch.float8_e4m3fn)
    kw = {"scale": (scale if scale is not None else torch.ones(())).to(dev)}
    bits = PACKED_BITS.get(conf["format"])
    if bits:
        shape = (shape[0], shape[1] * 8 // bits)
        kw.update(s_channel=s_channel.to(dev), codebook=None if codebook is None else codebook.to(dev),
                  group_size=int(conf.get("group_size", 16)), convrot_groupsize=int(conf.get("convrot_groupsize", 256)))
    elif conf.get("convrot"):
        kw.update(convrot=True, convrot_groupsize=int(conf.get("convrot_groupsize", 256)))
    params = get_layout_class(layout).Params(**kw, orig_dtype=torch.bfloat16, orig_shape=shape)
    qt = QuantizedTensor(weight.to(device=dev, dtype=algo["storage_t"]), layout, params)
    out = qt.dequantize().to(torch.bfloat16).to("cpu").contiguous()
    if not bool(torch.isfinite(out.float()).all()):
        raise ValueError("dequantization produced NaN or Inf")
    return out


def notify(node_id, text: str) -> None:
    """Show text on a node in the browser right now. Used for failures: ComfyUI itself shows
    only the exception type in a thin bar, and the diagnosis would go unread."""
    try:
        from server import PromptServer
        PromptServer.instance.send_sync("tensortears.status", {"node": str(node_id), "text": text})
    except Exception:
        pass
