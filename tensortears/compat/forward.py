"""One forward pass of a whole diffusion model through ComfyUI's own sampling path (L3 check).

Family-agnostic by construction:
- the latent comes from the model's own latent format, exactly as the stock empty-latent nodes
  build it (`fix_empty_latent_channels` adds the time axis for video and nests audio streams);
- noise comes from `comfy.sample.prepare_noise`, the sigma from the model's own schedule;
- the call goes through `comfy.sample.sample_custom` with a one-step sampler, so the model's
  `extra_conds`, wrappers and memory management run as they do in a real generation;
- the text conditioning, when none is given, is random with a width read off the model at run
  time: a sentinel width is passed, and the first layer that would reject it (Linear, norm,
  matmul) reports the width it expects. Nothing per family is hard-coded.

The compared quantity is the raw output of `diffusion_model` (noise / velocity prediction),
captured with a forward hook: the denoised latent would mix in the shared noisy input and
dilute the difference.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch.overrides import TorchFunctionMode

import comfy.model_management
import comfy.sample
import comfy.samplers

PIXELS = 512             # image side the test latent stands for
FRAMES = 9               # pixel frames for video latents (3 latent frames at the usual 4x)
TOKENS = 64              # text tokens of the synthetic conditioning
SIGMA_PERCENT = 0.5      # mid-schedule: both coarse and fine features matter
SENTINEL = {"context": 13, "pooled": 11}   # widths no real text encoder uses
MAX_PROBES = 4


class ForwardError(RuntimeError):
    """The model could not be run on test inputs; the message says what to connect."""


@dataclass
class Inputs:
    seed: int
    latent: object                      # clean latent before process_latent_in (tensor or NestedTensor)
    noise: object
    sigma: float
    conditioning: list | None = None    # stock CONDITIONING: [[cross_attn, {extras}], ...]
    synthetic: bool = True              # conditioning was generated, not given
    notes: list[str] = field(default_factory=list)

    def describe(self) -> str:
        shape = _shape(self.latent)
        if self.synthetic:
            ctx = self.conditioning[0][0] if self.conditioning else None
            cond = (f"random text conditioning {tuple(ctx.shape)}" if ctx is not None else "no conditioning")
        else:
            cond = "the connected conditioning"
        return f"latent {shape}, sigma {self.sigma:.4f}, seed {self.seed}, {cond}"


def _shape(t) -> str:
    if getattr(t, "is_nested", False):
        return " + ".join(str(tuple(x.shape)) for x in t.unbind())
    return str(tuple(t.shape))


def _base(model_patcher):
    return model_patcher.model


def make_inputs(model_patcher, seed: int = 0, conditioning: list | None = None) -> Inputs:
    """Latent, noise and sigma for this model; conditioning is filled in by the first forward_once."""
    fmt = model_patcher.get_model_object("latent_format")
    r = int(getattr(fmt, "spacial_downscale_ratio", 8) or 8)
    side = max(1, PIXELS // r)
    if getattr(fmt, "latent_dimensions", 2) == 3:
        t = int(getattr(fmt, "temporal_downscale_ratio", 1) or 1)
        frames = (FRAMES - 1) // t + 1
        empty = torch.zeros([1, fmt.latent_channels, frames, side, side])
    elif getattr(fmt, "latent_dimensions", 2) == 2:
        empty = torch.zeros([1, fmt.latent_channels, side, side])
    else:
        raise ForwardError(f"{type(_base(model_patcher)).__name__} uses {fmt.latent_dimensions}-D latents; "
                           "the forward check supports image and video models only. Skip this check for it.")
    empty = comfy.sample.fix_empty_latent_channels(model_patcher, empty)
    noise = comfy.sample.prepare_noise(empty, seed)
    if getattr(empty, "is_nested", False):
        latent = empty               # nested audio/video: keep the stock empty latent
    else:
        # a clean latent that is N(0, 1) in the model's own space, like real content would be
        clean = comfy.sample.prepare_noise(empty, seed + 1)
        latent = _base(model_patcher).process_latent_out(clean)
    sampling = model_patcher.get_model_object("model_sampling")
    sigma = float(sampling.percent_to_sigma(SIGMA_PERCENT))
    inputs = Inputs(seed=seed, latent=latent, noise=noise, sigma=sigma)
    if conditioning is not None:
        inputs.conditioning = conditioning
        inputs.synthetic = False
    return inputs


# ---------------------------------------------------------------- width discovery

class _WidthFound(Exception):
    pass


def _expected_width(func, args, kwargs) -> int | None:
    """The last-dim size `func` requires of its first argument, for ops that fix it."""
    F = torch.nn.functional
    try:
        if func is F.linear:
            w = args[1] if len(args) > 1 else kwargs["weight"]
            return int(w.shape[-1])
        if func in (F.layer_norm, getattr(F, "rms_norm", None)):
            ns = args[1] if len(args) > 1 else kwargs["normalized_shape"]
            return int(ns[-1] if isinstance(ns, (list, tuple, torch.Size)) else ns)
        if func in (torch.matmul, torch.Tensor.matmul, torch.Tensor.__matmul__, torch.bmm, torch.mm):
            other = args[1] if len(args) > 1 else kwargs.get("other", kwargs.get("mat2"))
            return int(other.shape[-2] if other.ndim > 1 else other.shape[0])
    except Exception:
        return None
    return None


class _WidthProbe(TorchFunctionMode):
    """Turns the crash a sentinel-width input would cause into the width the model expects."""

    def __init__(self):
        super().__init__()
        self.by_width = {w: role for role, w in SENTINEL.items()}
        self.found: tuple[str, int] | None = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        x = args[0] if args else kwargs.get("input")
        if isinstance(x, torch.Tensor) and x.ndim >= 2 and int(x.shape[-1]) in self.by_width:
            need = _expected_width(func, args, kwargs)
            if need is not None and need != int(x.shape[-1]):
                self.found = (self.by_width[int(x.shape[-1])], need)
                raise _WidthFound(f"{self.found[0]} width {need}")
        return func(*args, **kwargs)


def _adm_pooled_width(model_patcher, inputs: Inputs) -> int | None:
    """Pooled-embedding width for models whose `encode_adm` mixes it with other embeddings (SDXL style).

    y width = pooled width + k, so one CPU call of the stock extra_conds with a sentinel gives k.
    """
    base = _base(model_patcher)
    adm = int(getattr(base, "adm_channels", 0) or 0)
    if adm <= 0:
        return None
    s = SENTINEL["pooled"]
    noise = inputs.noise.unbind()[0] if getattr(inputs.noise, "is_nested", False) else inputs.noise
    try:
        out = base.encode_adm(pooled_output=torch.zeros([1, s]), noise=noise, device=torch.device("cpu"),
                              width=PIXELS, height=PIXELS, prompt_type="positive", seed=inputs.seed)
    except Exception:
        return None
    if out is None or out.shape[-1] < s:
        return None
    width = adm - (int(out.shape[-1]) - s)
    return width if width > 0 else None


def _synthetic_conditioning(widths: dict[str, int], seed: int) -> list:
    g = torch.Generator().manual_seed(seed + 2)
    ctx = torch.randn([1, TOKENS, widths.get("context", SENTINEL["context"])], generator=g)
    pooled = torch.randn([1, widths.get("pooled", SENTINEL["pooled"])], generator=g)
    return [[ctx, {"pooled_output": pooled}]]


# ---------------------------------------------------------------- the pass

def _one_step(model, x, sigmas, extra_args=None, callback=None, disable=None):
    """A 'sampler' that evaluates the model once at sigmas[0] and returns its denoised estimate."""
    return model(x, sigmas[0] * x.new_ones([x.shape[0]]), **(extra_args or {}))


def _flatten(out) -> torch.Tensor:
    if torch.is_tensor(out) and not getattr(out, "is_nested", False):
        return out.detach().to("cpu", torch.float32)
    parts = out.unbind() if getattr(out, "is_nested", False) else out
    return torch.cat([_flatten(p).reshape(-1) for p in parts if p is not None])


def _run(model_patcher, inputs: Inputs, conditioning: list, probe: _WidthProbe | None) -> torch.Tensor:
    captured: list[torch.Tensor] = []
    dm = _base(model_patcher).diffusion_model
    hook = dm.register_forward_hook(lambda _m, _i, out: captured.append(_flatten(out)))
    sampler = comfy.samplers.KSAMPLER(_one_step)
    sigmas = torch.tensor([inputs.sigma, 0.0], dtype=torch.float32)
    try:
        with torch.inference_mode():
            if probe is not None:
                with probe:
                    comfy.sample.sample_custom(model_patcher, inputs.noise, 1.0, sampler, sigmas, conditioning,
                                               conditioning, inputs.latent, disable_pbar=True, seed=inputs.seed)
            else:
                comfy.sample.sample_custom(model_patcher, inputs.noise, 1.0, sampler, sigmas, conditioning,
                                           conditioning, inputs.latent, disable_pbar=True, seed=inputs.seed)
    finally:
        hook.remove()
    if not captured:
        raise ForwardError("The sampling path never called the diffusion model, so there is nothing to compare. "
                           "Check that the MODEL input is a diffusion model.")
    # regional conditioning and some wrappers call the model several times in one step:
    # every call is compared, and a different number of calls makes the shapes differ
    return captured[0] if len(captured) == 1 else torch.cat([c.reshape(-1) for c in captured])


def release(model_patcher) -> None:
    """Move this model (and its clones) out of VRAM so the next one gets the whole card."""
    comfy.model_management.unload_model_and_clones(model_patcher)
    comfy.model_management.soft_empty_cache()


def forward_once(model_patcher, inputs: Inputs | None = None, seed: int = 0,
                 unload: bool = True) -> tuple[torch.Tensor, Inputs]:
    """Run one forward pass; returns (raw model output on CPU in float32, the inputs used).

    Pass the returned inputs to the next call so both models see exactly the same tensors.
    """
    if inputs is None:
        inputs = make_inputs(model_patcher, seed)
    else:
        _check_compatible(model_patcher, inputs)
    try:
        if inputs.conditioning is None:
            out = _discover_and_run(model_patcher, inputs)
        else:
            try:
                out = _run(model_patcher, inputs, inputs.conditioning, None)
            except torch.cuda.OutOfMemoryError:
                raise
            except ForwardError:
                raise
            except Exception as e:
                who = "the connected conditioning" if not inputs.synthetic else "the reference's test inputs"
                raise ForwardError(
                    f"{type(_base(model_patcher)).__name__} failed on {who} ({type(e).__name__}: {e}). "
                    "Check that both models are the same architecture and the conditioning comes from this "
                    "model's text encoder, or disconnect the conditioning to use random inputs.") from e
    except torch.cuda.OutOfMemoryError as e:
        raise ForwardError(f"Out of GPU memory during the test forward pass ({e}). Close other GPU work "
                           "or free VRAM, then run the check again.") from e
    finally:
        if unload:
            release(model_patcher)
    return out, inputs


def _discover_and_run(model_patcher, inputs: Inputs) -> torch.Tensor:
    widths: dict[str, int] = {}
    pooled = _adm_pooled_width(model_patcher, inputs)
    if pooled is not None:
        widths["pooled"] = pooled
    last: Exception | None = None
    for _ in range(MAX_PROBES):
        cond = _synthetic_conditioning(widths, inputs.seed)
        probe = _WidthProbe()
        try:
            out = _run(model_patcher, inputs, cond, probe)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:          # the probe's own signal may be wrapped by model code
            if probe.found is None or probe.found[0] in widths:
                last = e
                break
            widths[probe.found[0]] = probe.found[1]
            continue
        inputs.conditioning = cond
        inputs.synthetic = True
        inputs.notes.append("text width " + str(cond[0][0].shape[-1]) + " read off the model"
                            if "context" in widths else "the model never projected the text input")
        return out
    raise ForwardError(
        f"Could not build test inputs for {type(_base(model_patcher)).__name__} from the model alone ({last}). "
        "Connect a CONDITIONING made with this model's text encoder (CLIP Text Encode) and run again.") from last


def _check_compatible(model_patcher, inputs: Inputs) -> None:
    fmt = model_patcher.get_model_object("latent_format")
    ref = inputs.latent.unbind()[0] if getattr(inputs.latent, "is_nested", False) else inputs.latent
    if getattr(fmt, "latent_dimensions", 2) + 2 != ref.ndim or (
            not getattr(inputs.latent, "is_nested", False) and fmt.latent_channels != ref.shape[1]):
        raise ForwardError(f"The candidate's latent format ({type(fmt).__name__}, {fmt.latent_channels} channels) "
                           f"does not match the reference's test latent {_shape(inputs.latent)}: these are "
                           "different architectures. Compare a conversion with its own source model.")
