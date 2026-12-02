"""What a model family plugin declares. One family per file, exported as `PLUGIN`."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Family:
    id: str
    label: str
    # Stock ComfyUI model-config class names (prefix match) that belong to this family.
    stock_classes: tuple[str, ...] = ()
    # Diffusers `_class_name` values of the denoiser.
    diffusers_classes: tuple[str, ...] = ()
    # Keys that must all be present (wrapper prefix already removed) to recognise each layout
    # when stock detection is unavailable.
    native_keys: tuple[str, ...] = ()
    diffusers_keys: tuple[str, ...] = ()
    # How the stock loader treats the Diffusers layout of this family:
    #   "converts" - has a key map, "same" - native layout uses the same names,
    #   "partial" - only some variants or keys, "no" - not handled.
    stock_diffusers: str = "no"
    # Companion models a workflow needs next to the denoiser. Shown as a hint, not enforced.
    text_encoders: str = ""
    vae: str = ""
    # Diffusers -> native key rules: a function `tensors -> rules.Layout`. None means this
    # pack cannot convert the family's Diffusers layout yet.
    layout: Callable | None = None
    # comfy.sd.CLIPType member name used when loading the pipeline's text encoders. Check it
    # against the branch the family's encoder takes in comfy/sd.py load_text_encoder_state_dicts.
    clip_type: str = ""
    # Which layers to quantize: a core.recipe.Recipe. None falls back to the generic rule.
    recipe: object = None
