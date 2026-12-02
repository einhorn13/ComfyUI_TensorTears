"""Decide what a set of keys is for: denoiser, full checkpoint, text encoder, VAE, LoRA, ControlNet."""
from __future__ import annotations

from typing import Iterable

UNET_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "model.model.", "net.")
VAE_PREFIXES = ("first_stage_model.", "vae.")
TE_PREFIXES = ("cond_stage_model.", "conditioner.", "text_encoders.", "text_encoder.")

LORA_TOKENS = (".lora_up.", ".lora_down.", ".lora_A.", ".lora_B.", ".lora.up.", ".lora.down.", "_lora.up.",
               "_lora.down.", ".lora_linear_layer.", ".hada_w", ".hada_t", ".lokr_w1", ".lokr_w2", ".oft_blocks",
               ".lora_mid.", ".dora_scale")
CONTROLNET_TOKENS = ("controlnet_cond_embedding.", "control_model.", "input_hint_block.", "controlnet_blocks.",
                     "controlnet_x_embedder.", "lllite_", "controlnet_down_blocks.")
VAE_KEYS = ("decoder.conv_in.weight", "decoder.conv1.weight", "decoder.conv_in.conv.weight",
            "taesd_decoder.1.weight", "decoder.up_blocks.0.resnets.0.norm1.weight")
TE_TOKENS = ("text_model.encoder.layers.0.", "encoder.block.0.layer.0.", "model.layers.0.self_attn.",
             "language_model.model.layers.0.", "model.language_model.", "transformer.text_model.",
             "model.embed_tokens.weight", "layers.0.self_attn.q_proj.weight")

HOME = {  # role -> (models sub-folder, stock loader node)
    "diffusion_model": ("diffusion_models", "Load Diffusion Model"),
    "checkpoint": ("checkpoints", "Load Checkpoint"),
    "text_encoder": ("text_encoders", "Load CLIP"),
    "vae": ("vae", "Load VAE"),
    "lora": ("loras", "Load LoRA"),
    "controlnet": ("controlnet", "Load ControlNet Model"),
}


def _is_adapter_key(key: str) -> bool:
    return any(tok in key for tok in LORA_TOKENS) or key.lower().endswith((".lora_a", ".lora_b"))


def unet_prefix(keys: Iterable[str]) -> str:
    """The wrapper prefix of the diffusion model, or '' when keys are bare."""
    keys = list(keys)
    best, count = "", 5
    for p in UNET_PREFIXES:
        n = sum(1 for k in keys if k.startswith(p))
        if n > count:
            best, count = p, n
    return best


def detect_role(keys: Iterable[str]) -> tuple[str, str, str]:
    """Return (role, layout hint, unet prefix). Layout is only decided here for adapters."""
    keys = list(keys)
    if not keys:
        return "unknown", "unknown", ""
    n = len(keys)

    lora_hits = sum(1 for k in keys if _is_adapter_key(k))
    diff_hits = sum(1 for k in keys if k.endswith((".diff", ".diff_b", ".set_weight")))
    if lora_hits * 4 >= n or diff_hits * 2 >= n:
        return "lora", lora_scheme(keys), ""

    if any(any(tok in k for tok in CONTROLNET_TOKENS) for k in keys):
        return "controlnet", "unknown", ""

    prefix = unet_prefix(keys)
    has_vae = any(k.startswith(VAE_PREFIXES) for k in keys)
    has_te = any(k.startswith(TE_PREFIXES) for k in keys)
    if prefix and (has_vae or has_te):
        return "checkpoint", "native", prefix
    if prefix:
        return "diffusion_model", "unknown", prefix
    if has_vae and all(k.startswith(VAE_PREFIXES) for k in keys):
        return "vae", "native", ""

    keyset = set(keys)
    if any(k in keyset for k in VAE_KEYS):
        return "vae", "unknown", ""
    if any(any(tok in k for tok in TE_TOKENS) for k in keys):
        return "text_encoder", "unknown", ""
    if n and sum(1 for k in keys if k.startswith(("encoder.", "decoder."))) * 10 >= n * 9:
        return "vae", "unknown", ""
    return "unknown", "unknown", ""


def lora_scheme(keys: Iterable[str]) -> str:
    """Name the key scheme of an adapter file. Mismatched schemes are why LoRAs silently do nothing."""
    keys = list(keys)

    def frac(pred) -> float:
        return sum(1 for k in keys if pred(k)) / max(len(keys), 1)

    if frac(lambda k: k.endswith((".diff", ".diff_b", ".set_weight"))) >= 0.5:
        return "weight diff"
    if frac(lambda k: k.startswith(("lora_unet_", "lora_te", "lora_transformer_", "lycoris_"))) >= 0.5:
        return "kohya (lora_unet_*)"
    peft = frac(lambda k: ".lora_A." in k or ".lora_B." in k) >= 0.5
    if frac(lambda k: k.endswith((".lora_a", ".lora_b"))) >= 0.5:
        return "trainer-native (lora_a / lora_b, no .weight suffix)"
    if frac(lambda k: k.startswith("base_model.model.")) >= 0.5:
        return "PEFT (base_model.model.*)"
    if frac(lambda k: k.startswith("diffusion_model.")) >= 0.5:
        return "ComfyUI (diffusion_model.*)" + (" PEFT" if peft else "")
    if frac(lambda k: k.startswith(("transformer.", "unet.", "text_encoder."))) >= 0.5:
        return "Diffusers (transformer.* / unet.*)" + (" PEFT" if peft else "")
    if peft:
        return "bare PEFT (no prefix)"
    return "unknown scheme"


def lora_stats(tensors) -> tuple[int, int]:
    """(module count, most common rank) from adapter tensor shapes."""
    from collections import Counter
    ranks: Counter[int] = Counter()
    modules = set()
    for k, s in tensors.items():
        for tok in (".lora_down.", ".lora_A.", ".lora.down.", "_lora.down."):
            if tok in k and s.shape:
                modules.add(k.split(tok)[0])
                ranks[s.shape[0]] += 1
        if k.lower().endswith(".lora_a") and s.shape:
            modules.add(k[:-7])
            ranks[s.shape[0]] += 1
    if not modules:
        modules = {k.rsplit(".", 1)[0] for k in tensors}
    return len(modules), (ranks.most_common(1)[0][0] if ranks else 0)
