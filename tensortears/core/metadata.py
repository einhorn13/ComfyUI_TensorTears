"""What a written file's `__metadata__` may carry.

Stock ModelSave embeds the author's workflow and prompt into every model it saves, and a conversion
would copy them into each derived file. Nobody sharing a model means to share those, so they are
dropped; so is any other large blob that is not model, training or licence information.
"""
from __future__ import annotations

DROP = ("prompt", "workflow", "extra_pnginfo")      # what stock ComfyUI embeds from the graph
LIMIT = 4096                                        # bytes; a larger value of unknown purpose is a stowaway
# Never dropped, whatever the size: quantization layout, our own entries, model card, training record, and
# what stock loaders read back: `config` (model_detection, VAE) and a checkpoint's `*_tokenizer_json` (sd.py).
KEEP = ("_quantization_metadata", "config", "license", "licence", "author", "title")
KEEP_PREFIXES = ("tensortears.", "modelspec.", "ss_")
KEEP_SUFFIXES = ("_tokenizer_json",)


def clean(metadata: dict | None) -> tuple[dict[str, str], list[str]]:
    """Returns (metadata to write, sorted names of the entries left out)."""
    kept: dict[str, str] = {}
    removed: list[str] = []
    for key, value in (metadata or {}).items():
        key, value = str(key), str(value)
        name = key.lower()
        if name in KEEP or name.startswith(KEEP_PREFIXES) or name.endswith(KEEP_SUFFIXES):
            kept[key] = value
        elif name in DROP or len(value.encode("utf-8")) > LIMIT:
            removed.append(key)
        else:
            kept[key] = value
    return kept, sorted(removed)
