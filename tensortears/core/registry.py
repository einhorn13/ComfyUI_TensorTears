"""Plugin discovery. A plugin is a module exporting `PLUGIN` (one object or a list)."""
from __future__ import annotations

import importlib
import pkgutil
from functools import lru_cache

from ..families._base import Family


def _collect(package: str, kind: type) -> list:
    pkg = importlib.import_module(package)
    found: dict[str, object] = {}
    for info in pkgutil.iter_modules(pkg.__path__):
        if info.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{package}.{info.name}")
        plugin = getattr(mod, "PLUGIN", None)
        for item in (plugin if isinstance(plugin, (list, tuple)) else [plugin]):
            if item is None:
                continue
            if not isinstance(item, kind):
                raise TypeError(f"{mod.__name__}.PLUGIN must be a {kind.__name__}")
            if item.id in found:
                raise ValueError(f"Duplicate plugin id '{item.id}' in {mod.__name__}")
            found[item.id] = item
    return list(found.values())


@lru_cache(maxsize=1)
def families() -> tuple[Family, ...]:
    root = __name__.rsplit(".", 2)[0]
    return tuple(_collect(root + ".families", Family))


@lru_cache(maxsize=1)
def codecs() -> dict:
    from ..formats._base import Codec
    root = __name__.rsplit(".", 2)[0]
    return {c.id: c for c in _collect(root + ".formats", Codec)}


def family(fid: str) -> Family | None:
    return next((f for f in families() if f.id == fid), None)


def family_for_stock_class(class_name: str) -> Family | None:
    """A plugin lists stock class names exactly, or as a prefix ending in `*`.
    The longest match wins. Exact names keep "Flux" from swallowing "Flux3"."""
    best, length = None, -1
    for f in families():
        for name in f.stock_classes:
            if name.endswith("*"):
                hit = class_name.startswith(name[:-1])
                score = len(name) - 1
            else:
                hit = class_name == name
                score = len(name) + 1000
            if hit and score > length:
                best, length = f, score
    return best


def family_for_diffusers_class(class_name: str, keys: set[str]) -> Family | None:
    cands = [f for f in families() if class_name in f.diffusers_classes]
    if len(cands) <= 1:
        return cands[0] if cands else None
    # several families share a class (SD1.x and SDXL are both UNet2DConditionModel): let keys decide
    scored = [(sum(k in keys for k in f.diffusers_keys), len(f.diffusers_keys), f) for f in cands]
    full = [s for s in scored if s[0] == s[1] and s[1]]
    return max(full or scored, key=lambda s: s[0])[2]


def family_by_keys(keys: set[str]) -> tuple[Family | None, str]:
    """Fallback recognition from key probes alone. Returns (family, layout)."""
    best: tuple[int, Family | None, str] = (0, None, "unknown")
    for f in families():
        for layout, probes in (("native", f.native_keys), ("diffusers", f.diffusers_keys)):
            if probes and all(k in keys for k in probes) and len(probes) > best[0]:
                best = (len(probes), f, layout)
    return best[1], best[2]
