"""Conversion cache: where converted files live, how they are keyed, when they are evicted."""
from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
import time

from .state import Component

DEFAULT_LIMIT = 80 << 30          # total size of cached conversions
DISK_MARGIN = 2 << 30             # free space that must remain after a write
RAM_SHARE = 0.5                   # a result may take at most this share of free RAM ...
RAM_MARGIN = 8 << 30              # ... and must leave this much free


SAMPLES = 128                     # content samples per file
SAMPLE = 64 << 10


def _sample(path: str, size: int, h) -> None:
    """Hash evenly spread slices of a file. Two fine-tunes of one architecture share name,
    size and header; their weights differ everywhere, so a few slices tell them apart."""
    with open(path, "rb") as f:
        if size <= SAMPLES * SAMPLE:
            h.update(f.read())
            return
        step = (size - SAMPLE) // (SAMPLES - 1)
        for i in range(SAMPLES):
            f.seek(i * step)
            h.update(f.read(SAMPLE))


def source_fingerprint(comp: Component) -> str:
    """Identity of the source without hashing gigabytes: path, size, mtime, header and content samples."""
    h = hashlib.sha256()
    for f in sorted(comp.files):
        st = os.stat(f)
        h.update(f"{os.path.normcase(os.path.abspath(f))}|{st.st_size}|{st.st_mtime_ns}\n".encode())
        _sample(f, st.st_size, h)
    for key in sorted(comp.tensors):
        t = comp.tensors[key]
        h.update(f"{key}|{t.dtype}|{t.shape}|{t.end - t.start}\n".encode())
    return h.hexdigest()


@functools.lru_cache(maxsize=1)
def code_fingerprint() -> str:
    """Hash of every TensorTears source file. The plan signature does not cover the code that
    produces the bytes (codecs, execute, transforms), so after any code change a cached
    conversion must not be served again. Computed once per process (~100 KB)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    h = hashlib.sha256()
    files = []
    for d, _, names in os.walk(root):
        files += [os.path.join(d, n) for n in names if n.endswith(".py")]
    for f in sorted(files, key=lambda f: os.path.relpath(f, root).replace(os.sep, "/")):
        with open(f, "rb") as fh:
            h.update(os.path.relpath(f, root).replace(os.sep, "/").encode() + b"\0" + fh.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def cache_key(comp: Component, plan_signature: str, versions: dict[str, str]) -> str:
    h = hashlib.sha256()
    h.update(source_fingerprint(comp).encode())
    h.update(plan_signature.encode())
    h.update(json.dumps({**versions, "code": code_fingerprint()}, sort_keys=True).encode())
    return h.hexdigest()[:20]


def choose_persist(result_bytes: int, free_ram: int) -> tuple[str, str]:
    """The RAM rule: may a result live in memory? Returns ("memory" | "cache", reason)."""
    gb = lambda n: f"{n / (1 << 30):.1f} GB"  # noqa: E731
    if result_bytes <= free_ram * RAM_SHARE and free_ram - result_bytes >= RAM_MARGIN:
        return "memory", f"result {gb(result_bytes)} fits in free RAM ({gb(free_ram)})"
    return "cache", f"result {gb(result_bytes)} is too large for free RAM ({gb(free_ram)})"


def result_home(changes_precision: bool, result_bytes: int, free_ram: int, disk_problem: str = "") -> tuple[str, str]:
    """Where a converted model lives; there is no setting for it. Returns (mode, reason).

    Layout-only results stay in memory: their tensors are views of the source files. Quantized and
    dequantized results took minutes to make, so they always go to the disk cache and survive a
    restart. Only when the cache disk is full (`disk_problem`) and RAM is plentiful does such a
    result stay in memory; with neither, OSError says what to free."""
    if not changes_precision:
        return "memory", "layout conversion keeps tensors mapped from the source files"
    if not disk_problem:
        return "cache", "reused after a restart"
    mode, why = choose_persist(result_bytes, free_ram)
    if mode == "memory":
        return "memory", why
    raise OSError(f"{disk_problem} Keeping it in memory is not possible either: {why}.")


class Cache:
    def __init__(self, root: str, limit: int = DEFAULT_LIMIT):
        self.root = root
        self.limit = limit

    def path(self, key: str) -> str:
        return os.path.join(self.root, key + ".safetensors")

    def lookup(self, key: str, expected_size: int) -> str | None:
        p = self.path(key)
        if os.path.isfile(p) and os.path.getsize(p) == expected_size:
            now = time.time()
            os.utime(p, (now, now))               # mtime doubles as "last used" for eviction
            return p
        return None

    def check_space(self, target_dir: str, need: int) -> None:
        os.makedirs(target_dir, exist_ok=True)
        free = shutil.disk_usage(target_dir).free
        if free < need + DISK_MARGIN:
            raise OSError(f"Not enough disk space in {target_dir}: need {need / (1 << 30):.1f} GB plus "
                          f"{DISK_MARGIN >> 30} GB margin, {free / (1 << 30):.1f} GB free.")

    def make_room(self, need: int, in_use: set[str] | None = None) -> list[str]:
        """Evict least recently used entries until `need` more bytes fit under the limit."""
        if not os.path.isdir(self.root):
            return []
        entries = []
        for name in os.listdir(self.root):
            p = os.path.join(self.root, name)
            if name.endswith(".safetensors") and os.path.isfile(p):
                entries.append((os.path.getmtime(p), os.path.getsize(p), p))
            elif name.endswith(".part") and time.time() - os.path.getmtime(p) > 24 * 3600:
                _remove(p)                          # leftover of an interrupted write
        total = sum(e[1] for e in entries)
        removed = []
        for _, size, p in sorted(entries):
            if total + need <= self.limit:
                break
            if in_use and os.path.normcase(p) in in_use:
                continue
            if _remove(p):
                _remove(p[: -len(".safetensors")] + ".json")
                total -= size
                removed.append(os.path.basename(p))
        return removed

    def write_manifest(self, key: str, info: dict) -> None:
        with open(os.path.join(self.root, key + ".json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=1)


def _remove(path: str) -> bool:
    try:
        os.remove(path)
        return True
    except OSError:                                # still mapped by a loaded model on Windows: skip
        return False
