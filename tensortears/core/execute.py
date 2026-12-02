"""Execute a plan one destination tensor at a time."""
from __future__ import annotations

from typing import Callable, Protocol

from .plan import Plan, PlanError
from .state import TORCH_NAMES

_CODES = {"torch." + name: code for code, name in TORCH_NAMES.items()}


def dtype_code(tensor) -> str:
    """safetensors dtype code of a tensor; '' for dtypes safetensors cannot hold."""
    return _CODES.get(str(tensor.dtype), "")


class Sink(Protocol):
    def put(self, key: str, tensor) -> None: ...


def execute(plan: Plan, read: Callable[[str], object], sink: Sink,
            progress: Callable[[int, int, str], None] | None = None,
            interrupt: Callable[[], None] | None = None, codecs: dict | None = None,
            raw: Callable[[str], object] | None = None,
            decoder: Callable | None = None) -> "ExecStats":
    """`read(key)` returns a source tensor (ideally a lazy file-backed view).

    Renames hand the very same tensor object to the sink, so file-backed views stay
    file-backed. Fused and transformed tensors are built in memory, one at a time.
    `raw(key)`, when given, returns the source TensorSpec: renames are then copied file to file
    (sinks with `put_raw`), and computed jobs whose sources torch can read are read with plain
    file I/O on one background thread, the next ones while this one runs.
    """
    ahead = _ReadAhead(plan.jobs, raw) if raw is not None else None
    try:
        return _execute(plan, read, sink, progress, interrupt, codecs or {}, raw, decoder, ahead)
    finally:
        if ahead is not None:
            ahead.close()


def _execute(plan, read, sink, progress, interrupt, codecs, raw, decoder, ahead) -> "ExecStats":
    import torch

    stats = ExecStats()
    total = len(plan.jobs)
    for i, job in enumerate(plan.jobs):
        if interrupt:
            interrupt()
        if raw is not None and job.is_rename and hasattr(sink, "put_raw"):
            sink.put_raw(job.dest, raw(job.sources[0].src))     # bytes go file to file, never decoded
            if progress and (i % 8 == 0 or i + 1 == total):
                progress(i + 1, total, job.dest)
            continue
        if ahead is not None and id(job) in ahead.ids:
            fetched = ahead.take(job)
            load = lambda w: fetched.pop(0)     # noqa: E731  (popped, so `del out` frees it)
        else:
            load = lambda w: read(w.src)        # noqa: E731
        if job.decode is not None:
            parts = [load(w) for w in job.sources]
            out = decoder(job.decode, parts[0], parts[1] if len(parts) > 1 else None)
            del parts
        elif not job.is_assembled:
            out = load(job.sources[0])
        else:
            out = None
            for w in job.sources:
                part = load(w)
                if w.fn is not None:
                    moved = w.fn(part)
                    if tuple(moved.shape) != w.out_shape(part.shape):
                        raise PlanError(f"Rule for '{w.src}' changed its shape from {list(part.shape)} to "
                                        f"{list(moved.shape)}; the plan assumed it would not.")
                    part = moved
                if out is None:
                    out = torch.empty(job.shape, dtype=part.dtype)
                slot = out if w.offset is None else out.narrow(*w.offset)
                # copy_ would silently broadcast a wrong shape and convert a wrong dtype
                if tuple(part.shape) != tuple(slot.shape) or part.dtype != out.dtype:
                    raise PlanError(f"'{w.src}' is {list(part.shape)} {part.dtype}, its slot in '{job.dest}' "
                                    f"is {list(slot.shape)} {out.dtype}.")
                slot.copy_(part)
                del part
        if tuple(out.shape) != tuple(job.shape) or dtype_code(out) != job.dtype:
            raise PlanError(f"'{job.dest}' came out as {list(out.shape)} {out.dtype}, "
                            f"planned {list(job.shape)} {job.dtype}.")
        if job.layer is None:
            sink.put(job.dest, out)
        else:
            entries, err = codecs[job.codec].encode(out, job.layer)
            del out
            stem = job.dest[: -len("weight")]
            want = {stem + s: (d, sh) for s, d, sh in job.layer.outputs}
            got = {stem + s: t for s, t in entries.items()}
            if set(got) != set(want):
                raise PlanError(f"'{job.dest}': encoder produced {sorted(got)}, planned {sorted(want)}.")
            for key, tensor in got.items():
                if tuple(tensor.shape) != tuple(want[key][1]) or dtype_code(tensor) != want[key][0]:
                    raise PlanError(f"'{key}' came out as {list(tensor.shape)} {tensor.dtype}, "
                                    f"planned {list(want[key][1])} {want[key][0]}.")
                sink.put(key, tensor)
            stats.errors[job.dest] = err
        if progress and (i % 8 == 0 or i + 1 == total):
            progress(i + 1, total, job.dest)
    return stats


class _ReadAhead:
    """Reads the sources of upcoming computed jobs on one background thread.

    At most DEPTH jobs are in flight and, beyond the first, no more than BUDGET bytes, so
    peak memory grows by about one or two layers. Jobs are taken strictly in plan order.
    """
    DEPTH = 2
    BUDGET = 1 << 30

    def __init__(self, jobs, spec: Callable[[str], object]):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        from ..sinks.safetensors_stream import read_tensor     # own handle per call: thread-safe

        def readable(key):
            try:
                return getattr(spec(key), "dtype", None) in TORCH_NAMES
            except KeyError:
                return False
        self.todo = deque(j for j in jobs if not j.is_rename and all(readable(w.src) for w in j.sources))
        self.ids = {id(j) for j in self.todo}
        self.fetch = lambda key: read_tensor(spec(key))
        self.pending: deque = deque()          # (job, future, nbytes)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="tensortears-readahead")
        self._fill()

    def _read(self, job) -> list:
        return [self.fetch(w.src) for w in job.sources]

    def _fill(self) -> None:
        while self.todo and len(self.pending) < self.DEPTH:
            job = self.todo[0]
            if self.pending and sum(p[2] for p in self.pending) + job.nbytes > self.BUDGET:
                break
            self.todo.popleft()
            self.pending.append((job, self.pool.submit(self._read, job), job.nbytes))

    def take(self, job) -> list:
        self._fill()
        head, fut, _ = self.pending.popleft()
        if head is not job:
            raise RuntimeError(f"Read-ahead out of order: expected '{head.dest}', got '{job.dest}'.")
        self._fill()                           # the next read overlaps this job's compute
        return fut.result()

    def close(self) -> None:
        # waits for a read already running, so no thread keeps a source file open afterwards
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()


class ExecStats:
    """What was measured while converting: relative reconstruction error per quantized layer."""

    def __init__(self):
        self.errors: dict[str, float] = {}

    def lines(self, limit: float = float("inf")) -> list[str]:
        if not self.errors:
            return []
        vals = sorted(self.errors.values())
        worst = sorted(self.errors.items(), key=lambda kv: -kv[1])
        bad = [(k, e) for k, e in worst if not e <= limit]      # also catches NaN
        out = [f"Layer error after quantization (relative): median {vals[len(vals) // 2]:.4f}, "
               f"worst {worst[0][1]:.4f} ({worst[0][0]})."]
        if bad:
            what = f"exceed {limit:.3f}" if limit < float("inf") else "came out NaN or infinite"
            out.append(f"WARNING: {len(bad)} layers {what}: "
                       + ", ".join(f"{k} {e:.3f}" for k, e in bad[:4]) + (" ..." if len(bad) > 4 else "")
                       + ". To keep them in full precision, paste this into keep_layers:")
            out.append(keep_line(k for k, _ in bad))
        return out


def keep_line(keys) -> str:
    """Tensor keys as one line the keep_layers input reads back (module names, comma separated)."""
    return ", ".join(sorted({k[: -len(".weight")] if k.endswith(".weight") else k for k in keys}))


class DictSink:
    """Collects the converted state dict in memory."""

    def __init__(self):
        self.state_dict: dict = {}

    def put(self, key: str, tensor) -> None:
        self.state_dict[key] = tensor
