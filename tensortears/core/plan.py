"""Plan: decide every output tensor from headers alone, before any weight is read.

A key map uses ComfyUI's own convention so stock maps plug in unchanged:
    source_key -> dest_key                          rename
    source_key -> (dest_key, (dim, start, len))     write into a slice of a fused tensor
    source_key -> (dest_key, offset_or_None, fn)    same, transformed by a shape-preserving fn
A fn that reshapes declares it with an `out_shape(shape) -> shape` attribute (same element
count, e.g. `rules.flatten`); the planner uses the declared shape and execute checks it.
"""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from typing import Callable, Mapping

from .state import TensorSpec

from .quant import PACKED_BITS

PACKED = (".weight_s_rel", ".weight_s_channel", ".weight_codebook")      # grouped W3-W6A8 formats
QUANT_SUFFIXES = (".comfy_quant", ".weight_scale", ".weight_scale_2", ".scale_weight", ".scale_input",
                  ".input_scale", ".pre_quant_scale") + PACKED
# every tensor that belongs to a quantized layer besides its weight; all go away on dequantize
QUANT_COMPANIONS = (".weight_scale", ".weight_scale_2", ".comfy_quant", ".input_scale", ".pre_quant_scale") + PACKED


class PlanError(Exception):
    """The conversion cannot be done safely. The message says what is wrong and what to do."""


@dataclass(frozen=True)
class SliceWrite:
    src: str
    offset: tuple[int, int, int] | None = None      # (dim, start, length) in the destination
    fn: Callable | None = None

    def out_shape(self, shape) -> tuple[int, ...]:
        """Shape of the source after `fn`: unchanged unless fn declares `out_shape`."""
        declared = getattr(self.fn, "out_shape", None)
        out = tuple(declared(tuple(shape))) if declared else tuple(shape)
        if _numel(out) != _numel(shape):
            raise PlanError(f"Rule for '{self.src}' reshapes {list(shape)} to {list(out)}; "
                            "the element counts differ, so weights would be lost or invented.")
        return out


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


@dataclass(frozen=True)
class Job:
    """One finished destination tensor and everything needed to build it."""
    dest: str
    sources: tuple[SliceWrite, ...]
    dtype: str
    shape: tuple[int, ...]
    codec: str = "passthrough"
    layer: object = None                           # formats.LayerPlan when codec is not passthrough
    decode: object = None                          # marker dict when this job dequantizes a layer

    @property
    def is_rename(self) -> bool:
        s = self.sources
        return len(s) == 1 and s[0].offset is None and s[0].fn is None and self.codec == "passthrough"

    @property
    def is_assembled(self) -> bool:
        """The float weight has to be built from parts or transformed before use."""
        s = self.sources
        return not (len(s) == 1 and s[0].offset is None and s[0].fn is None)

    @property
    def nbytes(self) -> int:
        """Bytes of the float weight this job handles before any encoding."""
        return _nbytes(self.dtype, self.shape)

    @property
    def outputs(self) -> tuple[tuple[str, str, tuple[int, ...]], ...]:
        """Every tensor this job emits: (key, dtype, shape)."""
        if self.layer is None:
            return ((self.dest, self.dtype, self.shape),)
        stem = self.dest[: -len("weight")]
        return tuple((stem + suffix, dtype, shape) for suffix, dtype, shape in self.layer.outputs)

    @property
    def out_bytes(self) -> int:
        return sum(_nbytes(d, s) for _, d, s in self.outputs)


def _nbytes(dtype: str, shape: tuple[int, ...]) -> int:
    from .state import DTYPE_SIZES
    n = DTYPE_SIZES.get(dtype, 1)
    for d in shape:
        n *= d
    return n


@dataclass
class Plan:
    jobs: list[Job] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    kept_unmapped: list[str] = field(default_factory=list)
    precision: "PrecisionSummary | None" = None
    dequantized: int = 0

    @property
    def renamed(self) -> int:
        return sum(1 for j in self.jobs if not j.is_assembled and j.decode is None and j.dest != j.sources[0].src)

    @property
    def unchanged(self) -> int:
        return sum(1 for j in self.jobs if not j.is_assembled and j.decode is None and j.dest == j.sources[0].src)

    @property
    def fused(self) -> list[Job]:
        return [j for j in self.jobs if len(j.sources) > 1 and j.decode is None]

    @property
    def transformed(self) -> int:
        return sum(1 for j in self.jobs if len(j.sources) == 1 and j.is_assembled and j.decode is None)

    @property
    def materialized_bytes(self) -> int:
        """Bytes that must be built in RAM; renames stay views of the source files."""
        return sum(j.out_bytes for j in self.jobs if not j.is_rename)

    @property
    def out_bytes(self) -> int:
        return sum(j.out_bytes for j in self.jobs)

    @property
    def is_noop(self) -> bool:
        return all(j.is_rename and j.dest == j.sources[0].src for j in self.jobs) and not self.dropped

    def signature(self) -> str:
        """Stable text of everything that shapes the output; part of the cache key."""
        lines = []
        for j in self.jobs:
            srcs = ",".join(f"{w.src}@{w.offset}{'~' + getattr(w.fn, '__name__', 'fn') if w.fn else ''}" for w in j.sources)
            marker = j.layer.marker if j.layer else (j.decode or {})
            lines.append(f"{j.dest}|{j.dtype}|{j.shape}|{j.codec}|{sorted(marker.items())}|{srcs}")
        return "\n".join(sorted(lines))

    def summary(self) -> str:
        parts = []
        if self.renamed:
            parts.append(f"{self.renamed} renamed")
        if self.fused:
            parts.append(f"{len(self.fused)} fused from {sum(len(j.sources) for j in self.fused)} parts")
        if self.transformed:
            parts.append(f"{self.transformed} transformed")
        if self.dequantized:
            parts.append(f"{self.dequantized} dequantized")
        if self.unchanged:
            parts.append(f"{self.unchanged} unchanged")
        if self.kept_unmapped:
            parts.append(f"{len(self.kept_unmapped)} passed through without a rule")
        if self.dropped:
            parts.append(f"{len(self.dropped)} dropped by rule")
        return ", ".join(parts) or "nothing to do"


def _some(keys: list[str], n: int = 5) -> str:
    return ", ".join(keys[:n]) + (f" ... (+{len(keys) - n} more)" if len(keys) > n else "")


def plan_layout(tensors: Mapping[str, TensorSpec], key_map: Mapping[str, object], *,
                unmapped: str = "error", drop: tuple[str, ...] = ()) -> Plan:
    """Turn a key map into jobs, proving that every source key has a fate and every
    fused destination is covered exactly once.

    unmapped: "error" refuses keys the map does not know; "keep" passes them through unchanged.
    drop:     glob patterns of source keys that are intentionally discarded.
    """
    _check_quantized_renames(tensors, key_map)

    plan = Plan()
    groups: dict[str, list[SliceWrite]] = {}
    unknown: list[str] = []
    for key in tensors:
        target = key_map.get(key)
        if target is None:
            if any(fnmatch.fnmatchcase(key, pat) for pat in drop):
                plan.dropped.append(key)
            elif unmapped == "keep":
                plan.kept_unmapped.append(key)
                groups.setdefault(key, []).append(SliceWrite(key))
            else:
                unknown.append(key)
            continue
        if isinstance(target, str):
            dest, offset, fn = target, None, None
        else:
            dest = target[0]
            offset = tuple(target[1]) if len(target) > 1 and target[1] is not None else None
            fn = target[2] if len(target) > 2 else None
        groups.setdefault(dest, []).append(SliceWrite(key, offset, fn))
    if unknown:
        raise PlanError(
            f"{len(unknown)} source weights have no conversion rule: {_some(unknown)}. "
            "Converting anyway would silently drop them. This model variant is not covered by the "
            "family's key map yet.")

    for dest, writes in groups.items():
        first = tensors[writes[0].src]
        first_shape = writes[0].out_shape(first.shape)
        if len(writes) == 1 and writes[0].offset is None:
            plan.jobs.append(Job(dest, tuple(writes), first.dtype, first_shape))
            continue
        if any(w.offset is None for w in writes):
            raise PlanError(f"Several source weights map to '{dest}' without slices: "
                            f"{_some([w.src for w in writes])}. The key map is ambiguous for this model.")
        dims = {w.offset[0] for w in writes}
        if len(dims) != 1:
            raise PlanError(f"Slices of '{dest}' use different dimensions.")
        dim = dims.pop()
        total, pos = 0, 0
        for w in sorted(writes, key=lambda w: w.offset[1]):
            spec = tensors[w.src]
            shape_w = w.out_shape(spec.shape)
            _, start, length = w.offset
            if spec.dtype != first.dtype:
                raise PlanError(f"Parts of '{dest}' have different dtypes ({spec.dtype} vs {first.dtype}).")
            if dim >= len(shape_w) or shape_w[dim] != length:
                raise PlanError(f"'{w.src}' has shape {list(shape_w)} but its slot in '{dest}' is {length} wide.")
            if shape_w[:dim] + shape_w[dim + 1:] != first_shape[:dim] + first_shape[dim + 1:]:
                raise PlanError(f"Parts of '{dest}' disagree on shape: {list(shape_w)} vs {list(first_shape)}.")
            if start != pos:
                kind = "overlap" if start < pos else "leave a gap"
                raise PlanError(f"Parts of '{dest}' {kind} at offset {min(start, pos)} "
                                f"({_some([x.src for x in writes], 4)}). A part of this layer is missing or duplicated.")
            pos = start + length
            total = pos
        shape = first_shape[:dim] + (total,) + first_shape[dim + 1:]
        ordered = tuple(sorted(writes, key=lambda w: w.offset[1]))
        plan.jobs.append(Job(dest, ordered, first.dtype, shape))
    return plan


def _check_quantized_renames(tensors: Mapping[str, TensorSpec], key_map: Mapping[str, object]) -> None:
    """A quantized layer is a weight plus scales plus a marker. They may be renamed together
    (a wrapper prefix removed), never fused, transformed or separated."""
    broken = []
    for key in tensors:
        suffix = next((s for s in QUANT_SUFFIXES if key.endswith(s)), None)
        if suffix is None:
            continue
        weight = key[: -len(suffix)] + ".weight"
        to, weight_to = key_map.get(key, key), key_map.get(weight, weight)
        if not (isinstance(to, str) and isinstance(weight_to, str) and to.endswith(suffix)
                and to[: -len(suffix)] + ".weight" == weight_to):
            broken.append(key)
    if broken:
        raise PlanError(
            "The source is already quantized and its key layout still needs converting. Scales and "
            f"markers cannot follow fused or transformed weights ({_some(broken, 3)}). "
            "Convert the layout from the full-precision model first, then quantize.")


def expected_extent(key_map: Mapping[str, object]) -> dict[str, int]:
    """dest -> how far its slices reach according to the map.

    Extent, not part count: stock maps list alias source names for one slot (FLUX.1 and
    FLUX.2 spellings side by side), so the number of entries says nothing.
    """
    out: dict[str, int] = {}
    for target in key_map.values():
        if not isinstance(target, str) and len(target) > 1 and target[1] is not None:
            _, start, length = target[1]
            out[target[0]] = max(out.get(target[0], 0), start + length)
    return out


def check_complete(plan: Plan, key_map: Mapping[str, object]) -> None:
    """A fused layer whose last part is absent still tiles from zero; compare against the map."""
    want = expected_extent(key_map)
    short = [f"{j.dest} (covers {j.shape[j.sources[0].offset[0]]} of {want[j.dest]})" for j in plan.jobs
             if j.sources[0].offset is not None and j.shape[j.sources[0].offset[0]] < want.get(j.dest, 0)]
    if short:
        raise PlanError(f"Fused layers are missing parts: {_some(short)}. "
                        "A shard is missing or the model variant differs from the key map.")


# ---------------------------------------------------------------- precision stage

@dataclass
class PrecisionSummary:
    codec: str = ""
    label: str = ""
    recipe_origin: str = ""
    generic: bool = False
    tags: dict[str, int] = field(default_factory=dict)       # e.g. "ConvRot group 256" -> 200
    kept: int = 0                                            # 2-D weights left in source precision
    refused: dict[str, int] = field(default_factory=dict)    # reason -> count, among wanted layers
    bytes_before: int = 0
    bytes_after: int = 0
    recipe: object = None                                    # what codec.plan() saw; healing plans with it again

    def count(self, tag: str, n: int = 1) -> None:
        self.tags[tag] = self.tags.get(tag, 0) + n
        if not self.tags[tag]:
            del self.tags[tag]

    @property
    def quantized(self) -> int:
        return sum(self.tags.values())

    def lines(self) -> list[str]:
        out = [f"{self.label}: {self.quantized} layers quantized ("
               + ", ".join(f"{t}: {n}" for t, n in sorted(self.tags.items(), key=lambda kv: -kv[1])) + ")",
               f"Kept in source precision: {self.kept} Linear layers, plus all norms, biases and embeddings.",
               f"Recipe: {self.recipe_origin}."]
        for reason, n in self.refused.items():
            out.append(f"Skipped {n} layers the recipe wanted: {reason}.")
        return out


def layer_tag(codec, decision, main=None) -> str:
    """Report bucket of one layer; names the codec when the plan mixes several."""
    if codec is main or decision.tag.startswith(codec.label):
        return decision.tag
    return f"{codec.label}, {decision.tag}"


def plan_precision(plan: Plan, recipe, codec, prefix: str = "", assign: Mapping[str, object] | None = None) -> Plan:
    """Assign a codec to every layer the recipe selects. Works on shapes; reads no weights.

    Must run after the layout stage: scales and markers belong to native layers.
    `prefix` limits quantization to the diffusion model inside a full checkpoint, whose
    text encoder and VAE keys sit next to it under other prefixes.
    `assign` (dest -> codec, None = keep source precision) overrides `codec` per layer.
    """
    # only the diffusion model counts: a checkpoint may carry an already quantized text encoder
    if any(j.dest.startswith(prefix) and j.dest.endswith(QUANT_SUFFIXES) for j in plan.jobs):
        raise PlanError("The source is already quantized. Quantizing a quantized model again adds error "
                        "on top of error; start from the full-precision (BF16/FP16) model instead.")
    summary = PrecisionSummary(codec=codec.id, label=codec.label, recipe_origin=recipe.origin, generic=recipe.generic,
                               recipe=recipe)
    jobs: list[Job] = []
    for job in plan.jobs:
        is_linear = job.dest.endswith(".weight") and len(job.shape) == 2 and job.dest.startswith(prefix)
        c = assign.get(job.dest, codec) if assign is not None else codec
        if not is_linear or c is None or min(job.shape) < recipe.min_dim \
                or not recipe.wants(job.dest[len(prefix): -len(".weight")]):
            summary.kept += int(is_linear)
            jobs.append(job)
            continue
        decision = c.plan(job.dtype, job.shape, recipe)
        if not hasattr(decision, "outputs"):
            summary.refused[decision.reason] = summary.refused.get(decision.reason, 0) + 1
            summary.kept += 1
            jobs.append(job)
            continue
        new = Job(job.dest, job.sources, job.dtype, job.shape, c.id, decision)
        summary.count(layer_tag(c, decision, None if assign is not None else codec))
        summary.bytes_before += job.nbytes
        summary.bytes_after += new.out_bytes
        jobs.append(new)
    if not summary.quantized:
        why = "; ".join(f"{n} x {r}" for r, n in summary.refused.items()) or "no layer name matched"
        raise PlanError(f"The recipe ({recipe.origin}) selected no layer to quantize ({why}). "
                        "Writing the file anyway would produce an unquantized copy labelled as quantized.")
    return Plan(jobs, plan.dropped, plan.kept_unmapped, summary)


def allocate(options: Mapping[str, list[tuple[object, int, float]]], budget: int | None) -> dict[str, object]:
    """Pick one option per layer so the total fits `budget` bytes (T5-3, W2-2).

    options: layer -> [(choice, bytes, cost)], every one already within its limit; cost = error to
    minimise (plan_fit: relative error x layer size).
    Each layer starts at its smallest option; the upgrade that removes the most error per extra
    byte is taken while it fits. No budget: every layer gets its lowest-error option.
    Deterministic: ties go to the layer name.
    """
    front: dict[str, list] = {}
    for dest, opts in options.items():
        kept = []
        for o in sorted(opts, key=lambda o: (o[1], o[2])):
            if not kept or (o[1] > kept[-1][1] and o[2] < kept[-1][2]):    # drop dominated options
                kept.append(o)
        front[dest] = kept
    at = {d: (len(o) - 1 if budget is None else 0) for d, o in front.items()}
    total = sum(front[d][i][1] for d, i in at.items())
    while budget is not None:
        best = None
        for d, i in at.items():
            if i + 1 < len(front[d]):
                (_, b0, e0), (_, b1, e1) = front[d][i], front[d][i + 1]
                if total + b1 - b0 <= budget:
                    best = max(best or (-1.0, ""), ((e0 - e1) / (b1 - b0), d))
        if best is None:
            break
        d = best[1]
        total += front[d][at[d] + 1][1] - front[d][at[d]][1]
        at[d] += 1
    return {d: front[d][i][0] for d, i in at.items()}


# stored shape equals logical shape; grouped formats (PACKED_BITS) unpack to [N, K]
DEQUANTIZABLE = ("int8_tensorwise", "float8_e4m3fn", "float8_e5m2") + tuple(PACKED_BITS)


def plan_dequantize(plan: Plan, markers: Mapping[str, dict], prefix: str = "") -> Plan:
    """Replace every quantized layer by one BF16 weight; scales and markers disappear.

    `markers` maps source module names to their decoded comfy_quant; `prefix` is what the
    layout stage removed from the keys.
    """
    by_dest = {j.dest: j for j in plan.jobs}
    consumed: set[str] = set()
    out: list[Job] = []
    unsupported: dict[str, int] = {}
    count = 0
    for module, conf in markers.items():
        dest = module[len(prefix):] if prefix and module.startswith(prefix) else module
        fmt = conf.get("format")
        bits = PACKED_BITS.get(fmt)
        weight, scale = by_dest.get(dest + ".weight"), by_dest.get(dest + (".weight_s_rel" if bits else ".weight_scale"))
        if fmt not in DEQUANTIZABLE or weight is None:
            unsupported[str(fmt)] = unsupported.get(str(fmt), 0) + 1
            continue
        srcs = (weight.sources[0],) + ((scale.sources[0],) if scale is not None else ())
        shape, conf = weight.shape, dict(conf)
        if bits:
            # execute hands the decoder weight and one scale; the rest travels as source keys
            shape = (shape[0], shape[1] * 8 // bits)
            conf["_extra"] = {n: by_dest[dest + ".weight_" + n].sources[0].src for n in ("s_channel", "codebook")
                              if dest + ".weight_" + n in by_dest}
        out.append(Job(dest + ".weight", srcs, "BF16", shape, "dequantize", None, conf))
        consumed.add(dest + ".weight")
        consumed.update(dest + suffix for suffix in QUANT_COMPANIONS)
        count += 1
    if unsupported:
        raise PlanError("Cannot dequantize: " + ", ".join(f"{n} layers in format '{f}'" for f, n in unsupported.items())
                        + ". Only INT8, FP8-scaled and grouped W3-W6A8 layers can be dequantized.")
    if not count:
        raise PlanError("This model has no quantized layers to dequantize.")
    jobs = [j for j in plan.jobs if j.dest not in consumed] + out
    result = Plan(jobs, plan.dropped, plan.kept_unmapped, None)
    result.dequantized = count
    return result
