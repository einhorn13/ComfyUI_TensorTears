"""Will this LoRA actually change this base model? Pure logic over what stock ComfyUI loaded.

The compat layer runs the stock key mapping and `load_lora`, then hands over plain data:
which file keys were consumed and one `Patch` per model weight the LoRA would write.
Everything here is shapes and strings, so it runs and is tested without torch.
"""
from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Mapping

from .quant import NICE
from .state import ERROR, INFO, WARNING, Issue

# Longest first: ".lora_B.default.weight" must win over ".lora_B".
ADAPTER_SUFFIXES = tuple(sorted((
    ".lora_up.weight", ".lora_down.weight", ".lora_mid.weight",
    "_lora.up.weight", "_lora.down.weight",
    ".lora_B.weight", ".lora_A.weight", ".lora_B.default.weight", ".lora_A.default.weight",
    ".lora.up.weight", ".lora.down.weight",
    ".lora_linear_layer.up.weight", ".lora_linear_layer.down.weight",
    ".lora_B", ".lora_A", ".lora_b", ".lora_a",
    ".alpha", ".dora_scale", ".reshape_weight",
    ".hada_w1_a", ".hada_w1_b", ".hada_w2_a", ".hada_w2_b", ".hada_t1", ".hada_t2",
    ".lokr_w1", ".lokr_w2", ".lokr_w1_a", ".lokr_w1_b", ".lokr_w2_a", ".lokr_w2_b", ".lokr_t2",
    ".a1.weight", ".a2.weight", ".b1.weight", ".b2.weight",
    ".oft_blocks", ".rescale", ".w_norm", ".b_norm",
    ".diff", ".diff_b", ".set_weight", ".config",
), key=len, reverse=True))

TE_PREFIXES = ("lora_te", "text_encoder", "text_encoders.", "te.", "te1.", "te2.", "cond_stage_model.",
               "lora_prior_te")
SHOW_UNMATCHED = 5


@dataclass(frozen=True)
class Patch:
    """One model weight the stock loader would patch."""
    target: str                                   # model key, e.g. "diffusion_model.blocks.0.attn.qkv.weight"
    kind: str                                     # lora | loha | lokr | glora | oft | boft | diff | set | config
    sources: tuple[str, ...] = ()                 # LoRA file keys whose tensors feed this patch
    target_shape: tuple[int, ...] | None = None   # shape of the (sliced) target; None: not in the model
    factors: Mapping[str, tuple[int, ...]] = field(default_factory=dict)  # adapter tensor shapes by role
    quantized: bool = False                       # target weight is stored quantized (int8 / fp8)


@dataclass
class LoraCheck:
    lora: str
    base: str
    scheme: str = ""
    converted: bool = False                       # stock convert_lora rewrote the keys first
    modules: int = 0                              # M: adapter modules in the file (checked ones)
    applied: int = 0                              # N: modules that patch a weight of matching shape
    unmatched: list[str] = field(default_factory=list)       # example file key per unmatched module
    mismatched: list[tuple[str, tuple, tuple]] = field(default_factory=list)  # (target, target shape, patch shape)
    not_in_model: list[str] = field(default_factory=list)
    skipped_te: int = 0                           # text-encoder modules not checked (no CLIP given)
    kinds: dict[str, int] = field(default_factory=dict)
    rank: int = 0
    quantized_targets: int = 0
    lowercase_ab: int = 0                         # unmatched keys ending in lowercase .lora_a / .lora_b
    issues: list[Issue] = field(default_factory=list)
    survival: list = field(default_factory=list)  # LayerBake per measured quantized target (a sample)
    survival_of: int = 0                          # quantized targets in total


def module_of(key: str) -> str:
    for suf in ADAPTER_SUFFIXES:
        if key.endswith(suf):
            return key[:-len(suf)]
    return key.rsplit(".", 1)[0]


def is_text_encoder_module(module: str) -> bool:
    return module.startswith(TE_PREFIXES)


def _prod(dims: Iterable[int]) -> int:
    n = 1
    for d in dims:
        n *= d
    return n


def _pair(shape: tuple[int, ...]) -> tuple[int, int]:
    """A weight seen as (out features, everything else), which is how stock reshapes a LoRA delta."""
    return (shape[0], _prod(shape[1:])) if shape else (1, 1)


def patch_shape(kind: str, f: Mapping[str, tuple[int, ...]]) -> tuple[int, ...] | None:
    """Shape of the delta a patch produces: (out, in) for factorised adapters, exact for diffs.

    None means stock math for this case is not modelled here; the patch is then not judged.
    """
    try:
        if kind == "lora":
            up, down = f["up"], f["down"]
            if _prod(up[1:]) != down[0]:
                return (-1, -1)                       # up and down disagree on rank: broken file
            if "mid" in f:
                return (up[0], down[1] * _prod(f["mid"][2:]))
            return (up[0], _prod(down[1:]))
        if kind == "loha":
            if "t1" in f:
                return None
            return (f["w1a"][0], _prod(f["w1b"][1:]))
        if kind == "lokr":
            w1 = f.get("w1") or (f["w1_a"][0], _prod(f["w1_b"][1:]))
            if "w2" in f:
                w2 = f["w2"]
            elif "t2" in f:
                return None
            else:
                w2 = (f["w2_a"][0], _prod(f["w2_b"][1:]))
            return (w1[0] * w2[0], _prod(w1[1:]) * _prod(w2[1:]))
        if kind == "diff":
            return tuple(f["diff"])
    except (KeyError, IndexError):
        return None
    return None


def shape_ok(p: Patch) -> bool | None:
    """True / False when the delta fits the target weight, None when it cannot be judged."""
    if p.target_shape is None or p.kind in ("set", "config"):
        return None
    got = patch_shape(p.kind, p.factors)
    if got is None:
        return None
    if p.kind == "diff":
        return tuple(got) == tuple(p.target_shape)
    target = tuple(p.factors.get("reshape") or p.target_shape)
    return got == _pair(target)


def patch_rank(kind: str, f: Mapping[str, tuple[int, ...]]) -> int:
    if kind == "lora" and f.get("down"):
        return f["down"][0]
    if kind == "loha" and f.get("w1b"):
        return f["w1b"][0]
    if kind == "lokr":
        for k in ("w1_b", "w2_b"):
            if f.get(k):
                return f[k][0]
    return 0


def _module_status(patches: list[Patch]) -> str:
    # Config patches set module attributes, not weights, so they have no target shape.
    present = [p for p in patches if p.target_shape is not None]
    if not present:
        return "not_in_model"
    if any(shape_ok(p) is not False for p in present):
        return "applied"
    return "mismatched"


def check(file_keys: Iterable[str], consumed: set[str], patches: Iterable[Patch], *, lora: str, base: str,
          scheme: str = "", converted: bool = False, clip_checked: bool = False,
          survival: Iterable = (), survival_of: int = 0) -> LoraCheck:
    """Group the file into modules and say, per module, whether stock ComfyUI would apply it."""
    keys = list(file_keys)
    patches = list(patches)
    res = LoraCheck(lora=lora, base=base, scheme=scheme, converted=converted, survival=list(survival),
                    survival_of=survival_of)

    by_module: dict[str, list[str]] = {}
    for k in keys:
        by_module.setdefault(module_of(k), []).append(k)
    patched: dict[str, list[Patch]] = {}
    for p in patches:
        for m in {module_of(s) for s in p.sources}:
            patched.setdefault(m, []).append(p)

    ranks: Counter[int] = Counter()
    kinds: Counter[str] = Counter()
    for p in patches:
        kinds[p.kind] += 1
        r = patch_rank(p.kind, p.factors)
        if r:
            ranks[r] += 1
        if p.kind == "config" and p.target_shape is not None:
            continue
        if p.target_shape is None:
            res.not_in_model.append(p.target)
        elif shape_ok(p) is False:
            res.mismatched.append((p.target, tuple(p.target_shape), patch_shape(p.kind, p.factors)))
        elif p.quantized:
            res.quantized_targets += 1
    res.kinds = dict(kinds.most_common())
    res.rank = ranks.most_common(1)[0][0] if ranks else 0

    for module, mkeys in sorted(by_module.items()):
        if module in patched:
            res.modules += 1
            res.applied += _module_status(patched[module]) == "applied"
            continue
        if not clip_checked and is_text_encoder_module(module):
            res.skipped_te += 1
            continue
        res.modules += 1
        res.unmatched.append(min(mkeys, key=lambda k: (k.endswith(".alpha"), k)))
        res.lowercase_ab += sum(1 for k in mkeys if k.endswith((".lora_a", ".lora_b")))
    res.issues = diagnose(res)
    return res


def diagnose(c: LoraCheck) -> list[Issue]:
    out: list[Issue] = []
    m, n = c.modules, c.applied
    if m == 0:
        if c.skipped_te:
            out.append(Issue(INFO, "lora_te_only",
                             "This LoRA only changes the text encoder; nothing in it targets the diffusion model.",
                             "Apply it with 'Load LoRA' and connect the CLIP; 'LoraLoaderModelOnly' ignores it."))
        else:
            out.append(Issue(ERROR, "lora_empty", "No adapter modules were found in this file.",
                             "Check that the file really is a LoRA; re-download it if it is damaged."))
        return out
    if c.lowercase_ab:
        out.append(Issue(ERROR if n == 0 else WARNING, "lora_lowercase_ab",
                         f"{c.lowercase_ab} keys end in lowercase '.lora_a' / '.lora_b'; stock ComfyUI only reads "
                         "'lora_A' / 'lora_B', so these modules are skipped without any error.",
                         "Rename the keys to '<module>.lora_A.weight' / '<module>.lora_B.weight' (PEFT form), "
                         "or re-export the LoRA from the trainer in ComfyUI or PEFT format."))
    if n == 0:
        if c.mismatched:
            action = (f"{len(c.mismatched)} layer names match but their sizes do not: this LoRA was trained for "
                      "another model of the same family. Use it with the base it was made for.")
        elif c.lowercase_ab:
            action = "Fix the key names as described above; then check again."
        elif c.scheme.startswith("ComfyUI"):
            action = (f"The keys are in ComfyUI format but name layers {c.base} does not have: this LoRA was "
                      "trained for another architecture. Use it with the base it was made for.")
        else:
            action = (f"Its key names do not belong to {c.base}. Use the base this LoRA was trained for; "
                      f"if it is the right base, convert the LoRA's keys ({c.scheme or 'unknown scheme'}) "
                      "to ComfyUI format.")
        out.append(Issue(ERROR, "lora_no_match",
                         f"None of the {m} LoRA modules apply to this base: it would load silently and change nothing.",
                         action))
    elif n < m:
        out.append(Issue(WARNING, "lora_partial",
                         f"{m - n} of {m} LoRA modules do not apply to this base and would be skipped.",
                         "If the effect looks weak or wrong, make sure the LoRA was made for this exact model; "
                         "otherwise re-export it from the trainer in ComfyUI or PEFT format."))
    if c.mismatched and n > 0:
        out.append(Issue(WARNING, "lora_shape_mismatch",
                         f"{len(c.mismatched)} patches target layers of a different size; stock ComfyUI skips them "
                         "with 'SHAPE MISMATCH ... WEIGHT NOT MERGED'.",
                         "Use the model variant this LoRA was trained for (for example FLUX.1 vs FLUX.2)."))
    if c.not_in_model:
        out.append(Issue(WARNING, "lora_not_in_model",
                         f"{len(c.not_in_model)} patches name weights this model does not have ('NOT LOADED').",
                         "Use the base this LoRA was trained for, or connect the CLIP if they are text-encoder keys."))
    if c.skipped_te:
        out.append(Issue(INFO, "lora_te_unchecked",
                         f"{c.skipped_te} text-encoder modules were not checked: no CLIP is connected.",
                         "They only take effect through 'Load LoRA' with the CLIP connected."))
    if c.quantized_targets and not c.survival:       # measured survival replaces this guess (Inspect shows it)
        out.append(Issue(INFO, "lora_on_quant",
                         f"{c.quantized_targets} patched layers are stored quantized in this base; stock ComfyUI "
                         "dequantizes, patches and re-quantizes them, so very small deltas can be lost.",
                         "If the effect looks weaker than expected, apply the LoRA to a BF16 base and quantize "
                         "the result afterwards."))
    return out


# ---------------------------------------------------------------- survival of a LoRA baked into a quantized base

@dataclass(frozen=True)
class LayerBake:
    """Norms of one quantized weight W with a LoRA delta dW re-rounded to its format (floats only).
    delta = ||dW||, noise = ||Q(W + dW) - (W + dW)||, weight = ||W + dW||; k = input features, rank = LoRA rank."""
    target: str
    fmt: str                                      # stock comfy_quant format, e.g. "int8_tensorwise"
    k: int
    rank: int
    delta: float
    noise: float
    weight: float


# SNR bands (median over the measured layers). The rounding noise is independent per element while
# a LoRA is coherent (rank r), so in output space SNR = ||dW|| / ||E|| * sqrt(k / r).
# Calibrated on Anima INT8 (3060 Ti, one forward pass; effect = f(base+LoRA) - f(base), cos vs the BF16 effect):
#   Turbo LoRA x1.0  SNR 8.3 -> cos 0.94 (bake-before-quantize 0.96)   survives
#   Cyberworld x1.0  SNR 1.6 -> cos 0.75 (0.90)                        weakened
#   Cyberworld x0.3  SNR 0.6 -> cos 0.26 (0.58), output no closer to BF16+LoRA than without the LoRA: drowned
#   Cyberworld x0.1  SNR 0.2 -> cos -0.11                              gone
DROWNED, WEAK = 1.0, 3.0


def snr(b: LayerBake) -> float:
    if b.noise == 0:
        return math.inf
    return b.delta / b.noise * math.sqrt(b.k / max(1, min(b.rank, b.k)))


def survival_summary(items: Iterable[LayerBake]) -> tuple[float, float, int]:
    """(median SNR, share of layers below DROWNED, layers). (inf, 0.0, 0) when nothing was measured."""
    values = [snr(b) for b in items]
    if not values:
        return math.inf, 0.0, 0
    return statistics.median(values), sum(v < DROWNED for v in values) / len(values), len(values)


def format_label(items: Iterable[LayerBake]) -> str:
    """Display name of the most common format among the measured layers."""
    fmts = Counter(b.fmt for b in items)
    fmt = fmts.most_common(1)[0][0] if fmts else ""
    return NICE.get(fmt, fmt)


def survival_issue(items: Iterable[LayerBake], label: str = "", sampled_of: int = 0) -> Issue | None:
    """The verdict on a bake into a quantized base: drowned (WARNING), weakened or survives (INFO)."""
    items = list(items)
    median, share, n = survival_summary(items)
    if not n:
        return None
    label = label or format_label(items)
    seen = f"{n} measured layers" + (f" of {sampled_of}" if sampled_of > n else "")
    action = (f"Bake before quantizing: load the BF16 model, apply the LoRA, then connect the MODEL to "
              f"TensorTears Loader with format '{label}'.")
    ratio = ">99" if median > 99 else f"{median:.1f}"
    if median < DROWNED:
        return Issue(WARNING, "lora_drowned", f"The LoRA's change is below the {label} re-rounding noise on "
                     f"{share:.0%} of {seen} (median SNR {ratio}).", action)
    if median < WEAK:
        return Issue(INFO, "lora_weakened", f"The {label} re-rounding noise weakens the LoRA (median SNR {ratio} "
                     f"over {seen}).", action)
    return Issue(INFO, "lora_survives", f"Median SNR {ratio} over {seen}: the LoRA survives {label} rounding.", "")


def survival_lines(items: Iterable[LayerBake], label: str = "", sampled_of: int = 0) -> list[str]:
    """One line for the node face ("WARNING: ..." when the LoRA drowns), [] when nothing was measured."""
    issue = survival_issue(items, label, sampled_of)
    if issue is None:
        return []
    text = issue.message + (" " + issue.action if issue.action else "")
    return [("WARNING: " if issue.severity == WARNING else "") + text]


def render(c: LoraCheck) -> str:
    from .report import MARK
    lines = [f"LoRA:      {c.lora}  ->  {c.base}"]
    verdict = f"{c.applied} of {c.modules} modules match this base"
    lines.append("Applies:   " + verdict + ("  (keys converted by stock convert_lora)" if c.converted else ""))
    kinds = ", ".join(f"{k} x{v}" for k, v in c.kinds.items()) or "none loaded"
    lines.append(f"Adapter:   {kinds}" + (f", rank {c.rank}" if c.rank else "")
                 + (f"   scheme: {c.scheme}" if c.scheme else ""))
    lines.append(f"Shapes:    {len(c.mismatched)} mismatches" + (f" of {sum(c.kinds.values())} patches" if c.kinds else ""))
    for target, want, got in c.mismatched[:3]:
        lines.append(f"           {target}: model {list(want)}, LoRA {list(got) if got else '?'}")
    if c.unmatched:
        lines.append(f"Unmatched: {len(c.unmatched)} modules, e.g.")
        lines += [f"           {k}" for k in c.unmatched[:SHOW_UNMATCHED]]
    for i in c.issues:
        lines.append(f"  {MARK.get(i.severity, '')} {i.message}")
        if i.action:
            lines.append(f"           -> {i.action}")
    return "\n".join(lines)
