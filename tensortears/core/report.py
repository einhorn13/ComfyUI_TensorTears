"""Render a Probe as text a person can act on."""
from __future__ import annotations

import os

from . import registry, roles
from .containers import _gb
from .state import ERROR, INFO, WARNING, Component, Issue, Probe

ROLE_NICE = {"diffusion_model": "diffusion model", "checkpoint": "full checkpoint", "text_encoder": "text encoder",
             "vae": "VAE", "lora": "LoRA / adapter", "controlnet": "ControlNet", "unknown": "unknown",
             "image_encoder": "image encoder (CLIP vision)"}
CONTAINER_NICE = {"safetensors": "safetensors file", "diffusers": "Diffusers folder", "gguf": "GGUF file",
                  "pickle": "torch pickle checkpoint", "lfs_pointer": "Git LFS pointer", "html": "web page, not a model",
                  "missing": "missing", "unknown": "unrecognised"}
ALIASES = {"diffusion_models": ("diffusion_models", "unet"), "text_encoders": ("text_encoders", "clip")}
MARK = {ERROR: "[ERROR]", WARNING: "[warn] ", INFO: "[info] "}


def location_issue(comp: Component, located_in: list[str]) -> Issue | None:
    """A sound file in the wrong folder never shows up in the loader that could open it."""
    home = roles.HOME.get(comp.role)
    if not home or not located_in:
        return None
    folder, loader = home
    if any(a in located_in for a in ALIASES.get(folder, (folder,))):
        return None
    here = ", ".join(sorted(set(located_in))[:3])
    return Issue(WARNING, "wrong_folder",
                 f"This is a {ROLE_NICE[comp.role]} but it lies in models/{here}; '{loader}' will not list it.",
                 f"Move it to models/{folder}.")


def _component_lines(comp: Component, pad: str = "", standalone: bool = True) -> list[str]:
    out: list[str] = []
    fam = registry.family(comp.family)
    fam_label = fam.label if fam else comp.family
    home = roles.HOME.get(comp.role)
    role = ROLE_NICE.get(comp.role, comp.role)
    out.append(f"{pad}Role:      {role}" + (f"  ->  models/{home[0]}, node '{home[1]}'" if home and standalone else ""))
    if comp.role == "lora":
        modules, rank = roles.lora_stats(comp.tensors)
        out.append(f"{pad}Scheme:    {comp.layout}")
        out.append(f"{pad}Adapter:   {modules} modules" + (f", rank {rank}" if rank else ""))
    else:
        if comp.family != "unknown":
            extra = f" ({comp.variant})" if comp.variant else ""
            src = f"  [{comp.family_source}]" if comp.family_source else ""
            out.append(f"{pad}Family:    {fam_label}{extra}{src}")
        elif comp.role in ("diffusion_model", "checkpoint", "unknown"):
            out.append(f"{pad}Family:    not recognised" + (f" ({comp.variant})" if comp.variant else ""))
        elif comp.variant:
            out.append(f"{pad}Details:   {comp.variant}")
        if comp.role in ("diffusion_model", "checkpoint"):
            out.append(f"{pad}Layout:    {comp.layout}" + (f" (keys wrapped in '{comp.prefix}')" if comp.prefix else ""))
    q = comp.quant
    out.append(f"{pad}Precision: {q.label}")
    for fmt, n in sorted(q.formats.items(), key=lambda kv: -kv[1]):
        line = f"{pad}           {fmt}: {n} layers"
        if fmt == "int8_tensorwise" and q.convrot_groups:
            groups = ", ".join(f"group {g}: {c}" for g, c in sorted(q.convrot_groups.items(), reverse=True))
            rest = n - sum(q.convrot_groups.values())
            line += f"  (ConvRot {groups}" + (f"; no rotation: {rest}" if rest else "") + ")"
        out.append(line)
    if q.dtype_bytes:
        parts = [f"{d} {_gb(b)}" for d, b in sorted(q.dtype_bytes.items(), key=lambda kv: -kv[1]) if b > (1 << 20)][:5]
        if parts:
            out.append(f"{pad}Data:      " + ", ".join(parts) + f"   ({len(comp.tensors)} tensors"
                       + (f" in {len(comp.files)} files" if len(comp.files) > 1 else "") + ")")
    return out


def _verdict(p: Probe) -> list[str]:
    main = p.main
    if not p.ok:
        return ["Verdict:   NOT USABLE as is - see errors below."]
    if main is None:
        return ["Verdict:   nothing to load."]
    fam = registry.family(main.family)
    out: list[str] = []
    if p.container == "gguf":
        out.append("Verdict:   loads with ComfyUI-GGUF nodes only." if any(i.code == "gguf_type_unsupported" for i in main.issues)
                   else "Verdict:   GGUF - stock loaders cannot open it; TensorTears Loader decodes it (BF16, or quantized).")
    elif not main.quant.stock_loadable:
        out.append("Verdict:   stock loaders cannot open this precision format.")
    elif p.container == "diffusers":
        how = {"converts": "single-file loaders can convert this layout, but only after the shards are merged",
               "same": "native layout uses the same key names; only shard assembly is needed",
               "partial": "stock key conversion is incomplete for this family",
               "no": "stock ComfyUI has no key conversion for this family"}.get(fam.stock_diffusers if fam else "no")
        out.append("Verdict:   Diffusers folder - stock 'Load Diffusion Model' cannot open it directly.")
        if fam is not None and (fam.layout is not None or fam.stock_diffusers in ("converts", "same")):
            out.append("           Use 'TensorTears Loader': it joins the shards and converts the layout by itself.")
        else:
            out.append(f"           {how[0].upper() + how[1:]}.")
    elif main.role in ("diffusion_model", "checkpoint") and main.layout == "diffusers":
        how = fam.stock_diffusers if fam else "no"
        out.append("Verdict:   Diffusers key layout in a single file - "
                   + ("the stock loader converts it on load." if how == "converts" else "needs key conversion before loading."))
    elif main.role == "unknown":
        out.append("Verdict:   readable, but its purpose was not recognised.")
    else:
        home = roles.HOME.get(main.role)
        out.append(f"Verdict:   loads with stock '{home[1]}'." if home else "Verdict:   readable.")
    if fam and main.role == "diffusion_model" and (fam.text_encoders or fam.vae):
        out.append(f"Needs:     text encoder: {fam.text_encoders or '?'};  VAE: {fam.vae or '?'}")
    return out


def render(p: Probe, located_in: list[str] | None = None) -> str:
    lines = [f"Source:    {os.path.basename(p.path.rstrip(os.sep))}",
             f"Container: {CONTAINER_NICE.get(p.container, p.container)}" + (f", {_gb(p.size)}" if p.size else "")]
    if p.pipeline_class:
        lines.append(f"Pipeline:  {p.pipeline_class}")
    extra: list[Issue] = []
    if len(p.components) == 1:
        comp = next(iter(p.components.values()))
        lines += _component_lines(comp)
        # a Diffusers folder belongs in models/diffusers whatever its components are
        loc = location_issue(comp, located_in or []) if p.container != "diffusers" else None
        if loc:
            extra.append(loc)
    else:
        for name, comp in p.components.items():
            lines.append(f"- {name}/  {_gb(comp.size)}")
            lines += _component_lines(comp, pad="    ", standalone=False)
    if p.missing_components:
        lines.append("Missing:   " + ", ".join(p.missing_components))
    lines += _verdict(p)

    issues = p.issues + extra
    for name, comp in p.components.items():
        tag = f"{name}/: " if len(p.components) > 1 else ""
        issues += [Issue(i.severity, i.code, tag + i.message, i.action) for i in comp.issues]
    order = {ERROR: 0, WARNING: 1, INFO: 2}
    issues.sort(key=lambda i: order.get(i.severity, 3))
    errors = sum(i.severity == ERROR for i in issues)
    warns = sum(i.severity == WARNING for i in issues)
    lines.append("Health:    " + ("OK" if not errors and not warns else f"{errors} errors, {warns} warnings"))
    for i in issues:
        lines.append(f"  {MARK.get(i.severity, '')} {i.message}")
        if i.action:
            lines.append(f"           -> {i.action}")
    return "\n".join(lines)


# ---------------------------------------------------------------- node face: names, failures, progress

# widget label -> format id (codecs: Codec.id; "keep" fixes layout only; "fit" picks a format per layer)
FORMATS = {"auto": "keep", "Fit my GPU": "fit", "INT8 ConvRot": "int8_convrot", "W6A8": "w6a8", "W4A8": "w4a8",
           "FP8 scaled": "fp8_scaled", "BF16 (dequantize)": "bf16"}
FILE_ONLY = ("fit", "bf16")       # need a source file: not offered for a MODEL from the graph
GRAPH_FORMATS = {label: fmt for label, fmt in FORMATS.items() if fmt not in FILE_ONLY}
FORMAT_HELP = {"auto": "fix layout and assembly only, never change precision",
               "Fit my GPU": "quantize just enough to fit this card's VRAM minus a reserve, chosen per layer",
               "INT8 ConvRot": "8-bit, about half the size",
               "W6A8": "6-bit weights, smaller, less exact",
               "W4A8": "4-bit weights, smallest, least exact",
               "FP8 scaled": "8-bit float",
               "BF16 (dequantize)": "unpack an INT8 / FP8-scaled file; its rounding stays"}


def format_help(labels, **reword: str) -> str:
    """Tooltip for a `format` widget offering `labels`; `auto="..."` rewords one entry."""
    return " ".join(f"{label}: {reword.get(label, FORMAT_HELP[label])}." for label in labels)


# unexpected failures: (words in the exception type or message, what the person can do)
ACTIONS = ((("outofmemory", "out of memory"), "Not enough memory. Close other GPU work, or pick a smaller 'format'."),
           (("no space left", "not enough disk space"), "Free disk space on that drive and run again."),
           (("permission", "used by another process"),
            "Another program holds the file. Close it (or a second ComfyUI) and run again."),
           (("safetensor", "headertoo", "unpickling", "invalid load key"),
            "The file looks damaged. Check it with 'TensorTears Inspect'; re-download it if errors are listed."))
FALLBACK = "Unexpected. Check the source with 'TensorTears Inspect'; the full error is in ComfyUI's error dialog."


def headline(message: str) -> str:
    """Problem + action, without the long report that follows a blank line."""
    return str(message).strip().split("\n\n", 1)[0].strip()


def problem_text(exc: BaseException, expected: bool = False) -> str | None:
    """Text for the node face when a run fails. `expected`: the message was written for the person
    (LoadError and the like) and already names the action. None = a user interrupt: show nothing."""
    kind = type(exc).__name__
    if "Interrupt" in kind:
        return None
    said = headline(str(exc))
    if expected:
        return "PROBLEM: " + said
    low = f"{kind} {said}".lower()
    action = next((a for words, a in ACTIONS if any(w in low for w in words)), FALLBACK)
    return f"PROBLEM: {kind}" + (f": {said[:300]}" if said else "") + f"\n-> {action}"


def eta_text(done: int, total: int, elapsed: float) -> str:
    """'about 1m 40s left'; '' while an estimate would be a guess (first 5 s or 5 %) or nothing is left."""
    if total <= 0 or done <= 0 or done >= total or elapsed < 5 or done / total < 0.05:
        return ""
    left = elapsed * (total - done) / done
    if left < 60:
        return f"about {max(5, round(left / 5) * 5)}s left"
    if left < 3600:
        return f"about {int(left // 60)}m {int(left % 60) // 10 * 10:02d}s left"
    return f"about {int(left // 3600)}h {int(left % 3600 // 60):02d}m left"


def progress_texts(verb: str, clock=None):
    """Returns text(done, total) -> 'Converting 120/480 - about 1m 40s left'. The clock restarts
    when the count starts over (Save writes several files in one run)."""
    import time
    clock = clock or time.monotonic
    state = {"start": None, "done": 0}

    def text(done: int, total: int) -> str:
        if state["start"] is None or done < state["done"]:
            state["start"] = clock()
        state["done"] = done
        eta = eta_text(done, total, clock() - state["start"])
        return f"{verb} {done}/{total}" + (f" - {eta}" if eta else "")

    return text


def advice_lines(module, subject, device_info=None, limit: int = 3) -> list[str]:
    """Hints from `module.advice(subject, device_info)` when the pipeline has it (emulated formats,
    size per format). Sizes and fits come first, emulation hints next, the "Device:" line last:
    `limit` cuts from the end.
    Advice is optional: a failure here must never cost the user the result."""
    fn = getattr(module, "advice", None)
    if fn is None or subject is None:
        return []
    try:
        lines = [str(line) for line in (fn(subject, device_info) or []) if line]
        rank = lambda line: 2 if line.startswith("Device:") else 0 if line.startswith(("Size", "Weights")) else 1  # noqa: E731
        return sorted(lines, key=rank)[:limit]
    except Exception:
        return []


def save_summary(paths: list[str], notes: list[str]) -> str:
    """The Save node's face: where each file went, which loader opens it, warnings. The rest is in `report`."""
    keep = [n for n in notes if "open with" in n or n.startswith(("WARNING", "Press R"))]
    return "\n".join([f"Saved {len(paths)} file{'' if len(paths) == 1 else 's'}:"] + ["  " + p for p in paths] + keep)
